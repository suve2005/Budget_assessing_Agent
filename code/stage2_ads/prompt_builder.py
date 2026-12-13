"""Grounded Stage 2 prompt construction (GOAL -> POLICIES -> Stage 1 -> Ad Inventory -> Instructions)."""

from __future__ import annotations

from collections.abc import Sequence
import os
from pathlib import Path

from stage1_context.llm_service import MAX_OUTPUT_TOKENS_ENV_VAR as STAGE1_MAX_OUTPUT_TOKENS_ENV_VAR
from stage1_context.models import (
    AgentFoundation,
    CaseEvidenceBundle,
    ClassifiedOutcomeReport,
    ClassifiedSecondaryReport,
    LLMConfigurationError,
    ScopedDeliveryView,
    natural_sort_key,
)

from .context_writer import (
    has_valid_direct_ab_test,
    is_ab_test_group_valid_controlled,
)
from .media_utils import build_active_asset_fingerprints
from .models import (
    DEFAULT_MAX_CONSECUTIVE_ERROR_ROUNDS,
    DEFAULT_MAX_TOOL_ROUNDS,
    DEFAULT_MAX_TOTAL_TOOL_CALLS,
    DEFAULT_STAGE2_MAX_OUTPUT_TOKENS,
    REQUIRED_STAGE2_SUBSECTIONS,
    STAGE2_MAX_OUTPUT_TOKENS_ENV_VAR,
    AssetFingerprint,
    Stage2LLMRequest,
    ToolSpec,
)


def _fmt_opt(value: object) -> str:
    return "null" if value is None else str(value)


def _md_cell(value: object) -> str:
    if value is None:
        return "null"
    return " ".join(str(value).replace("|", "/").splitlines()).strip() or "null"


def _fmt_eligibility(view: ScopedDeliveryView) -> str:
    if view.scope_type == "peer":
        return "Peer (non-bookable)"
    if view.scope_eligible == 1:
        return "Eligible (1)"
    if view.scope_eligible == 0:
        return "Ineligible (0)"
    return "Unknown"


def _render_delivery_table_rows(
    views: Sequence[ScopedDeliveryView],
    outcome_reports: Sequence[ClassifiedOutcomeReport],
    secondary_reports: Sequence[ClassifiedSecondaryReport],
) -> list[str]:
    outcomes_by_delivery: dict[str, list[ClassifiedOutcomeReport]] = {}
    for rep in outcome_reports:
        outcomes_by_delivery.setdefault(rep.record.delivery_id, []).append(rep)
    secondary_by_delivery: dict[str, list[ClassifiedSecondaryReport]] = {}
    for rep in secondary_reports:
        secondary_by_delivery.setdefault(rep.record.delivery_id, []).append(rep)

    rows: list[str] = [
        "| delivery_id | ad_id | scope_id | eligibility | delivery_date | spend | impressions | clicks | CTR | funnel_events (report_id, count, reported_on) | primary_outcomes (report_id, count, reported_on, CPO) | secondary_metric (report_id, status, num/den, rate, reported_on, settles_on) |",
        "|---|---|---|---|---|---:|---:|---:|---:|---|---|---|",
    ]
    for view in views:
        d = view.delivery
        spend_str = f"${d.spend_usd:.2f}" if d.spend_usd is not None else "null"
        imp_str = str(d.impressions) if d.impressions is not None else "null"
        clk_str = str(d.clicks) if d.clicks is not None else "null"
        if d.clicks is not None and d.impressions is not None and d.impressions > 0:
            ctr_str = f"{(d.clicks / d.impressions) * 100.0:.2f}%"
        else:
            ctr_str = "N/A"

        deliv_outcomes = sorted(
            outcomes_by_delivery.get(d.delivery_id, ()),
            key=lambda r: natural_sort_key(r.record.report_id),
        )
        funnel_parts: list[str] = []
        primary_parts: list[str] = []
        for rep in deliv_outcomes:
            r = rep.record
            if rep.matches_success_event:
                if (
                    rep.status == "available"
                    and r.count is not None
                    and r.count > 0
                    and d.spend_usd is not None
                ):
                    cpo_str = f"${d.spend_usd / r.count:.2f}"
                elif rep.status == "pending":
                    cpo_str = "pending"
                else:
                    cpo_str = "N/A"
                primary_parts.append(
                    f"`{r.report_id}` ({r.event}={_fmt_opt(r.count)}, "
                    f"reported_on={r.reported_on}, status={rep.status}, CPO={cpo_str})"
                )
            else:
                funnel_parts.append(
                    f"`{r.report_id}` ({r.event}={_fmt_opt(r.count)}, "
                    f"reported_on={r.reported_on}, status={rep.status})"
                )

        deliv_sec = sorted(
            secondary_by_delivery.get(d.delivery_id, ()),
            key=lambda s: natural_sort_key(s.record.report_id),
        )
        sec_parts: list[str] = []
        for srep in deliv_sec:
            sr = srep.record
            num_den = f"{_fmt_opt(sr.numerator)}/{_fmt_opt(sr.denominator)}"
            rate_str = f"{srep.rate_pct:.2f}%" if srep.rate_pct is not None else "null"
            limit_note = (
                f", meets_limit={'yes' if srep.meets_limit else 'no'}"
                if srep.meets_limit is not None
                else ""
            )
            sec_parts.append(
                f"`{sr.report_id}` ({sr.metric}, status={srep.status}, {num_den}={rate_str}"
                f"{limit_note}, reported_on={sr.reported_on}, settles_on={_fmt_opt(sr.settles_on)})"
            )

        rows.append(
            f"| `{d.delivery_id}` | `{d.ad_id}` | `{d.scope_id}` | {_fmt_eligibility(view)} | "
            f"`{d.delivery_date}` | {spend_str} | {imp_str} | {clk_str} | {ctr_str} | "
            f"{'; '.join(funnel_parts) if funnel_parts else 'none'} | "
            f"{'; '.join(primary_parts) if primary_parts else 'none'} | "
            f"{'; '.join(sec_parts) if sec_parts else 'none'} |"
        )
    return rows


def _render_per_ad_summary_table(evidence: CaseEvidenceBundle) -> list[str]:
    views_by_ad: dict[str, list[ScopedDeliveryView]] = {}
    for view in evidence.direct_deliveries:
        views_by_ad.setdefault(view.delivery.ad_id, []).append(view)

    outcomes_by_delivery: dict[str, list[ClassifiedOutcomeReport]] = {}
    for rep in evidence.direct_outcome_reports:
        outcomes_by_delivery.setdefault(rep.record.delivery_id, []).append(rep)

    ad_ids = sorted(
        {ad.ad_id for ad in evidence.campaign_ads} | set(views_by_ad.keys()),
        key=natural_sort_key,
    )
    rows: list[str] = [
        "| ad_id | direct_deliveries | total_spend | total_impressions | total_clicks | aggregate_CTR | funnel_event_totals | confirmed_primary_outcomes |",
        "|---|---|---:|---:|---:|---:|---|---|",
    ]
    for ad_id in ad_ids:
        views = sorted(
            views_by_ad.get(ad_id, ()),
            key=lambda v: natural_sort_key(v.delivery.delivery_id),
        )
        d_ids_str = ", ".join(f"`{v.delivery.delivery_id}`" for v in views) or "none"
        total_spend = sum(
            v.delivery.spend_usd for v in views if v.delivery.spend_usd is not None
        )
        total_impressions = sum(
            v.delivery.impressions for v in views if v.delivery.impressions is not None
        )
        total_clicks = sum(
            v.delivery.clicks for v in views if v.delivery.clicks is not None
        )
        agg_ctr = (
            f"{(total_clicks / total_impressions) * 100.0:.2f}%"
            if total_impressions > 0
            else "N/A"
        )

        funnel_totals: dict[str, int] = {}
        confirmed_primary = 0
        pending_primary = 0
        for view in views:
            for rep in outcomes_by_delivery.get(view.delivery.delivery_id, ()):
                if not rep.is_latest_snapshot:
                    continue
                if rep.matches_success_event:
                    if rep.status == "available" and rep.record.count is not None:
                        confirmed_primary += rep.record.count
                    elif rep.status == "pending":
                        pending_primary += 1
                elif rep.record.count is not None:
                    funnel_totals[rep.record.event] = (
                        funnel_totals.get(rep.record.event, 0) + rep.record.count
                    )

        funnel_str = (
            ", ".join(f"{evt}={cnt}" for evt, cnt in sorted(funnel_totals.items()))
            if funnel_totals
            else "none"
        )
        if confirmed_primary > 0:
            cpo_agg = f" (aggregate CPO=${total_spend / confirmed_primary:.2f})"
        else:
            cpo_agg = ""
        pending_note = f"; {pending_primary} pending report(s)" if pending_primary > 0 else ""
        primary_str = f"{confirmed_primary}{cpo_agg}{pending_note}"

        rows.append(
            f"| `{ad_id}` | {d_ids_str} | ${total_spend:.2f} | {total_impressions} | "
            f"{total_clicks} | {agg_ctr} | {funnel_str} | {primary_str} |"
        )
    return rows


def _parse_positive_int_env(env_var: str) -> int | None:
    raw = (os.environ.get(env_var) or "").strip()
    if not raw:
        return None
    try:
        value = int(raw)
    except ValueError:
        value = 0
    if value <= 0:
        raise LLMConfigurationError(f"{env_var} must be a positive integer.")
    return value


def _resolve_default_stage2_max_output_tokens() -> int:
    stage2_val = _parse_positive_int_env(STAGE2_MAX_OUTPUT_TOKENS_ENV_VAR)
    if stage2_val is not None:
        return stage2_val
    stage1_val = _parse_positive_int_env(STAGE1_MAX_OUTPUT_TOKENS_ENV_VAR)
    if stage1_val is not None:
        return stage1_val
    return DEFAULT_STAGE2_MAX_OUTPUT_TOKENS


class Stage2PromptBuilder:
    """Builds grounded, non-decision Stage 2 prompts with tool-use governance."""

    def __init__(self, max_output_tokens: int | None = None) -> None:
        if max_output_tokens is not None:
            if isinstance(max_output_tokens, bool) or max_output_tokens <= 0:
                raise LLMConfigurationError("max_output_tokens must be a positive integer.")
        self._max_output_tokens: int | None = max_output_tokens

    def build(
        self,
        foundation: AgentFoundation,
        stage1_context_markdown: str,
        evidence: CaseEvidenceBundle,
        tool_specs: Sequence[ToolSpec],
        *,
        max_tool_rounds: int = DEFAULT_MAX_TOOL_ROUNDS,
        max_total_tool_calls: int = DEFAULT_MAX_TOTAL_TOOL_CALLS,
        max_consecutive_error_rounds: int = DEFAULT_MAX_CONSECUTIVE_ERROR_ROUNDS,
        dataset_dir: Path | str | None = None,
    ) -> Stage2LLMRequest:
        """Build the system instruction, 5-part user prompt, and tool loop configuration."""
        if not isinstance(stage1_context_markdown, str) or not stage1_context_markdown.strip():
            raise LLMConfigurationError("stage1_context_markdown must be non-empty.")
        resolved_tokens = (
            self._max_output_tokens
            if self._max_output_tokens is not None
            else _resolve_default_stage2_max_output_tokens()
        )
        specs_tuple = tuple(tool_specs)
        return Stage2LLMRequest(
            system_instruction=self._build_system_instruction(),
            user_prompt=self._build_user_prompt(
                foundation=foundation,
                stage1_context_markdown=stage1_context_markdown,
                evidence=evidence,
                tool_specs=specs_tuple,
                max_tool_rounds=max_tool_rounds,
                max_total_tool_calls=max_total_tool_calls,
                dataset_dir=Path(dataset_dir) if dataset_dir is not None else None,
            ),
            tool_specs=specs_tuple,
            temperature=0.0,
            max_output_tokens=resolved_tokens,
            max_tool_rounds=max_tool_rounds,
            max_total_tool_calls=max_total_tool_calls,
            max_consecutive_error_rounds=max_consecutive_error_rounds,
        )

    def _build_system_instruction(self) -> str:
        subsections_list = "\n".join(
            f"{idx}. `### {heading}`"
            for idx, heading in enumerate(REQUIRED_STAGE2_SUBSECTIONS, start=1)
        )
        return (
            "You are a marketing analytics and creative analysis specialist executing "
            "Stage 2: Advertisement and Performance Analysis.\n"
            "Your ONLY role is to inspect relevant active-case advertisements, creative assets "
            "(copy, images, videos), and historical performance evidence available on or before "
            "`as_of`, and produce a structured, evidence-grounded Stage 2 analytical Markdown "
            "section to append to the case context file.\n\n"
            "FOUNDATION PRIORITY HIERARCHY:\n"
            "- `GOAL` (Part 1) and `POLICIES` (Part 2) are permanent, non-overridable governance "
            "documents and take strict priority over campaign briefs, case requests, and creative copy.\n\n"
            "CRITICAL NON-DECISION BOUNDARY:\n"
            "- Do NOT make final budget allocation or booking decisions.\n"
            "- Do NOT assign dollar amounts to specific advertisements or scopes (never write "
            "directives such as 'allocate $X to ad_Y', 'commit $X to scope_Z', 'leave $X unallocated', "
            "'Final Allocation:', `allocations_json`, `allocation_usd`, or `unallocated_budget_usd`).\n"
            "- Do NOT use decision-oriented labels (`Primary Recommendation`, `Secondary Recommendation`, "
            "`Final Recommendation`, `Recommended Winner`, `Recommended Ad`, `Booking Decision`) or "
            "prescriptive unallocated directives (`must remain unallocated`, `should remain unallocated`, "
            "`will be left unallocated`). Use neutral analytical labels instead: `Top Qualifying Candidate`, "
            "`Runner-Up Qualifying Candidate`, `Eligible-Scope Capacity Ceiling`, and "
            "`Budget-to-Capacity Gap`.\n"
            "- Downstream stages handle final allocation and experiment design decisions.\n\n"
            "EVIDENCE-BACKED CREATIVE INSPECTION RULES:\n"
            "- **Pixel-Before-Visual-Claim Rule:** Before making ANY visual description of an image or "
            "video (depicted subjects, scenes, lighting, color palette, framing, composition, on-image text, "
            "or visual differences), pixels MUST be attached via `retrieve_creative_asset`, "
            "`get_image_details(include_image_bytes=true)`, or `extract_video_frames(include_frame_bytes=true)`. "
            "Calling `get_image_details` with default `include_image_bytes=false` returns technical metadata "
            "ONLY (zero pixels attached) and CANNOT support visual descriptions. Filenames, file paths, and "
            "pixel dimensions are catalog identifiers ONLY and MUST NEVER be used to infer visual content. "
            "If pixels were not attached or were omitted due to size/budget caps, DO NOT describe visual "
            "content and explicitly state that visual pixel inspection was unavailable.\n"
            "- **Byte-Identical Reuse Rule:** For active-case assets sharing a verified `sha256` (listed in "
            "Part 4 and returned in `identical_to_asset_ids`), attach pixels for ONLY ONE representative "
            "asset and explicitly note that all assets in the group are byte-identical with zero visual difference.\n"
            "- **Limitation Disclosure Rule:** Explicitly disclose whenever `precomputed_creative_summary_available=false`, "
            "`transcript_available=false`, `separate_audio_extraction_available=false`, or whenever visual "
            "pixel inspection was unavailable or skipped.\n\n"
            "CAUSAL REASONING RULES (3-TIER DISCIPLINE):\n"
            "1. **Tier 1 — Valid Controlled Direct A/B Test:** Only when Part 4 confirms a visible direct "
            "multi-arm complete (`distinct_arms >= 2`), randomized, non-confounded A/B test with factors "
            "held fixed may you draw controlled causal conclusions between tested arms (citing `comparison_id`).\n"
            "2. **Tier 2 — Incomplete, Confounded, or Peer-Only A/B Test:** Flag single-arm, non-randomized, "
            "multi-variable/confounded, or peer-brand comparisons explicitly and DO NOT claim isolated causal "
            "attribution from them.\n"
            "3. **Tier 3 — Observational-Only Evidence (Zero Valid Direct A/B Tests):** When no valid direct "
            "controlled A/B test exists on or before `as_of`, frame ALL relationships between creative "
            "elements and performance strictly as observational associations or hypotheses with explicit "
            "hedges (`may have`, `appears associated with`, `hypothesized`, `observational only — cannot "
            "isolate causal effect`). NEVER claim that copy, CTAs, visuals, or creative elements 'caused', "
            "'drove', 'led to', 'proved', or 'isolated' performance differences.\n\n"
            "FACTUAL ACCURACY & DATE PRECISION RULES:\n"
            "- Treat the Deterministic Ground-Truth Tables in Part 4 as authoritative for all delivery, "
            "scope, eligibility, engagement, funnel, primary outcome, CPO, secondary metric, and date values.\n"
            "- Strictly distinguish `delivery_date`, `reported_on`, and `settles_on`; NEVER conflate a "
            "delivery date with a report's `reported_on` or `settles_on` date.\n"
            "- Never transpose `ad_id`, `scope_id`, `report_id`, or `Eligible (1)`/`Ineligible (0)` markers "
            "across delivery rows in Markdown tables.\n\n"
            "SELECTIVE TOOL-USE DISCIPLINE:\n"
            "1. Use the declared read-only tools selectively and purposefully — do NOT blindly call "
            "every tool on every asset.\n"
            "2. Match tools to asset media types: do not call video tools on image assets, do not "
            "call image tools on video assets, and do not call media tools on text-only ads.\n"
            "3. For image ads worth visual inspection, call `retrieve_creative_asset` (attaches pixels by "
            "default) or `get_image_details(include_image_bytes=true)` on ONE representative per unique "
            "`sha256` group. For video ads, check video metadata, video segment metrics, and extract frames "
            "at key timestamps (for example around drop-off windows or CTA moments).\n"
            "4. Never fabricate transcripts, spoken audio, precomputed creative summaries, visual details "
            "of uninspected images, or post-`as_of` results.\n"
            "5. Treat peer-brand advertisements strictly as quarantined, non-bookable directional "
            "context — never list a peer-brand ad as a bookable campaign candidate.\n"
            "6. Ground every factual claim strictly in Stage 1 context, Part 4 ground-truth tables, and "
            "tool outputs available on or before `as_of`. Cite exact IDs (`ad_id`, `asset_id`, `delivery_id`, "
            "`scope_id`, `report_id`, `segment_report_id`, `comparison_id`, `limit_id`) inline and in "
            "`### Evidence References`.\n\n"
            "REQUIRED OUTPUT STRUCTURE:\n"
            "- Emit ONLY the Stage 2 analytical body using ONLY the nine required level-3 (`###`) "
            "subsection headings below in this exact order, each with substantive grounded content "
            "(no placeholders).\n"
            "- Use level-4 (`####`) headings or bullet points for any per-ad or internal "
            "subdivisions inside those nine sections.\n"
            "- Never create additional level-3 (`###`) headings (so required subsections never "
            "split prematurely or appear empty), and do NOT emit any level-2 (`##`) headings in "
            "your final Markdown output (the Stage 2 level-2 section header and metadata block "
            "are added automatically by the writer).\n"
            "- Keep Stage 2 concise and analytical (under ~2,500 words); avoid repeating verbose "
            "Stage 1 prose, and summarize ineligible or quarantined peer deliveries compactly.\n"
            f"{subsections_list}\n"
        )

    def _build_user_prompt(
        self,
        *,
        foundation: AgentFoundation,
        stage1_context_markdown: str,
        evidence: CaseEvidenceBundle,
        tool_specs: Sequence[ToolSpec],
        max_tool_rounds: int,
        max_total_tool_calls: int,
        dataset_dir: Path | None = None,
    ) -> str:
        case = evidence.case
        lines: list[str] = [
            f"# Stage 2 Advertisement & Performance Analysis Input Package ({case.case_id})",
            "",
            "## Part 1: GOAL — Permanent Agent Mission",
            "",
            foundation.goal_markdown.strip(),
            "",
            "## Part 2: POLICIES — Permanent Business Rules",
            "",
            foundation.policies_markdown.strip(),
            "",
            "## Part 3: STAGE 1 ACCUMULATED CONTEXT",
            "",
            stage1_context_markdown.strip(),
            "",
            f"## Part 4: ACTIVE-CASE ADVERTISEMENT AND CREATIVE INVENTORY (as_of <= {case.as_of})",
            "",
            f"- **case_id:** `{case.case_id}` | **campaign_id:** `{evidence.campaign_id}` | "
            f"**as_of:** `{case.as_of}` | **decision_deadline:** `{case.decision_deadline}`",
            f"- **objective:** `{case.objective}` | **success_event:** `{case.success_event}` | "
            f"**secondary_metric:** `{case.secondary_metric} {case.secondary_operator} {case.secondary_limit_pct:g}%`",
            "",
            (
                "> **Catalog Identifier Rule:** Filenames, file paths, and pixel dimensions are "
                "catalog identifiers ONLY and MUST NEVER be used to infer depicted subjects, "
                "scenes, lighting, style, or visual differences."
            ),
            "",
        ]

        fingerprints: dict[str, AssetFingerprint] = {}
        identical_groups: tuple[tuple[str, tuple[str, ...]], ...] = ()
        if dataset_dir is not None:
            fingerprints, identical_groups = build_active_asset_fingerprints(
                evidence.ad_media_assets,
                dataset_dir,
            )

        assets_by_ad: dict[str, list[str]] = {}
        for asset in sorted(
            evidence.ad_media_assets,
            key=lambda m: (natural_sort_key(m.ad_id), m.position),
        ):
            asset_id = f"{asset.ad_id}:asset_{asset.position}"
            fp = fingerprints.get(asset_id)
            if fp is not None and fp.sha256 is not None:
                sha_note = f", sha256=`{fp.sha256[:16]}`"
            elif dataset_dir is not None:
                sha_note = ", sha256=missing"
            else:
                sha_note = ""
            assets_by_ad.setdefault(asset.ad_id, []).append(
                f"`{asset_id}` ({asset.media_type}, `{asset.media_path}`{sha_note})"
            )

        deliveries_by_ad: dict[str, list[str]] = {}
        for view in (*evidence.direct_deliveries, *evidence.peer_deliveries):
            deliveries_by_ad.setdefault(view.delivery.ad_id, []).append(view.delivery.delivery_id)

        seg_count_by_ad: dict[str, int] = {}
        delivery_to_ad = {
            view.delivery.delivery_id: view.delivery.ad_id
            for view in (*evidence.direct_deliveries, *evidence.peer_deliveries)
        }
        for seg in (*evidence.direct_video_segments, *evidence.peer_video_segments):
            if seg.reported_on <= case.as_of and seg.delivery_id in delivery_to_ad:
                ad_id = delivery_to_ad[seg.delivery_id]
                seg_count_by_ad[ad_id] = seg_count_by_ad.get(ad_id, 0) + 1

        lines.append("### Campaign Advertisements (Active Case)")
        if evidence.campaign_ads:
            for ad in evidence.campaign_ads:
                d_ids = sorted(deliveries_by_ad.get(ad.ad_id, ()), key=natural_sort_key)
                media_desc = "; ".join(assets_by_ad.get(ad.ad_id, ())) or "none (text-only)"
                lines.append(
                    f"- `{ad.ad_id}` | brand=`{_fmt_opt(ad.brand)}` | cta=`{_fmt_opt(ad.cta)}` | "
                    f"visible_deliveries={len(d_ids)} ({', '.join(d_ids) if d_ids else 'none'}) | "
                    f"visible_video_segments={seg_count_by_ad.get(ad.ad_id, 0)} | "
                    f"assets=[{media_desc}] | copy={_fmt_opt(ad.ad_copy)}"
                )
        else:
            lines.append("- None visible on or before `as_of`.")
        lines.append("")

        lines.append("### Quarantined Peer-Brand Advertisements (NON-BOOKABLE DIRECTIONAL CONTEXT ONLY)")
        if evidence.peer_ads:
            for ad in evidence.peer_ads:
                d_ids = sorted(deliveries_by_ad.get(ad.ad_id, ()), key=natural_sort_key)
                media_desc = "; ".join(assets_by_ad.get(ad.ad_id, ())) or "none (text-only)"
                lines.append(
                    f"- `{ad.ad_id}` [PEER NON-BOOKABLE] | brand=`{_fmt_opt(ad.brand)}` | "
                    f"cta=`{_fmt_opt(ad.cta)}` | "
                    f"visible_deliveries={len(d_ids)} ({', '.join(d_ids) if d_ids else 'none'}) | "
                    f"visible_video_segments={seg_count_by_ad.get(ad.ad_id, 0)} | "
                    f"assets=[{media_desc}] | copy={_fmt_opt(ad.ad_copy)}"
                )
        else:
            lines.append("- None visible on or before `as_of`.")
        lines.append("")

        if dataset_dir is not None:
            lines.append("### Byte-Identical Creative Asset Groups (Verified SHA-256)")
            if identical_groups:
                for sha_hex, group_aids in identical_groups:
                    aids_fmt = ", ".join(f"`{aid}`" for aid in group_aids)
                    lines.append(
                        f"- `sha256={sha_hex[:16]}...` ({len(group_aids)} assets): {aids_fmt} — "
                        "**BYTE-IDENTICAL MEDIA FILES — ZERO VISUAL DIFFERENCE** (attach pixels for "
                        "at most ONE representative asset; do not claim visual differences between them)."
                    )
            else:
                lines.append(
                    "- No byte-identical multi-asset groups detected among active-case media files."
                )
            lines.append("")

        # Area 2: Controlled Experiment (A/B Test) Evidence Status
        lines.append(
            f"### Controlled Experiment (A/B Test) Evidence Status (reported_on <= {case.as_of})"
        )
        if not evidence.direct_ab_tests:
            lines.append(
                f"- **Direct A/B Tests Visible:** 0 — NO randomized controlled experiments exist "
                f"for `{case.case_id}` on or before `{case.as_of}`. All creative-to-performance "
                "relationships are strictly observational; use epistemic hedges (`may have`, "
                "`hypothesized`, `observational only`) and do NOT assert causal isolation."
            )
        else:
            valid_direct_count = sum(
                1 for grp in evidence.direct_ab_tests if is_ab_test_group_valid_controlled(grp)
            )
            lines.append(
                f"- **Direct A/B Tests Visible:** {len(evidence.direct_ab_tests)} "
                f"(valid non-confounded multi-arm controlled experiments: {valid_direct_count})"
            )
            if not has_valid_direct_ab_test(evidence):
                lines.append(
                    "- **WARNING:** ZERO valid non-confounded multi-arm controlled direct A/B tests "
                    "exist; treat all listed comparisons as incomplete/confounded and apply strict "
                    "observational-only causal reasoning."
                )
            lines.append(
                "| comparison_id | reported_on | distinct_arms | multi_arm_complete | "
                "valid_controlled | arm_deliveries | assignment_method | changed_element | held_fixed |"
            )
            lines.append("|---|---|---:|---|---|---|---|---|---|")
            for grp in evidence.direct_ab_tests:
                is_valid = is_ab_test_group_valid_controlled(grp)
                valid_label = (
                    "YES (valid controlled)"
                    if is_valid
                    else "NO (incomplete/confounded — DO NOT isolate causality)"
                )
                arms_desc = ", ".join(
                    f"`{arm.arm_id}`:`{arm.delivery_id}`" for arm in grp.arms
                )
                lines.append(
                    f"| `{grp.comparison_id}` | `{grp.reported_on}` | {grp.distinct_arm_count} | "
                    f"{'yes' if grp.is_multi_arm_complete else 'no'} | {valid_label} | "
                    f"{arms_desc} | {_md_cell(grp.assignment_method)} | "
                    f"{_md_cell(grp.changed_element)} | {_md_cell(grp.held_fixed)} |"
                )
        if evidence.peer_ab_tests:
            lines.append("")
            lines.append(
                "- **Quarantined Peer-Brand A/B Tests (NON-BOOKABLE, DO NOT USE AS DIRECT CAUSAL PROOF):**"
            )
            for grp in evidence.peer_ab_tests:
                arms_desc = ", ".join(
                    f"`{arm.arm_id}`:`{arm.delivery_id}`" for arm in grp.arms
                )
                lines.append(
                    f"  - `{grp.comparison_id}` [PEER QUARANTINED] | reported_on=`{grp.reported_on}` | "
                    f"distinct_arms={grp.distinct_arm_count} | arms=[{arms_desc}] | "
                    f"changed_element={_md_cell(grp.changed_element)}"
                )
        lines.append("")

        # Area 3: Deterministic Ground-Truth Tables (strictly as_of-filtered)
        lines.append(
            f"### Deterministic Delivery, Engagement, Funnel, Outcome & Secondary Metric Table (as_of <= {case.as_of})"
        )
        if evidence.direct_deliveries:
            lines.extend(
                _render_delivery_table_rows(
                    evidence.direct_deliveries,
                    evidence.direct_outcome_reports,
                    evidence.direct_secondary_reports,
                )
            )
        else:
            lines.append("- None visible on or before `as_of`.")
        lines.append("")

        if evidence.peer_deliveries:
            lines.append(
                f"### Quarantined Peer-Brand Delivery Table (NON-BOOKABLE DIRECTIONAL CONTEXT ONLY, as_of <= {case.as_of})"
            )
            lines.extend(
                _render_delivery_table_rows(
                    evidence.peer_deliveries,
                    evidence.peer_outcome_reports,
                    evidence.peer_secondary_reports,
                )
            )
            lines.append("")

        lines.append(
            f"### Per-Ad Aggregated Delivery & Engagement Summary (Direct Deliveries, as_of <= {case.as_of})"
        )
        if evidence.campaign_ads or evidence.direct_deliveries:
            lines.extend(_render_per_ad_summary_table(evidence))
        else:
            lines.append("- None visible on or before `as_of`.")
        lines.append("")

        tool_names_str = ", ".join(f"`{spec.name}`" for spec in tool_specs)
        subsections_inline = ", ".join(f"`### {s}`" for s in REQUIRED_STAGE2_SUBSECTIONS)
        lines.extend(
            [
                "## Part 5: STAGE 2 ANALYSIS AND TOOL-USE INSTRUCTIONS",
                "",
                f"- **Available Read-Only Tools:** {tool_names_str}",
                f"- **Tool Loop Budget:** up to `{max_tool_rounds}` tool-calling rounds and "
                f"`{max_total_tool_calls}` total tool calls.",
                (
                    "1. **Pixel-Before-Visual-Claim, Byte-Identical Reuse & Limitation Disclosure:** "
                    "Inspect creatives selectively using media-appropriate tools. Before describing ANY "
                    "visual content of an image or video, attach pixels via `retrieve_creative_asset`, "
                    "`get_image_details(include_image_bytes=true)`, or `extract_video_frames(include_frame_bytes=true)`. "
                    "Never infer visuals from filenames, paths, dimensions, or metadata-only calls. For "
                    "byte-identical assets sharing a verified `sha256`, attach pixels for at most ONE "
                    "representative asset and state zero visual difference across the group. Explicitly "
                    "disclose whenever `precomputed_creative_summary_available=false`, `transcript_available=false`, "
                    "or visual pixel inspection was unavailable/skipped. If an ad has no video assets, state "
                    "that explicitly in `### Video Analysis` without inventing video data."
                ),
                (
                    "2. **3-Tier Causal Reasoning Discipline:** Follow the Controlled Experiment Evidence "
                    "Status in Part 4. Draw controlled causal conclusions ONLY from valid non-confounded "
                    "multi-arm direct A/B tests. Flag incomplete, confounded, or peer-brand comparisons as "
                    "non-causal. When zero valid direct A/B tests exist, treat all creative-to-performance "
                    "patterns strictly as observational associations/hypotheses using explicit hedges "
                    "(`may have`, `hypothesized`, `observational only — cannot isolate causal effect`)."
                ),
                (
                    "3. **Factual Accuracy — Date Precision, Quantitative Grounding & Table Transcription Integrity:** "
                    "Use the Part 4 deterministic tables as ground truth for all numbers, IDs, and dates. "
                    "**Date Precision Rule:** Strictly separate `delivery_date`, `reported_on`, and `settles_on` — "
                    "never substitute a `delivery_date` for a report's `reported_on` or `settles_on`. "
                    "**Quantitative Grounding Rule:** Cite exact spend, impressions, clicks, CTR, funnel counts, "
                    "confirmed primary outcomes, CPO, and secondary metric rates. "
                    "**Table Transcription Integrity Rule:** Verify every Markdown table row preserves exact "
                    "`delivery_id` -> `ad_id`, `scope_id`, `report_id`, and `Eligible (1)`/`Ineligible (0)` mappings."
                ),
                (
                    f"4. **Required 9 Level-3 (`###`) Subsections in Exact Order (Zero `##` Headings, "
                    f"Zero Extra `###` Headings):** Emit ONLY these nine `###` subsection headings in "
                    f"exact order: {subsections_inline}. Use `####` headings or bullet points for any "
                    "per-ad or internal subdivisions inside those sections — never create additional "
                    "`###` headings."
                ),
                (
                    "5. **Strict Non-Decision Boundary & Quarantine:** Do NOT recommend dollar allocations "
                    "or booking plans, do NOT use decision-oriented labels (`Primary Recommendation`, "
                    "`Secondary Recommendation`, `Final Recommendation`, `Recommended Winner`, `Recommended Ad`, "
                    "`Booking Decision`), and do NOT write prescriptive unallocated directives (`must remain "
                    "unallocated`, `should remain unallocated`). Use neutral analytical labels (`Top Qualifying "
                    "Candidate`, `Runner-Up Qualifying Candidate`, `Eligible-Scope Capacity Ceiling`, "
                    "`Budget-to-Capacity Gap`), never cite post-`as_of` data, and keep peer-brand ads "
                    "strictly quarantined as non-bookable directional context."
                ),
                "",
            ]
        )

        return "\n".join(lines)


__all__ = ["Stage2PromptBuilder"]
