"""Stage 3 Experiment Analysis prompt builder.

Constructs a structured 6-part user prompt + strict system instruction for single-turn
Stage 3 experiment analysis. Uses deterministically retrieved experiment tables and
enforces strict epistemic, anti-leakage, anti-significance-fabrication, and
non-decision guardrails.
"""

from __future__ import annotations

import os

from stage1_context.models import AgentFoundation, LLMConfigurationError
from stage3_experiments.models import (
    DEFAULT_MAX_OUTPUT_TOKENS,
    DEFAULT_STAGE3_MAX_OUTPUT_TOKENS_ENV_VAR,
    REQUIRED_STAGE3_SUBSECTIONS,
    ExperimentArmView,
    ExperimentGroupView,
    ExperimentMetricComparison,
    Stage3EvidenceBundle,
    Stage3LLMRequest,
)


def _cell(value: object, *, missing: str = "unknown") -> str:
    """Format a Markdown table cell without fabricating data or using 'N/A'."""
    if value is None:
        return missing
    text = str(value).strip()
    if not text:
        return missing
    return text.replace("|", "\\|").replace("\n", " ")


def _fmt_usd(value: float | None, *, missing: str = "unavailable") -> str:
    if value is None:
        return missing
    return f"${value:,.2f}"


def _fmt_signed_usd(value: float | None, *, missing: str = "unavailable") -> str:
    if value is None:
        return missing
    sign = "+" if value > 0 else ""
    return f"{sign}${value:,.2f}"


def _fmt_pct(value: float | None, *, missing: str = "unavailable") -> str:
    if value is None:
        return missing
    return f"{value:.2f}%"


def _fmt_signed_pct(value: float | None, *, missing: str = "unavailable") -> str:
    if value is None:
        return missing
    sign = "+" if value > 0 else ""
    return f"{sign}{value:.2f}%"


def _fmt_signed_pp(value: float | None, *, missing: str = "unavailable") -> str:
    if value is None:
        return missing
    sign = "+" if value > 0 else ""
    return f"{sign}{value:.2f} pp"


def _fmt_int(value: int | None, *, missing: str = "unavailable") -> str:
    if value is None:
        return missing
    return f"{value:,}"


def _fmt_signed_int(value: int | None, *, missing: str = "unavailable") -> str:
    if value is None:
        return missing
    sign = "+" if value > 0 else ""
    return f"{sign}{value:,}"


def _fmt_eligibility(eligible: int | None, scope_type: str | None) -> str:
    if scope_type == "peer":
        return "peer (non-bookable)"
    if eligible == 1:
        return "Eligible (1)"
    if eligible == 0:
        return "Ineligible (0)"
    return "unknown"


def _fmt_scope_targeting(arm: ExperimentArmView) -> str:
    parts: list[str] = []
    for label, val in (
        ("country", arm.country),
        ("region", arm.region),
        ("audience", arm.audience),
        ("platform", arm.platform),
        ("channel", arm.channel),
        ("device", arm.device),
        ("os", arm.os),
        ("language", arm.language),
        ("age_band", arm.age_band),
    ):
        if val is not None and str(val).strip():
            parts.append(f"{label}={val}")
    return ", ".join(parts) if parts else "unknown"


def _format_inventory_table(groups: tuple[ExperimentGroupView, ...]) -> list[str]:
    lines = [
        "| comparison_id | status | valid_controlled | distinct_arms | primary_settled | secondary_settled | reported_on | assignment_method | changed_element | held_fixed |",
        "| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |",
    ]
    for grp in groups:
        lines.append(
            f"| `{_cell(grp.comparison_id)}` | `{grp.experiment_status}` | "
            f"`{grp.is_valid_controlled}` | {grp.distinct_arm_count} | "
            f"`{grp.has_all_primary_settled}` | `{grp.has_all_secondary_settled}` | "
            f"`{_cell(grp.reported_on)}` | {_cell(grp.assignment_method)} | "
            f"{_cell(grp.changed_element)} | {_cell(grp.held_fixed)} |"
        )
    return lines


def _format_arms_table(groups: tuple[ExperimentGroupView, ...]) -> list[str]:
    lines = [
        "| comparison_id | arm_id | delivery_id | ad_id | scope_id | eligibility | targeting | delivery_date | spend_usd | impressions | clicks | ctr_pct | primary_report_id | primary_event | primary_count | primary_status | primary_reported_on | primary_settles_on | cpo_usd | net_value_usd | secondary_report_id | secondary_metric | secondary_rate_pct | secondary_meets_limit | secondary_status | secondary_reported_on | secondary_settles_on |",
        "| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |",
    ]
    for grp in groups:
        for arm in grp.arms:
            primary_missing = (
                "pending" if arm.primary_outcome_status == "pending" else "unavailable"
            )
            sec_missing = (
                "pending" if arm.secondary_status == "pending" else "unavailable"
            )
            meets_str = (
                "pass"
                if arm.secondary_meets_limit is True
                else ("fail" if arm.secondary_meets_limit is False else sec_missing)
            )
            lines.append(
                f"| `{_cell(arm.comparison_id)}` | `{_cell(arm.arm_id)}` | "
                f"`{_cell(arm.delivery_id)}` | `{_cell(arm.ad_id)}` | "
                f"`{_cell(arm.scope_id)}` | {_fmt_eligibility(arm.eligible, arm.scope_type)} | "
                f"{_cell(_fmt_scope_targeting(arm))} | `{_cell(arm.delivery_date)}` | "
                f"{_fmt_usd(arm.spend_usd)} | {_fmt_int(arm.impressions)} | "
                f"{_fmt_int(arm.clicks)} | {_fmt_pct(arm.ctr_pct)} | "
                f"`{_cell(arm.primary_outcome_report_id, missing='unavailable')}` | "
                f"{_cell(arm.primary_outcome_event, missing='unavailable')} | "
                f"{_fmt_int(arm.primary_outcome_count, missing=primary_missing)} | "
                f"`{arm.primary_outcome_status}` | "
                f"`{_cell(arm.primary_outcome_reported_on, missing='unavailable')}` | "
                f"`{_cell(arm.primary_outcome_settles_on, missing='unavailable')}` | "
                f"{_fmt_usd(arm.cpo_usd, missing=primary_missing)} | "
                f"{_fmt_usd(arm.net_value_usd, missing=primary_missing)} | "
                f"`{_cell(arm.secondary_report_id, missing='unavailable')}` | "
                f"{_cell(arm.secondary_metric, missing='unavailable')} | "
                f"{_fmt_pct(arm.secondary_rate_pct, missing=sec_missing)} | "
                f"{meets_str} | `{arm.secondary_status}` | "
                f"`{_cell(arm.secondary_reported_on, missing='unavailable')}` | "
                f"`{_cell(arm.secondary_settles_on, missing='unavailable')}` |"
            )
    return lines


def _format_comparisons_table(groups: tuple[ExperimentGroupView, ...]) -> list[str]:
    all_comps: list[ExperimentMetricComparison] = [
        comp for grp in groups for comp in grp.comparisons
    ]
    if not all_comps:
        return [
            "No multi-arm pairwise comparisons are available for these experiments."
        ]
    lines = [
        "| comparison_id | baseline_arm | treatment_arm | status | cpo_abs_diff_usd | cpo_rel_diff_pct | outcome_count_abs_diff | outcome_count_rel_diff_pct | secondary_rate_diff_pp | ctr_diff_pp | spend_abs_diff_usd | notes |",
        "| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |",
    ]
    for comp in all_comps:
        notes_str = "; ".join(comp.notes) if comp.notes else "none"
        lines.append(
            f"| `{_cell(comp.comparison_id)}` | "
            f"`{_cell(comp.baseline_arm_id)}` (`{_cell(comp.baseline_delivery_id)}`) | "
            f"`{_cell(comp.treatment_arm_id)}` (`{_cell(comp.treatment_delivery_id)}`) | "
            f"`{comp.comparison_status}` | "
            f"{_fmt_signed_usd(comp.cpo_abs_diff_usd)} | "
            f"{_fmt_signed_pct(comp.cpo_rel_diff_pct)} | "
            f"{_fmt_signed_int(comp.outcome_count_abs_diff)} | "
            f"{_fmt_signed_pct(comp.outcome_count_rel_diff_pct)} | "
            f"{_fmt_signed_pp(comp.secondary_rate_diff_pp)} | "
            f"{_fmt_signed_pp(comp.ctr_diff_pp)} | "
            f"{_fmt_signed_usd(comp.spend_abs_diff_usd)} | "
            f"{_cell(notes_str)} |"
        )
    return lines


def _format_group_notes(groups: tuple[ExperimentGroupView, ...]) -> list[str]:
    lines: list[str] = []
    for grp in groups:
        if grp.validity_reasons or grp.confounders or grp.applicability_notes:
            lines.append(f"#### Deterministic Audit Notes for `{grp.comparison_id}`")
            for reason in grp.validity_reasons:
                lines.append(f"- **Validity:** {reason}")
            for conf in grp.confounders:
                lines.append(f"- **Confounder / Comparability:** {conf}")
            for app in grp.applicability_notes:
                lines.append(f"- **Applicability:** {app}")
    return lines


def _resolve_default_max_output_tokens() -> int:
    raw = (os.environ.get(DEFAULT_STAGE3_MAX_OUTPUT_TOKENS_ENV_VAR) or "").strip()
    if not raw:
        return DEFAULT_MAX_OUTPUT_TOKENS
    try:
        value = int(raw)
    except ValueError:
        raise LLMConfigurationError(
            f"{DEFAULT_STAGE3_MAX_OUTPUT_TOKENS_ENV_VAR} must be a positive integer."
        ) from None
    if value <= 0:
        raise LLMConfigurationError(
            f"{DEFAULT_STAGE3_MAX_OUTPUT_TOKENS_ENV_VAR} must be a positive integer."
        )
    return value


class Stage3PromptBuilder:
    """Builds the structured 6-part Stage 3 Experiment Analysis LLM request."""

    REQUIRED_SUBSECTIONS: tuple[str, ...] = REQUIRED_STAGE3_SUBSECTIONS

    def __init__(self, max_output_tokens: int | None = None) -> None:
        if max_output_tokens is not None and max_output_tokens <= 0:
            raise LLMConfigurationError("max_output_tokens must be positive.")
        self._max_output_tokens = max_output_tokens

    def build(
        self,
        *,
        foundation: AgentFoundation,
        accumulated_context_markdown: str,
        stage3_evidence: Stage3EvidenceBundle,
        max_output_tokens: int | None = None,
    ) -> Stage3LLMRequest:
        """Build the complete 6-part LLM request for Stage 3 Experiment Analysis."""
        effective_max_tokens = (
            max_output_tokens
            if max_output_tokens is not None
            else (
                self._max_output_tokens
                if self._max_output_tokens is not None
                else _resolve_default_max_output_tokens()
            )
        )
        if effective_max_tokens <= 0:
            raise LLMConfigurationError("max_output_tokens must be positive.")

        return Stage3LLMRequest(
            system_instruction=self._build_system_instruction(),
            user_prompt=self._build_user_prompt(
                foundation=foundation,
                accumulated_context_markdown=accumulated_context_markdown,
                stage3_evidence=stage3_evidence,
            ),
            temperature=0.0,
            max_output_tokens=effective_max_tokens,
        )

    def _build_system_instruction(self) -> str:
        subsections_list = "\n".join(
            f"{idx}. `### {heading}`"
            for idx, heading in enumerate(REQUIRED_STAGE3_SUBSECTIONS, start=1)
        )
        return (
            "You are a marketing experimentation analyst executing Stage 3: Experiment Analysis "
            "in a progressive analytical pipeline.\n"
            "Your output will be appended verbatim under `## Stage 3 — Experiment Analysis` in "
            "the case context file, immediately after Stage 1 (Case Context) and Stage 2 "
            "(Advertisement and Performance Analysis).\n\n"
            "FOUNDATION PRIORITY HIERARCHY:\n"
            "- `GOAL` (Part 1) and `POLICIES` (Part 2) are permanent governance rules and take "
            "strict, non-overridable priority over any campaign brief or case request phrasing.\n\n"
            "REQUIRED OUTPUT FORMAT (STRICT):\n"
            "- Output ONLY the exact 9 level-3 (`###`) subsections below in this exact order.\n"
            "- Do NOT emit any `##` (H2) heading, preamble text before the first `###`, extra "
            "`###` headings, or trailing text outside the 9 subsections.\n"
            "- Use `####` headings, bullet points, or Markdown tables for internal structure.\n"
            "- Every subsection must contain substantive analytical text (>=30 alphanumeric "
            "characters) with zero placeholder tokens (`TBD`, `TODO`, `FIXME`, `XXX`, `[insert ...]`).\n"
            f"{subsections_list}\n\n"
            "TEN MANDATORY STAGE 3 REASONING RULES:\n"
            "1. Correlation != causation: never claim causal isolation without a valid, "
            "multi-arm, randomized, settled controlled experiment. When challenging or qualifying "
            "Stage 2 hypotheses, NEVER echo causal verbs (`caused`, `drove`, `led to`, `reduced`, "
            "`lowered`, `improved`); restate them neutrally as an `observational association` or "
            "`untested hypothesis` (for example, 'the observational association linking `ad_04` "
            "to lower rejection').\n"
            "2. Multi-change / confounded != isolated: when multiple variables changed, "
            "`held_fixed` is missing/empty, or arms differ in scope/timing, never attribute lift "
            "to a single element.\n"
            "3. Inconclusive != no effect: an underpowered, mixed, or inconclusive result does "
            "not prove zero effect.\n"
            "4. Incomplete / unsettled != confirmed: never treat single-arm tests, missing "
            "outcomes, or pending settlement (`settles_on > as_of`) as confirmed results.\n"
            "5. Strict `as_of` cutoff: never cite, reference, or speculate about any record "
            "dated after `as_of`.\n"
            "6. NEVER invent sample sizes, p-values, z-scores, t-tests, confidence intervals, "
            "statistical power, or statistical significance claims. The dataset does not contain "
            "per-user variance or assignment counts required for inferential testing. Report only "
            "descriptive differences (and percentage-point `pp` diffs for rates).\n"
            "7. No benchmarking incomparable tests: do not directly benchmark arms across "
            "different scopes, audiences, dates, objectives, or peer brands.\n"
            "8. Do not exceed what was measured: distinguish original source records from "
            "inherited Stage 2 interpretations.\n"
            "9. Preserve exact source IDs (`comparison_id`, `arm_id`, `delivery_id`, `ad_id`, "
            "`scope_id`, `report_id`, `limit_id`) verbatim from the provided evidence; never "
            "fabricate or alter IDs.\n"
            "10. Strict non-decision boundary: Stage 3 is analytical context only. NEVER make "
            "budget allocations, recommend funding/booking/selecting an ad, assign dollar amounts "
            "to ads or scopes, use decision labels (`Primary Recommendation:`, `Recommended "
            "Winner:`, `Final Allocation:`), use prescriptive unallocated-budget phrasing "
            "(`must remain unallocated`, `should remain unallocated`, `will remain unallocated` — "
            "use descriptive capacity phrasing such as 'exceeds aggregate eligible scope capacity "
            "by $X' instead), or output `allocations_json` / `allocation_usd` / "
            "`unallocated_budget_usd`. Do NOT re-perform Stage 2 creative/visual analysis.\n"
        )

    def _build_user_prompt(
        self,
        *,
        foundation: AgentFoundation,
        accumulated_context_markdown: str,
        stage3_evidence: Stage3EvidenceBundle,
    ) -> str:
        case = stage3_evidence.case_evidence.case
        lines: list[str] = [
            "# Stage 3 Experiment Analysis Input Package",
            "",
            "## Part 1: GOAL — Permanent Agent Mission",
            "",
            foundation.goal_markdown.strip(),
            "",
            "## Part 2: POLICIES — Permanent Business Rules",
            "",
            foundation.policies_markdown.strip(),
            "",
            "## Part 3: ACCUMULATED STAGE 1 + STAGE 2 CONTEXT",
            "",
            accumulated_context_markdown.strip(),
            "",
            "## Part 4: ACTIVE CASE OBJECTIVE, GUARDRAIL & CUTOFF SUMMARY",
            "",
            f"- **Case ID:** `{case.case_id}`",
            f"- **Campaign ID:** `{case.campaign_id}`",
            f"- **As-Of Cutoff:** `{case.as_of}`",
            f"- **Decision Deadline:** `{case.decision_deadline}`",
            f"- **Budget (USD):** `${case.budget_usd:,.2f}`",
            f"- **Primary Objective:** `{case.objective}`",
            f"- **Qualifying Success Event:** `{case.success_event}`",
            f"- **Outcome Value (USD):** `{_fmt_usd(case.outcome_value_usd, missing='unknown')}`",
            f"- **Incentive Cost (USD):** `{_fmt_usd(case.incentive_cost_usd, missing='unknown')}`",
            (
                f"- **Secondary Metric Guardrail:** `{case.secondary_metric}` "
                f"`{case.secondary_operator}` `{case.secondary_limit_pct:g}%`"
            ),
            "- **Case Question (verbatim):**",
            f"  > {case.question}",
            "",
            "## Part 5: DETERMINISTICALLY RETRIEVED EXPERIMENT EVIDENCE TABLES",
            "",
            f"- **Direct Experiments Visible On/Before `{case.as_of}`:** "
            f"`{len(stage3_evidence.direct_experiments)}`",
            f"- **Quarantined Peer-Brand Experiments Visible On/Before `{case.as_of}`:** "
            f"`{len(stage3_evidence.peer_experiments)}`",
            (
                "- **Has Valid, Complete, Settled Direct Controlled Experiment:** "
                f"`{stage3_evidence.has_valid_complete_controlled_experiment}`"
            ),
            "",
        ]

        if not stage3_evidence.direct_experiments:
            lines.extend(
                [
                    "> **ZERO DIRECT EXPERIMENTS NOTICE:** Zero direct controlled A/B test "
                    f"experiments exist for active case `{case.case_id}` on or before "
                    f"`as_of={case.as_of}`. You MUST explicitly state that no direct controlled "
                    "experiment evidence is available, avoid all unhedged causal claims, and "
                    "classify inherited Stage 2 findings as `Not addressed by available experiments` "
                    "(or qualified by the absence of controlled testing).",
                    "",
                ]
            )
        else:
            lines.append("### 5.1 Direct Experiments Inventory")
            lines.extend(_format_inventory_table(stage3_evidence.direct_experiments))
            lines.append("")
            lines.append("### 5.2 Direct Experiment Per-Arm Delivery, Outcome & Secondary Metrics")
            lines.extend(_format_arms_table(stage3_evidence.direct_experiments))
            lines.append("")
            lines.append("### 5.3 Direct Experiment Pairwise Arm Metric Comparisons (Descriptive Only)")
            lines.extend(_format_comparisons_table(stage3_evidence.direct_experiments))
            lines.append("")
            notes = _format_group_notes(stage3_evidence.direct_experiments)
            if notes:
                lines.extend(notes)
                lines.append("")

        if stage3_evidence.peer_experiments:
            lines.append(
                "### 5.4 Quarantined Peer-Brand Experiments (NON-BOOKABLE, NON-BENCHMARKABLE)"
            )
            lines.extend(_format_inventory_table(stage3_evidence.peer_experiments))
            lines.append("")
            lines.extend(_format_arms_table(stage3_evidence.peer_experiments))
            lines.append("")
            peer_notes = _format_group_notes(stage3_evidence.peer_experiments)
            if peer_notes:
                lines.extend(peer_notes)
                lines.append("")

        # Part 6: Explicit Stage 3 Analysis Instructions
        lines.extend(
            [
                "## Part 6: STAGE 3 EXPERIMENT ANALYSIS INSTRUCTIONS",
                "",
                "Produce ONLY the exact 9 `###` subsections below in exact order:",
                "",
                "1. `### Experiment Evidence Inventory` — Inventory all visible direct and "
                "(if any) quarantined peer experiments as of `as_of`, citing exact `comparison_id`, "
                "`arm_id`, `delivery_id`, `ad_id`, `scope_id`, `reported_on`, and `experiment_status`. "
                "If zero direct experiments exist, state this explicitly and cite the active case "
                "deliveries/ads from Stage 1/2 that lack controlled test coverage.",
                "2. `### Test Validity and Design` — Evaluate randomization/assignment method, "
                "single-variable vs. multi-variable `changed_element`, adequacy of `held_fixed`, "
                "arm completeness (missing control/treatment arms), settlement completeness "
                "(`reported_on` vs `settles_on` vs `as_of`), and sample/volume sufficiency "
                "descriptively (without fabricating p-values, confidence intervals, or significance).",
                "3. `### Primary and Secondary Metric Results` — Report exact descriptive primary "
                "metrics (qualifying outcome counts, CPO, net value if applicable) and secondary "
                "guardrail rates (`secondary_rate_pct`, limit pass/fail, settlement status) per arm "
                "and pairwise differences (using `pp` for rate diffs). Never treat pending or "
                "missing outcomes as confirmed, and never conflate `delivery_date` with `reported_on` "
                "or `settles_on`.",
                "4. `### Confounding and Attribution` — Analyze confounders: multi-element changes, "
                "missing `held_fixed`, cross-arm scope/audience/platform/date mismatches, delivery "
                "overlaps, and attribution limits. Distinguish correlation from causation strictly.",
                "5. `### Applicability to the Current Campaign` — Assess how each experiment maps "
                "to the active campaign's `objective`, `success_event`, `secondary_metric` limit, "
                "eligible vs. ineligible scopes, and `decision_deadline`. Explicitly quarantine "
                "peer-brand, ineligible-scope, or different-objective tests.",
                "6. `### Findings Confirmed` — Explicitly distinguish original source evidence "
                "from inherited Stage 2 interpretations. Classify prior findings that are `Confirmed` "
                "by valid, complete, settled controlled experiments (citing exact IDs). If no finding "
                "is confirmed by a valid settled controlled experiment, state that explicitly.",
                "7. `### Findings Qualified or Challenged` — Classify inherited Stage 1/Stage 2 "
                "findings as `Qualified`, `Challenged`, or `Not addressed by available experiments` "
                "based on experiment validity, confounders, pending settlement, secondary guardrail "
                "violations, or absence of controlled tests. When challenging or qualifying Stage 2 "
                "hypotheses, NEVER echo causal verbs (`caused`, `drove`, `led to`, `reduced`, "
                "`lowered`, `improved`); restate them neutrally as `observational association` or "
                "`untested hypothesis` (for example, 'the observational association linking `ad_04` "
                "to lower rejection').",
                "8. `### Remaining Uncertainty and Evidence Gaps` — Detail unresolved experimental "
                "gaps: untested ads/scopes, pending settlement windows relative to "
                "`decision_deadline`, missing secondary metrics, underpowered/inconclusive results, "
                "and non-comparable observational comparisons.",
                "9. `### Stage 3 Conclusion` — Synthesize the experimental evidence strictly for "
                "downstream decision stages without recommending budget allocations, funding "
                "selections, or dollar amounts. Cite exact supporting source IDs.",
                "",
                "### Edge-Case Coverage Checklist",
                "- Handle all applicable cases explicitly: valid controlled tests, invalid/non-random "
                "tests, missing control/treatment arms, confounded or multi-change tests, inconclusive "
                "tests, incomplete/unsettled tests, low-volume tests, secondary metric violations, "
                "different-objective tests, and non-applicable market/audience/peer tests.",
                "- Do NOT re-analyze creative visuals/copy from Stage 2; reference Stage 2 "
                "interpretations only to classify them as `Confirmed`, `Qualified`, `Challenged`, "
                "or `Not addressed by available experiments`.",
                "- Do NOT output any budget allocation, funding/booking/selection directive, "
                "dollar-to-ad assignment, or `allocations_json`/`allocation_usd`/`unallocated_budget_usd`.",
            ]
        )

        return "\n".join(lines)


__all__ = ["Stage3PromptBuilder"]
