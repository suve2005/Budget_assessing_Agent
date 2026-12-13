"""Stage 4 prompt builder, JSON payload parser, and deterministic Markdown renderer."""

from __future__ import annotations

import json
import re
from typing import Any

from stage1_context.models import CaseEvidenceBundle, natural_sort_key
from stage3_experiments.models import Stage3EvidenceBundle
from stage4_decision.models import (
    DEFAULT_MAX_OUTPUT_TOKENS,
    REQUIRED_STAGE4_SUBSECTIONS,
    STAGE4_HEADING,
    DeterministicDecisionPlan,
    Stage4DecisionRecord,
    Stage4LLMRequest,
    format_usd_number,
)

_JSON_FENCE_RE = re.compile(r"^\s*```(?:json)?\s*\n?(.*?)\n?\s*```\s*$", re.DOTALL | re.IGNORECASE)


def parse_llm_json_payload(raw_text: str) -> dict[str, Any]:
    """Parse strict JSON from an LLM response, stripping optional Markdown fences."""
    cleaned = raw_text.strip()
    m = _JSON_FENCE_RE.match(cleaned)
    if m:
        cleaned = m.group(1).strip()
    try:
        parsed = json.loads(cleaned)
    except json.JSONDecodeError as exc:
        # Attempt to recover a top-level JSON object slice if surrounded by stray prose
        start = cleaned.find("{")
        end = cleaned.rfind("}")
        if start != -1 and end != -1 and end > start:
            try:
                parsed = json.loads(cleaned[start : end + 1])
            except json.JSONDecodeError:
                raise ValueError(f"Failed to parse Stage 4 LLM JSON output: {exc}") from None
        else:
            raise ValueError(f"Failed to parse Stage 4 LLM JSON output: {exc}") from None
    if not isinstance(parsed, dict):
        raise ValueError("Stage 4 LLM JSON output must be a JSON object.")
    return parsed


class Stage4PromptBuilder:
    """Constructs grounded Stage 4 prompts with locked deterministic allocations and metrics."""

    def build_request(
        self,
        *,
        goal_markdown: str,
        policies_markdown: str,
        case_evidence: CaseEvidenceBundle,
        plan: DeterministicDecisionPlan,
        stage3_evidence: Stage3EvidenceBundle | None = None,
        accumulated_context_markdown: str | None = None,
        brief_snippet: str | None = None,
        repair_feedback: tuple[str, ...] = (),
        max_output_tokens: int | None = DEFAULT_MAX_OUTPUT_TOKENS,
        timeout_seconds: float | None = None,
    ) -> Stage4LLMRequest:
        """Build a Stage4LLMRequest returning strict JSON for creative/comparison/rationale synthesis."""
        case = case_evidence.case

        system_instruction = (
            "You are an evidence-driven marketing budget allocation agent producing Stage 4 "
            "final investment synthesis for a scored marketing request.\n\n"
            "STRICT RULES:\n"
            "1. The deterministic rollout allocations, unallocated_budget_usd, and "
            "decision_metrics_json provided in the prompt are LOCKED by policy and exact arithmetic. "
            "Never contradict them or propose a different rollout budget split.\n"
            "2. Use ONLY evidence visible on or before the case as_of cutoff. NEVER mention, cite, "
            "or reference any post-as_of record ID, future report, or excluded record.\n"
            "3. Every source_id you emit MUST belong to the provided Allowed Source IDs list.\n"
            "4. Follow Policies 1–5 strictly:\n"
            "   - Policy 1: Pending secondary metrics cannot be funded; discuss settlement timing and "
            "whether pending ads could beat the current scope winner once settled.\n"
            "   - Policy 2: Strict primary-objective rank-order allocation with binding scope/ad caps.\n"
            "   - Policy 3: Rollout allocations and proposed experiments are strictly separate. "
            "Never deduct proposed test spend from allocations_json or unallocated_budget_usd. "
            "If the stakeholder question provides test prices/fees, include `estimated_cost_usd` "
            "(both arms + fees), `available_for_test_usd` (MUST equal unallocated_budget_usd), and "
            "`fits_budget` (estimated_cost_usd <= available_for_test_usd). Include `fits_deadline` "
            "ONLY when the request gives a deadline for the test result.\n"
            "   - Policy 4: Only recommend creative changes or proposed comparisons when the request "
            "or evidence (e.g., video segment metrics, controlled A/B tests, explicit stakeholder "
            "creative question) supports them. Otherwise return `[]` for creative_recommendations "
            "and/or comparisons. Do not attribute improvements to one element when multiple variables "
            "changed; do not benchmark incomparable peer ads.\n"
            "   - Policy 5: Answer EVERY stakeholder question and sub-question in `case.question` "
            "explicitly and concisely inside `rationale` AND `stakeholder_answers`, using exact "
            "calculations and valid source IDs (including vanity metrics, ineligible scopes, "
            "boundary operators, or confounded claims).\n"
            "5. Return ONLY a valid JSON object matching the exact schema requested. No markdown prose "
            "outside the JSON object."
        )

        sections: list[str] = []

        # Section 1: Permanent Goal & Policies
        sections.append("## Permanent Agent Goal & Policies\n" + goal_markdown.strip() + "\n\n" + policies_markdown.strip())

        # Section 2: Active Case Metadata & Stakeholder Question
        case_meta = {
            "case_id": case.case_id,
            "campaign_id": case.campaign_id,
            "campaign_title": case_evidence.campaign_title,
            "as_of": case.as_of,
            "decision_deadline": case.decision_deadline,
            "budget_usd": plan.budget_usd,
            "objective": case.objective,
            "success_event": case.success_event,
            "outcome_value_usd": case.outcome_value_usd,
            "incentive_cost_usd": case.incentive_cost_usd,
            "secondary_metric": case.secondary_metric,
            "secondary_operator": case.secondary_operator,
            "secondary_limit_pct": case.secondary_limit_pct,
            "question": case.question,
        }
        sections.append(
            "## Active Case Request\n```json\n"
            + json.dumps(case_meta, indent=2, ensure_ascii=False)
            + "\n```"
        )

        if brief_snippet and brief_snippet.strip():
            sections.append("## Campaign Brief Excerpt\n" + brief_snippet.strip()[:4000])

        # Section 3: Locked Deterministic Decision Plan
        locked_payload = {
            "allocations_json": [a.to_output_dict() for a in plan.allocations],
            "total_allocated_usd": plan.total_allocated_usd,
            "unallocated_budget_usd": plan.unallocated_budget_usd,
            "scope_caps_usd": plan.scope_caps_usd,
            "ad_caps_usd": {f"{k[0]}@{k[1]}": v for k, v in plan.ad_caps_usd.items()},
            "decision_metrics_json": [m.to_output_dict() for m in plan.decision_metrics],
        }
        sections.append(
            "## LOCKED Deterministic Allocations & Decision Metrics (DO NOT ALTER)\n```json\n"
            + json.dumps(locked_payload, indent=2, ensure_ascii=False)
            + "\n```"
        )

        # Section 4: Eligible & Ineligible Scopes + Active Ad Limits
        scope_rows = []
        for s in (
            *case_evidence.eligible_scopes,
            *case_evidence.ineligible_scopes,
            *case_evidence.unknown_eligibility_scopes,
        ):
            scope_rows.append(
                {
                    "scope_id": s.scope_id,
                    "scope_type": s.scope_type,
                    "eligible": s.eligible,
                    "country": s.country,
                    "region": s.region,
                    "audience": s.audience,
                    "platform": s.platform,
                    "channel": s.channel,
                    "device": s.device,
                    "max_spend_usd": s.max_spend_usd,
                }
            )
        limits_rows = [
            {
                "limit_id": lim.record.limit_id,
                "scope_id": lim.record.scope_id,
                "ad_id": lim.record.ad_id,
                "max_spend_usd": lim.record.max_spend_usd,
                "remaining_capacity": lim.record.remaining_capacity,
                "effective_on": lim.record.effective_on,
                "reported_on": lim.record.reported_on,
                "is_active_at_as_of": lim.is_active_at_as_of,
                "reason": lim.record.reason,
            }
            for lim in case_evidence.direct_ad_limits
        ]
        sections.append(
            "## Scopes & Ad Limits\n```json\n"
            + json.dumps({"scopes": scope_rows, "ad_limits": limits_rows}, indent=2, ensure_ascii=False)
            + "\n```"
        )

        # Section 5: Direct Deliveries (including Ineligible Scopes & Vanity Metrics)
        outcome_by_del: dict[str, list[dict[str, Any]]] = {}
        for o in case_evidence.direct_outcome_reports:
            outcome_by_del.setdefault(o.record.delivery_id, []).append(
                {
                    "report_id": o.record.report_id,
                    "event": o.record.event,
                    "stage": o.record.stage,
                    "count": o.record.count,
                    "status": o.status,
                    "reported_on": o.record.reported_on,
                    "settles_on": o.record.settles_on,
                    "matches_success_event": o.matches_success_event,
                    "measurement_definition": o.record.measurement_definition,
                }
            )
        sec_by_del: dict[str, list[dict[str, Any]]] = {}
        for sr in case_evidence.direct_secondary_reports:
            sec_by_del.setdefault(sr.record.delivery_id, []).append(
                {
                    "report_id": sr.record.report_id,
                    "metric": sr.record.metric,
                    "numerator": sr.record.numerator,
                    "denominator": sr.record.denominator,
                    "rate_pct": sr.rate_pct,
                    "meets_limit": sr.meets_limit,
                    "status": sr.status,
                    "window_days": sr.record.window_days,
                    "reported_on": sr.record.reported_on,
                    "settles_on": sr.record.settles_on,
                }
            )
        delivery_rows = [
            {
                "delivery_id": v.delivery.delivery_id,
                "ad_id": v.delivery.ad_id,
                "scope_id": v.delivery.scope_id,
                "scope_eligible": v.scope_eligible,
                "delivery_date": v.delivery.delivery_date,
                "spend_usd": v.delivery.spend_usd,
                "impressions": v.delivery.impressions,
                "clicks": v.delivery.clicks,
                "interactions": v.delivery.interactions,
                "video_starts": v.delivery.video_starts,
                "outcomes": outcome_by_del.get(v.delivery.delivery_id, []),
                "secondary_reports": sec_by_del.get(v.delivery.delivery_id, []),
            }
            for v in case_evidence.direct_deliveries
        ]
        sections.append(
            "## Visible Direct Deliveries (Eligible & Ineligible Scopes)\n```json\n"
            + json.dumps(delivery_rows, indent=2, ensure_ascii=False)
            + "\n```"
        )

        # Section 6: Pending Evidence Counterfactuals & Excluded Candidates
        pending_rows = [
            {
                "ad_variant_id": p.ad_variant_id,
                "scope_id": p.scope_id,
                "report_id": p.report_id,
                "delivery_id": p.delivery_id,
                "evidence_kind": p.evidence_kind,
                "metric_name": p.metric_name,
                "settles_on": p.settles_on,
                "settles_on_or_before_deadline": p.settles_on_or_before_deadline,
                "would_beat_current_scope_winner": p.would_beat_current_scope_winner,
                "candidate_primary_value": p.candidate_primary_value,
                "scope_winner_ad_id": p.scope_winner_ad_id,
                "scope_winner_primary_value": p.scope_winner_primary_value,
            }
            for p in plan.pending_evidence
        ]
        sections.append(
            "## Pending Evidence Counterfactuals\n```json\n"
            + json.dumps(pending_rows, indent=2, ensure_ascii=False)
            + "\n```"
        )

        # Section 7: Campaign & Peer Ad Copy / CTA / Media Metadata
        media_by_ad: dict[str, list[dict[str, Any]]] = {}
        for asset in case_evidence.ad_media_assets:
            media_by_ad.setdefault(asset.ad_id, []).append(
                {
                    "position": asset.position,
                    "media_type": asset.media_type,
                    "media_path": asset.media_path,
                }
            )
        ad_rows = [
            {
                "ad_id": a.ad_id,
                "ad_source": a.ad_source,
                "brand": a.brand,
                "ad_copy": a.ad_copy,
                "cta": a.cta,
                "media": media_by_ad.get(a.ad_id, []),
            }
            for a in (*case_evidence.campaign_ads, *case_evidence.peer_ads)
        ]
        sections.append(
            "## Campaign & Peer Ad Creatives\n```json\n"
            + json.dumps(ad_rows, indent=2, ensure_ascii=False)
            + "\n```"
        )

        # Section 8: Video Segment Metrics
        if plan.video_segment_summaries:
            seg_rows = [
                {
                    "segment_report_id": s.segment_report_id,
                    "delivery_id": s.delivery_id,
                    "ad_id": s.ad_id,
                    "scope_id": s.scope_id,
                    "is_peer": s.is_peer,
                    "timestamp": s.timestamp_label,
                    "playbacks_at_start": s.playbacks_at_start,
                    "playbacks_at_end": s.playbacks_at_end,
                    "cta_clicks": s.cta_clicks,
                    "retention_pct": s.retention_pct,
                    "cta_clicks_per_100_playbacks": s.cta_clicks_per_100_playbacks,
                }
                for s in plan.video_segment_summaries
            ]
            sections.append(
                "## Visible Video Segment Metrics\n```json\n"
                + json.dumps(seg_rows, indent=2, ensure_ascii=False)
                + "\n```"
            )

        # Section 9: Stage 3 A/B Test Comparisons Seed
        if plan.analyzed_comparisons_seed:
            comp_rows = [
                {
                    "comparison_id": c.comparison_id,
                    "arms": list(c.arms),
                    "varied": list(c.varied),
                    "held_fixed": list(c.held_fixed),
                    "is_valid_controlled": c.is_valid_controlled,
                    "experiment_status": c.experiment_status,
                    "arm_summaries": list(c.arm_summaries),
                }
                for c in plan.analyzed_comparisons_seed
            ]
            sections.append(
                "## Visible A/B Tests (Analyzed Comparison Seeds)\n```json\n"
                + json.dumps(comp_rows, indent=2, ensure_ascii=False)
                + "\n```"
            )

        # Section 10: Accumulated Stage 1+2+3 Context (Progressive Mode only)
        if accumulated_context_markdown and accumulated_context_markdown.strip():
            sections.append(
                "## Prior Analytical Context (Stages 1–3)\n"
                + accumulated_context_markdown.strip()[:12000]
            )

        # Section 11: Allowed Source IDs
        allowed_sorted = sorted(plan.allowed_source_ids, key=natural_sort_key)
        sections.append(
            "## Allowed Source IDs (Cite ONLY IDs from this list)\n"
            + ", ".join(allowed_sorted)
        )

        # Section 12: Repair Feedback (if retry)
        if repair_feedback:
            sections.append(
                "## VALIDATION ERRORS TO FIX IN THIS RETRY\n"
                + "\n".join(f"- {err}" for err in repair_feedback)
            )

        # Section 13: Required Output JSON Schema
        schema_guide = """## Required JSON Output Schema
Return ONLY a single JSON object with these exact top-level keys:
```json
{
  "creative_recommendations": [
    {
      "ad_variant_id": "ad_XX or null",
      "element": "short element name (e.g. video opening, headline, CTA)",
      "proposed_change": "concrete actionable edit grounded in evidence",
      "reference": "optional timestamp MM:SS–MM:SS, copy line, or image detail"
    }
  ],
  "comparisons": [
    {
      "status": "analyzed",
      "comparison_id": "ab-test_XX",
      "arms": ["arm_XX", "arm_YY"],
      "varied": ["what differed"],
      "held_fixed": ["what stayed the same"],
      "finding": "concise result with spend, outcomes, primary metric, secondary rate, limit pass/fail, and pending status"
    },
    {
      "status": "proposed",
      "comparison_id": null,
      "arms": ["current arm name", "variant arm name"],
      "varied": ["single changed element"],
      "held_fixed": ["audience", "offer", "placement", "etc."],
      "decision_rule": "exact condition to switch after both arms settle",
      "estimated_cost_usd": 0,
      "available_for_test_usd": 0,
      "fits_budget": true,
      "fits_deadline": true
    }
  ],
  "additional_evidence_refs": [
    {
      "source_id": "valid_id_from_allowed_list",
      "detail": "concise factual claim supported by this record"
    }
  ],
  "rationale": "Concise, high-signal executive rationale answering EVERY stakeholder question and sub-question in case.question with exact numbers, explaining the rollout allocation, exclusions/ineligible scopes, pending evidence timing, and any proposed test feasibility.",
  "stakeholder_answers": [
    {
      "question": "specific question or sub-question from case.question",
      "answer": "direct evidence-backed answer with exact numbers",
      "source_ids": ["valid_id_1"]
    }
  ],
  "decision_conclusion": "2–3 sentence final decision wrap-up confirming allocated total, unallocated balance, and next actions."
}
```
IMPORTANT NOTES ON OPTIONAL FIELDS:
- If no creative change is supported by the request or evidence, set `"creative_recommendations": []`.
- If no visible A/B test exists and no experiment is requested/justified, set `"comparisons": []`.
- For proposed comparisons: include `estimated_cost_usd`, `available_for_test_usd` (MUST equal `""" + str(plan.unallocated_budget_usd) + """`), and `fits_budget` ONLY when the request gives test prices/costs; include `fits_deadline` ONLY when the request gives a deadline for the test result.
- Omit `estimated_cost_usd`, `available_for_test_usd`, `fits_budget`, `fits_deadline` on `"analyzed"` comparisons.
"""
        sections.append(schema_guide)

        user_prompt = "\n\n".join(sections)

        return Stage4LLMRequest(
            system_instruction=system_instruction,
            user_prompt=user_prompt,
            temperature=0.0,
            max_output_tokens=max_output_tokens,
            timeout_seconds=timeout_seconds,
            response_mime_type="application/json",
        )


def render_stage4_markdown(
    plan: DeterministicDecisionPlan,
    llm_payload: dict[str, Any],
    record: Stage4DecisionRecord,
    *,
    generated_at: str,
    model_name: str | None = None,
    token_usage: dict[str, int | None] | None = None,
) -> str:
    """Deterministically render Stage 4 Markdown with the exact 9 required H3 subsections."""
    lines: list[str] = [
        f"## {STAGE4_HEADING}",
        "",
        f"- **Case ID:** `{plan.case_id}`",
        f"- **Campaign ID:** `{plan.campaign_id}`",
        f"- **As-Of Cutoff:** `{plan.as_of}`",
        f"- **Decision Deadline:** `{plan.decision_deadline}`",
        f"- **Decision Timestamp (UTC):** `{generated_at}`",
    ]
    if model_name:
        lines.append(f"- **Model:** `{model_name}`")
    if token_usage:
        parts = [f"{k}={v}" for k, v in token_usage.items() if v is not None]
        if parts:
            lines.append(f"- **Token Usage:** `{', '.join(parts)}`")
    lines.append("")

    # 1. Final Decision Summary
    lines.append(f"### {REQUIRED_STAGE4_SUBSECTIONS[0]}")
    lines.append("")
    lines.append(
        f"- **Primary Objective:** `{plan.objective}` (`{plan.success_event}`)"
    )
    lines.append(
        f"- **Secondary Guardrail:** `{plan.secondary_metric} {plan.secondary_operator} "
        f"{plan.secondary_limit_pct}%`"
    )
    lines.append(
        f"- **Budget Summary:** Available `${format_usd_number(plan.budget_usd)}` | "
        f"Allocated `${format_usd_number(plan.total_allocated_usd)}` | "
        f"Unallocated `${format_usd_number(plan.unallocated_budget_usd)}`"
    )
    lines.append("")
    lines.append(record.rationale.strip())
    lines.append("")

    # 2. Eligible Advertisements and Ranking
    lines.append(f"### {REQUIRED_STAGE4_SUBSECTIONS[1]}")
    lines.append("")
    if plan.decision_metrics:
        lines.append(
            "| Ad | Scope | Spend (USD) | Qualifying Outcomes | Primary Metric | "
            "Secondary Metric | Limit Check | Qualifies |"
        )
        lines.append("| --- | --- | ---: | ---: | --- | --- | --- | --- |")
        for m in plan.decision_metrics:
            prim_str = (
                f"{m.primary_value} {m.primary_unit} ({m.primary_status})"
                if m.primary_value is not None
                else m.primary_status
            )
            sec_str = (
                f"{m.secondary_value}% ({m.secondary_status})"
                if m.secondary_value is not None
                else m.secondary_status
            )
            meets_str = (
                "PASS"
                if m.secondary_meets_limit is True
                else ("FAIL" if m.secondary_meets_limit is False else "PENDING/N/A")
            )
            lines.append(
                f"| `{m.ad_variant_id}` | `{m.scope_id}` | "
                f"{m.spend_usd if m.spend_usd is not None else 'N/A'} | "
                f"{m.qualifying_outcomes if m.qualifying_outcomes is not None else 'N/A'} | "
                f"{prim_str} | {sec_str} | {meets_str} | "
                f"{'Yes' if m.qualifies_for_funding else 'No'} |"
            )
    else:
        lines.append("No eligible-scope historical deliveries were visible on or before `as_of`.")
    lines.append("")

    # 3. Final Budget Allocations
    lines.append(f"### {REQUIRED_STAGE4_SUBSECTIONS[2]}")
    lines.append("")
    if record.allocations:
        lines.append("| Rank | Ad Variant | Scope | Allocation (USD) | Binding Constraint |")
        lines.append("| ---: | --- | --- | ---: | --- |")
        for idx, alloc in enumerate(record.allocations, start=1):
            lines.append(
                f"| {alloc.rank or idx} | `{alloc.ad_variant_id}` | `{alloc.scope_id}` | "
                f"${format_usd_number(alloc.allocation_usd)} | "
                f"{alloc.binding_constraint or 'policy_rank'} |"
            )
    else:
        lines.append(
            "No advertisements qualified for rollout funding under Policies 1–3; "
            "total rollout allocation is `$0`."
        )
    lines.append("")

    # 4. Unallocated Budget
    lines.append(f"### {REQUIRED_STAGE4_SUBSECTIONS[3]}")
    lines.append("")
    lines.append(
        f"- **Unallocated Budget:** `${format_usd_number(plan.unallocated_budget_usd)}` "
        f"out of `${format_usd_number(plan.budget_usd)}` total budget "
        f"(`budget_usd - sum(allocation_usd) = {plan.budget_usd} - {plan.total_allocated_usd} = "
        f"{plan.unallocated_budget_usd}`)."
    )
    lines.append(
        "- Per Policy 3, proposed experiment spend is strictly separated from rollout "
        "allocations and is never deducted from `unallocated_budget_usd`."
    )
    lines.append("")

    # 5. Proposed Experiments and Future Actions
    lines.append(f"### {REQUIRED_STAGE4_SUBSECTIONS[4]}")
    lines.append("")
    if record.creative_recommendations:
        lines.append("**Creative Recommendations:**")
        for rec in record.creative_recommendations:
            ad_ref = f"`{rec.get('ad_variant_id')}`" if rec.get("ad_variant_id") else "New variant"
            elem = rec.get("element", "creative")
            change = rec.get("proposed_change", "")
            ref = f" (ref: {rec['reference']})" if rec.get("reference") else ""
            lines.append(f"- {ad_ref} — **{elem}**: {change}{ref}")
        lines.append("")
    else:
        lines.append("- No creative edits are recommended based on current evidence (`[]`).")
        lines.append("")

    if record.comparisons:
        lines.append("**Analyzed & Proposed Comparisons:**")
        for comp in record.comparisons:
            status = comp.get("status", "unknown")
            cid = comp.get("comparison_id") or "proposed"
            arms = ", ".join(str(a) for a in comp.get("arms", []))
            if status == "analyzed":
                lines.append(f"- **Analyzed (`{cid}`)** [{arms}]: {comp.get('finding', '')}")
            else:
                feas_bits = []
                if "estimated_cost_usd" in comp:
                    feas_bits.append(f"cost=${comp['estimated_cost_usd']}")
                if "available_for_test_usd" in comp:
                    feas_bits.append(f"available=${comp['available_for_test_usd']}")
                if "fits_budget" in comp:
                    feas_bits.append(f"fits_budget={comp['fits_budget']}")
                if "fits_deadline" in comp:
                    feas_bits.append(f"fits_deadline={comp['fits_deadline']}")
                feas_str = f" ({', '.join(feas_bits)})" if feas_bits else ""
                lines.append(
                    f"- **Proposed Test** [{arms}]{feas_str}: "
                    f"Decision rule: {comp.get('decision_rule', '')}"
                )
        lines.append("")
    else:
        lines.append("- No analyzed or proposed A/B comparisons apply (`[]`).")
        lines.append("")

    if plan.pending_evidence:
        lines.append("**Pending Evidence Reconsideration:**")
        for p in plan.pending_evidence:
            beat_txt = (
                "would beat current scope winner"
                if p.would_beat_current_scope_winner is True
                else (
                    "would NOT beat current scope winner"
                    if p.would_beat_current_scope_winner is False
                    else "counterfactual impact undetermined"
                )
            )
            lines.append(
                f"- `{p.ad_variant_id}` in `{p.scope_id}` (`{p.report_id}`): "
                f"`{p.metric_name}` pending, settles `{p.settles_on or 'unknown'}` "
                f"(on/before deadline: `{p.settles_on_or_before_deadline}`); {beat_txt}."
            )
        lines.append("")

    # 6. Excluded Advertisements and Constraints
    lines.append(f"### {REQUIRED_STAGE4_SUBSECTIONS[5]}")
    lines.append("")
    if plan.excluded_advertisements:
        for ex in plan.excluded_advertisements:
            lines.append(
                f"- `{ex.ad_variant_id}` in `{ex.scope_id}` (eligible=`{ex.scope_eligible}`): "
                f"{ex.reason}"
            )
    else:
        lines.append("- All eligible-scope candidates received funding under the active caps.")
    lines.append("")

    # 7. Stakeholder Questions and Answers
    lines.append(f"### {REQUIRED_STAGE4_SUBSECTIONS[6]}")
    lines.append("")
    if record.stakeholder_answers:
        for qa in record.stakeholder_answers:
            q_txt = str(qa.get("question", "")).strip()
            a_txt = str(qa.get("answer", "")).strip()
            sids = qa.get("source_ids", [])
            cite = (
                " (" + ", ".join(f"`{s}`" for s in sids if isinstance(s, str)) + ")"
                if isinstance(sids, list) and sids
                else ""
            )
            lines.append(f"- **Q:** {q_txt}\n  **A:** {a_txt}{cite}")
    else:
        lines.append(f"- **Stakeholder Request Addressed:** {record.rationale.strip()}")
    lines.append("")

    # 8. Evidence and Calculations
    lines.append(f"### {REQUIRED_STAGE4_SUBSECTIONS[7]}")
    lines.append("")
    for ref in record.evidence_refs:
        lines.append(f"- `{ref['source_id']}`: {ref['detail']}")
    lines.append("")

    # 9. Decision Conclusion
    lines.append(f"### {REQUIRED_STAGE4_SUBSECTIONS[8]}")
    lines.append("")
    conclusion = (
        record.decision_conclusion.strip()
        or str(llm_payload.get("decision_conclusion") or "").strip()
        or (
            f"Final decision for `{plan.case_id}`: allocate "
            f"`${format_usd_number(plan.total_allocated_usd)}` across "
            f"{len(record.allocations)} placement(s) and retain "
            f"`${format_usd_number(plan.unallocated_budget_usd)}` unallocated."
        )
    )
    lines.append(conclusion)
    lines.append("")

    return "\n".join(lines)


__all__ = [
    "Stage4PromptBuilder",
    "parse_llm_json_payload",
    "render_stage4_markdown",
]
