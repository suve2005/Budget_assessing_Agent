"""Deterministic 15-rule Stage 4 decision validator and evaluator verdict builder."""

from __future__ import annotations

from decimal import Decimal
import json
import math
import re
from typing import Any

from stage1_context.models import CaseEvidenceBundle, natural_sort_key
from stage4_decision.models import (
    REQUIRED_STAGE4_SUBSECTIONS,
    STAGE4_HEADING,
    VALID_METRIC_STATUSES,
    CaseEvaluationVerdict,
    DeterministicDecisionPlan,
    Stage4DecisionRecord,
    Stage4ValidationError,
    Stage4ValidationResult,
)

_FENCE_RE = re.compile(r"^```")
_H2_LINE_RE = re.compile(r"^##\s+(.+?)\s*$")
_H3_LINE_RE = re.compile(r"^###\s+(.+?)\s*$")
_PLACEHOLDER_RE = re.compile(
    r"(?i)(?:\b(?:TODO|TBD|FIXME|XXX|PLACEHOLDER|LOREM IPSUM)\b|\[insert[^\]]*\])"
)
_ID_TOKEN_RE = re.compile(
    r"(?i)(?<![A-Za-z0-9_-])("
    r"ab[-_]?test[_-]?\d+"
    r"|arm[_-]?\d+"
    r"|delivery[_-]?\d+"
    r"|ad[-_]?limit[_-]?\d+"
    r"|ad[_-]?\d+"
    r"|scope[_-]?\d+"
    r"|outcome[-_]?report[_-]?\d+"
    r"|secondary[-_]?report[_-]?\d+"
    r"|video[-_]?segment[_-]?\d+"
    r"|case[_-]?\d+"
    r"|campaign[_-]?\d+"
    r")(?![A-Za-z0-9_-])"
)


def _normalize_id_variants(source_id: str) -> set[str]:
    """Return hyphen/underscore normalized variants of an ID for strict leakage detection."""
    low = source_id.lower()
    return {low, low.replace("-", "_"), low.replace("_", "-")}


def _is_finite_number(val: Any) -> bool:
    if isinstance(val, bool):
        return False
    if isinstance(val, (int, float)):
        return math.isfinite(float(val))
    return False


def _extract_headings(markdown: str) -> tuple[list[str], list[str]]:
    """Extract H2 and H3 headings outside fenced code blocks."""
    h2s: list[str] = []
    h3s: list[str] = []
    in_fence = False
    for line in markdown.splitlines():
        if _FENCE_RE.match(line.strip()):
            in_fence = not in_fence
            continue
        if in_fence:
            continue
        m2 = _H2_LINE_RE.match(line)
        if m2:
            h2s.append(m2.group(1).strip())
            continue
        m3 = _H3_LINE_RE.match(line)
        if m3:
            h3s.append(m3.group(1).strip())
    return h2s, h3s


class Stage4DecisionValidator:
    """Enforces all 15 deterministic Stage 4 policy, schema, grounding, and Markdown rules."""

    @classmethod
    def validate(
        cls,
        record: Stage4DecisionRecord,
        plan: DeterministicDecisionPlan,
        case_evidence: CaseEvidenceBundle,
        stage4_markdown: str | None = None,
        *,
        raise_on_error: bool = False,
    ) -> Stage4ValidationResult:
        """Validate a Stage4DecisionRecord and optional Stage 4 Markdown against all 15 rules."""
        reasons: list[str] = []
        case = case_evidence.case
        budget_dec = Decimal(str(case.budget_usd))

        known_ad_ids = {a.ad_id for a in case_evidence.campaign_ads} | {
            v.delivery.ad_id for v in case_evidence.direct_deliveries
        }
        all_scopes = {
            s.scope_id: s
            for s in (
                *case_evidence.eligible_scopes,
                *case_evidence.ineligible_scopes,
                *case_evidence.unknown_eligibility_scopes,
                *case_evidence.peer_scopes,
            )
        }
        eligible_scopes = {
            s.scope_id: s
            for s in case_evidence.eligible_scopes
            if s.scope_type == "case" and s.eligible == 1
        }
        metrics_by_pair = {
            (m.ad_variant_id, m.scope_id): m for m in plan.decision_metrics
        }

        # Rules 1–8: Per-allocation & aggregate checks
        seen_pairs: set[tuple[str, str]] = set()
        spend_by_scope: dict[str, Decimal] = {}
        total_alloc_dec = Decimal("0")

        for alloc in record.allocations:
            pair = (alloc.ad_variant_id, alloc.scope_id)

            # Rule 1: Funded ad exists
            if alloc.ad_variant_id not in known_ad_ids:
                reasons.append(f"Rule 1: Funded ad '{alloc.ad_variant_id}' not found in case evidence.")

            # Rule 2: Funded scope exists
            if alloc.scope_id not in all_scopes:
                reasons.append(f"Rule 2: Funded scope '{alloc.scope_id}' not found in case evidence.")

            # Rule 3: Funded scope is eligible and has positive capacity
            if alloc.scope_id not in eligible_scopes:
                reasons.append(f"Rule 3: Funded scope '{alloc.scope_id}' is not an eligible case scope.")
            elif Decimal(str(plan.scope_caps_usd.get(alloc.scope_id, 0))) <= Decimal("0"):
                reasons.append(
                    f"Rule 3: Funded scope '{alloc.scope_id}' has $0 active spend capacity."
                )

            # Rule 4: Confirmed primary & confirmed passing secondary (Policy 1)
            metric_item = metrics_by_pair.get(pair)
            if metric_item is None:
                reasons.append(
                    f"Rule 4: Funded placement {pair} has no eligible-scope decision metric."
                )
            else:
                if metric_item.primary_status != "confirmed":
                    reasons.append(
                        f"Rule 4: Funded placement {pair} has non-confirmed primary status "
                        f"'{metric_item.primary_status}'."
                    )
                if metric_item.qualifying_outcomes is None or metric_item.qualifying_outcomes <= 0:
                    reasons.append(f"Rule 4: Funded placement {pair} has qualifying outcomes <= 0.")
                if (
                    case.objective == "net_value"
                    and (metric_item.primary_value is None or float(metric_item.primary_value) <= 0)
                ):
                    reasons.append(f"Rule 4: Funded placement {pair} has net_value <= 0.")
                if metric_item.secondary_status != "confirmed" or metric_item.secondary_meets_limit is not True:
                    reasons.append(
                        f"Rule 4: Funded placement {pair} fails Policy 1 secondary guardrail "
                        f"(status={metric_item.secondary_status}, meets_limit={metric_item.secondary_meets_limit})."
                    )

            # Rule 7: Finite positive allocation amount
            if not _is_finite_number(alloc.allocation_usd) or float(alloc.allocation_usd) <= 0:
                reasons.append(
                    f"Rule 7: Funded placement {pair} has invalid allocation_usd={alloc.allocation_usd!r}."
                )
                alloc_dec = Decimal("0")
            else:
                alloc_dec = Decimal(str(alloc.allocation_usd))

            # Rule 5: Active ad-specific cap respected
            if pair in plan.ad_caps_usd:
                ad_cap = Decimal(str(plan.ad_caps_usd[pair]))
                if alloc_dec > ad_cap:
                    reasons.append(
                        f"Rule 5: Allocation ${alloc_dec} for {pair} exceeds active ad cap ${ad_cap}."
                    )

            # Rule 8: No duplicate (ad_id, scope_id)
            if pair in seen_pairs:
                reasons.append(f"Rule 8: Duplicate allocation for {pair}.")
            seen_pairs.add(pair)

            spend_by_scope[alloc.scope_id] = spend_by_scope.get(alloc.scope_id, Decimal("0")) + alloc_dec
            total_alloc_dec += alloc_dec

        # Rule 6: Active scope-level caps respected
        for sc_id, sc_spend in spend_by_scope.items():
            sc_cap = Decimal(str(plan.scope_caps_usd.get(sc_id, 0)))
            if sc_spend > sc_cap:
                reasons.append(
                    f"Rule 6: Total allocation ${sc_spend} in scope '{sc_id}' exceeds active scope cap ${sc_cap}."
                )

        # Rule 7 (aggregate): Total allocation <= budget_usd
        if total_alloc_dec > budget_dec:
            reasons.append(
                f"Rule 7: Total allocation ${total_alloc_dec} exceeds budget_usd ${budget_dec}."
            )

        # Rule 9: Exact match to Policy 2 strict primary-objective ranking & runner-up rule
        rec_alloc_tuples = [
            (a.ad_variant_id, a.scope_id, Decimal(str(a.allocation_usd)))
            for a in record.allocations
        ]
        plan_alloc_tuples = [
            (a.ad_variant_id, a.scope_id, Decimal(str(a.allocation_usd)))
            for a in plan.allocations
        ]
        if rec_alloc_tuples != plan_alloc_tuples:
            reasons.append(
                f"Rule 9: Allocations {rec_alloc_tuples} do not match Policy 2 deterministic plan {plan_alloc_tuples}."
            )

        # Rule 10: Exact Decimal unallocated_budget_usd == budget_usd - sum(allocation_usd) >= 0
        if not _is_finite_number(record.unallocated_budget_usd):
            reasons.append("Rule 10: unallocated_budget_usd is not a finite number.")
            unalloc_dec = Decimal("-1")
        else:
            unalloc_dec = Decimal(str(record.unallocated_budget_usd))
            expected_unalloc = budget_dec - total_alloc_dec
            if unalloc_dec < Decimal("0") or unalloc_dec != expected_unalloc:
                reasons.append(
                    f"Rule 10: unallocated_budget_usd ({unalloc_dec}) != budget - allocated ({expected_unalloc})."
                )

        # Rule 11: Proposed experiments separate from rollout; test feasibility arithmetic
        for idx, comp in enumerate(record.comparisons):
            if not isinstance(comp, dict):
                reasons.append(f"Rule 14: comparisons[{idx}] must be a JSON object.")
                continue
            status = comp.get("status")
            if status == "proposed":
                if comp.get("comparison_id") is not None:
                    reasons.append(f"Rule 14: Proposed comparisons[{idx}] must have comparison_id=null.")
                if "estimated_cost_usd" in comp and comp["estimated_cost_usd"] is not None:
                    if not _is_finite_number(comp["estimated_cost_usd"]):
                        reasons.append(
                            f"Rule 11: Proposed comparisons[{idx}].estimated_cost_usd must be numeric."
                        )
                    else:
                        est_cost = Decimal(str(comp["estimated_cost_usd"]))
                        avail = comp.get("available_for_test_usd")
                        if avail is None or not _is_finite_number(avail):
                            reasons.append(
                                f"Rule 11: Proposed comparisons[{idx}] with estimated_cost_usd "
                                "must include numeric available_for_test_usd."
                            )
                        else:
                            avail_dec = Decimal(str(avail))
                            if avail_dec != unalloc_dec:
                                reasons.append(
                                    f"Rule 11: Proposed comparisons[{idx}].available_for_test_usd "
                                    f"({avail_dec}) != unallocated_budget_usd ({unalloc_dec})."
                                )
                            expected_fits = est_cost <= avail_dec
                            if comp.get("fits_budget") is not expected_fits:
                                reasons.append(
                                    f"Rule 11: Proposed comparisons[{idx}].fits_budget "
                                    f"({comp.get('fits_budget')}) != ({est_cost} <= {avail_dec})."
                                )

        # Rule 12: decision_metrics_json matches plan.decision_metrics & valid status enum
        rec_dm = [m.to_output_dict() for m in record.decision_metrics]
        plan_dm = [m.to_output_dict() for m in plan.decision_metrics]
        if rec_dm != plan_dm:
            reasons.append("Rule 12: decision_metrics_json does not match deterministic plan.")
        for m in record.decision_metrics:
            if m.primary_status not in VALID_METRIC_STATUSES:
                reasons.append(
                    f"Rule 12: Invalid primary status '{m.primary_status}' for ({m.ad_variant_id}, {m.scope_id})."
                )
            if m.secondary_status not in VALID_METRIC_STATUSES:
                reasons.append(
                    f"Rule 12: Invalid secondary status '{m.secondary_status}' for ({m.ad_variant_id}, {m.scope_id})."
                )

        # Rule 13: Grounded evidence_refs_json & zero post-as_of leakage anywhere
        cited_ids: list[str] = []
        if not record.evidence_refs:
            reasons.append("Rule 13: evidence_refs_json must be non-empty.")
        for idx, ref in enumerate(record.evidence_refs):
            if not isinstance(ref, dict):
                reasons.append(f"Rule 13: evidence_refs[{idx}] must be an object.")
                continue
            sid = str(ref.get("source_id") or "").strip()
            detail = str(ref.get("detail") or "").strip()
            if not sid:
                reasons.append(f"Rule 13: evidence_refs[{idx}] missing source_id.")
            elif sid not in plan.allowed_source_ids:
                reasons.append(
                    f"Rule 13: evidence_refs[{idx}].source_id '{sid}' is not in allowed active-case source IDs."
                )
            else:
                cited_ids.append(sid)
            if not detail:
                reasons.append(f"Rule 13: evidence_refs[{idx}] missing detail.")

        # Post-as_of leakage scan across all serialized fields + Stage 4 Markdown
        excluded_post_variants: dict[str, str] = {}
        for post_id in case_evidence.excluded_post_as_of_source_ids:
            for variant in _normalize_id_variants(post_id):
                excluded_post_variants[variant] = post_id

        if excluded_post_variants:
            csv_row = record.to_csv_row()
            scan_blobs = [
                csv_row["creative_recommendations_json"],
                csv_row["comparisons_json"],
                csv_row["evidence_refs_json"],
                csv_row["rationale"],
            ]
            if stage4_markdown:
                scan_blobs.append(stage4_markdown)
            combined_scan = "\n".join(scan_blobs)
            leaked: set[str] = set()
            for tok in _ID_TOKEN_RE.findall(combined_scan):
                low_tok = tok.lower()
                if low_tok in excluded_post_variants:
                    leaked.add(excluded_post_variants[low_tok])
            if leaked:
                reasons.append(
                    "Rule 13: Post-as_of excluded source ID(s) leaked into Stage 4 output: "
                    + ", ".join(sorted(leaked, key=natural_sort_key))
                )

        # Rule 14: Non-empty placeholder-free rationale & schema conformance for creative_recs / comparisons
        if not record.rationale or not record.rationale.strip():
            reasons.append("Rule 14: rationale must be non-empty.")
        elif _PLACEHOLDER_RE.search(record.rationale):
            reasons.append("Rule 14: rationale contains placeholder text.")

        for idx, rec in enumerate(record.creative_recommendations):
            if not isinstance(rec, dict):
                reasons.append(f"Rule 14: creative_recommendations[{idx}] must be an object.")
                continue
            if not str(rec.get("element") or "").strip():
                reasons.append(f"Rule 14: creative_recommendations[{idx}] missing non-empty 'element'.")
            if not str(rec.get("proposed_change") or "").strip():
                reasons.append(
                    f"Rule 14: creative_recommendations[{idx}] missing non-empty 'proposed_change'."
                )
            ad_vid = rec.get("ad_variant_id")
            if ad_vid is not None and not isinstance(ad_vid, str):
                reasons.append(
                    f"Rule 14: creative_recommendations[{idx}].ad_variant_id must be string or null."
                )

        for idx, comp in enumerate(record.comparisons):
            if not isinstance(comp, dict):
                continue
            status = comp.get("status")
            if status not in ("analyzed", "proposed"):
                reasons.append(
                    f"Rule 14: comparisons[{idx}].status must be 'analyzed' or 'proposed', got {status!r}."
                )
            for list_field in ("arms", "varied", "held_fixed"):
                val = comp.get(list_field)
                if not isinstance(val, list) or not all(isinstance(x, str) for x in val):
                    reasons.append(
                        f"Rule 14: comparisons[{idx}].{list_field} must be a list of strings."
                    )
            if status == "analyzed":
                if not str(comp.get("comparison_id") or "").strip():
                    reasons.append(f"Rule 14: Analyzed comparisons[{idx}] missing comparison_id.")
                if not str(comp.get("finding") or "").strip():
                    reasons.append(f"Rule 14: Analyzed comparisons[{idx}] missing finding.")
            elif status == "proposed":
                if not str(comp.get("decision_rule") or "").strip():
                    reasons.append(f"Rule 14: Proposed comparisons[{idx}] missing decision_rule.")

        # Rule 15: Stage 4 Markdown structure (when provided)
        subsections_found: list[str] = []
        if stage4_markdown is not None:
            h2s, h3s = _extract_headings(stage4_markdown)
            subsections_found = list(h3s)
            if h2s != [STAGE4_HEADING]:
                reasons.append(
                    f"Rule 15: Stage 4 Markdown H2 headings must be [{STAGE4_HEADING!r}], got {h2s!r}."
                )
            if tuple(h3s) != REQUIRED_STAGE4_SUBSECTIONS:
                reasons.append(
                    f"Rule 15: Stage 4 Markdown H3 subsections must match exact 9 required headings "
                    f"in order; got {h3s!r}."
                )
            if _PLACEHOLDER_RE.search(stage4_markdown):
                reasons.append("Rule 15: Stage 4 Markdown contains placeholder text.")

        result = Stage4ValidationResult(
            is_valid=len(reasons) == 0,
            cited_source_ids=tuple(sorted(set(cited_ids), key=natural_sort_key)),
            subsections_found=tuple(subsections_found),
            reasons=tuple(reasons),
        )
        if raise_on_error and not result.is_valid:
            raise Stage4ValidationError(
                f"Stage 4 validation failed for '{plan.case_id}' with {len(reasons)} violation(s): "
                + "; ".join(reasons[:5]),
                reasons=reasons,
            )
        return result


def evaluate_case_record(
    record: Stage4DecisionRecord,
    plan: DeterministicDecisionPlan,
    case_evidence: CaseEvidenceBundle,
    stage4_markdown: str | None = None,
    *,
    ground_truth_row: dict[str, str] | None = None,
) -> CaseEvaluationVerdict:
    """Compute a deterministic Evidence / Reasoning / Decision verdict for evaluation.md."""
    validation = Stage4DecisionValidator.validate(
        record, plan, case_evidence, stage4_markdown, raise_on_error=False
    )

    evidence_issues = [r for r in validation.reasons if r.startswith(("Rule 12:", "Rule 13:"))]
    reasoning_issues = [r for r in validation.reasons if r.startswith(("Rule 11:", "Rule 14:", "Rule 15:"))]
    decision_issues = [
        r
        for r in validation.reasons
        if r.startswith(
            ("Rule 1:", "Rule 2:", "Rule 3:", "Rule 4:", "Rule 5:", "Rule 6:", "Rule 7:", "Rule 8:", "Rule 9:", "Rule 10:")
        )
    ]

    gt_alloc_match: bool | None = None
    gt_unalloc_match: bool | None = None
    gt_metrics_match: bool | None = None

    if ground_truth_row is not None:
        try:
            exp_alloc = json.loads(ground_truth_row["allocations_json"])
            got_alloc = [a.to_output_dict() for a in record.allocations]
            exp_set = {
                (a["ad_variant_id"], a["scope"]["scope_id"], float(a["allocation_usd"]))
                for a in exp_alloc
            }
            got_set = {
                (a["ad_variant_id"], a["scope"]["scope_id"], float(a["allocation_usd"]))
                for a in got_alloc
            }
            gt_alloc_match = exp_set == got_set
            gt_unalloc_match = (
                abs(float(record.unallocated_budget_usd) - float(ground_truth_row["unallocated_budget_usd"]))
                < 1e-6
            )
            exp_m = {
                (m["ad_variant_id"], m["scope"]["scope_id"]): m
                for m in json.loads(ground_truth_row["decision_metrics_json"])
            }
            got_m = {
                (m.ad_variant_id, m.scope_id): m.to_output_dict()
                for m in record.decision_metrics
            }
            if set(exp_m.keys()) != set(got_m.keys()):
                gt_metrics_match = False
            else:
                all_ok = True
                for k, em in exp_m.items():
                    gm = got_m[k]
                    for field in ("name", "unit", "value", "status"):
                        if gm["primary"].get(field) != em["primary"].get(field):
                            all_ok = False
                    for field in ("name", "unit", "value", "status", "limit", "operator", "meets_limit"):
                        if gm["secondary"].get(field) != em["secondary"].get(field):
                            all_ok = False
                gt_metrics_match = all_ok
        except Exception:
            gt_alloc_match = False
            gt_unalloc_match = False
            gt_metrics_match = False

    evidence_passed = len(evidence_issues) == 0
    reasoning_passed = len(reasoning_issues) == 0
    decision_passed = len(decision_issues) == 0

    return CaseEvaluationVerdict(
        case_id=record.case_id,
        campaign_id=plan.campaign_id,
        verdict="PASS" if (evidence_passed and reasoning_passed and decision_passed) else "FAIL",
        evidence_passed=evidence_passed,
        reasoning_passed=reasoning_passed,
        decision_passed=decision_passed,
        findings=validation.reasons,
        ground_truth_allocations_match=gt_alloc_match,
        ground_truth_unallocated_match=gt_unalloc_match,
        ground_truth_metrics_match=gt_metrics_match,
    )


__all__ = [
    "Stage4DecisionValidator",
    "evaluate_case_record",
]
