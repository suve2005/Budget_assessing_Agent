"""Deterministic Stage 4 decision engine using exact Decimal arithmetic.

Computes primary and secondary decision metrics, enforces Policies 1–3
(confirmed secondary guardrail, strict primary-objective rank-order greedy
allocation with active scope/ad caps, and separate unallocated balance), and
extracts deterministic side outputs (excluded candidates, pending evidence
counterfactuals, video segment summaries, baseline evidence refs, and Stage 3
comparison seeds).
"""

from __future__ import annotations

from collections import defaultdict
from decimal import Decimal, ROUND_HALF_UP
from typing import Any

from campaign_prep.models import CaseScopeRecord, VideoSegmentMetricRecord
from stage1_context.models import (
    CaseEvidenceBundle,
    ClassifiedOutcomeReport,
    ClassifiedSecondaryReport,
    ScopedDeliveryView,
    natural_sort_key,
)
from stage3_experiments.models import Stage3EvidenceBundle
from stage4_decision.models import (
    AllocationItem,
    AnalyzedComparisonSeed,
    DecisionMetricItem,
    DeterministicDecisionPlan,
    ExcludedCandidateRecord,
    PendingEvidenceItem,
    VideoSegmentSummary,
    format_usd_number,
)


def _round2(value: Decimal) -> float:
    """Round a Decimal to 2 decimal places for JSON reporting."""
    return float(round(float(value), 2))


def _format_ms_timestamp(ms: int) -> str:
    """Format milliseconds as MM:SS."""
    total_seconds = max(0, int(round(ms / 1000.0)))
    minutes, seconds = divmod(total_seconds, 60)
    return f"{minutes:02d}:{seconds:02d}"


def _format_segment_range(start_ms: int, end_ms: int) -> str:
    """Format a video segment millisecond range as MM:SS–MM:SS."""
    return f"{_format_ms_timestamp(start_ms)}–{_format_ms_timestamp(end_ms)}"


def _check_operator(rate_pct: Decimal, operator: str, limit_pct: Decimal) -> bool:
    """Evaluate exact Decimal comparison against the secondary metric limit."""
    op = operator.strip()
    if op == "<=":
        return rate_pct <= limit_pct
    if op == "<":
        return rate_pct < limit_pct
    if op == ">=":
        return rate_pct >= limit_pct
    if op == ">":
        return rate_pct > limit_pct
    if op in ("=", "=="):
        return rate_pct == limit_pct
    raise ValueError(f"Unsupported secondary metric operator: {operator!r}")


def _select_canonical_outcome(
    reports: list[ClassifiedOutcomeReport],
) -> ClassifiedOutcomeReport | None:
    """Select the canonical latest primary outcome report matching success_event."""
    matching = [r for r in reports if r.matches_success_event]
    if not matching:
        return None
    latest = [r for r in matching if r.is_latest_snapshot]
    pool = latest if latest else matching
    pool.sort(
        key=lambda r: (r.record.reported_on, natural_sort_key(r.record.report_id)),
        reverse=True,
    )
    return pool[0]


def _select_canonical_secondary(
    reports: list[ClassifiedSecondaryReport],
) -> ClassifiedSecondaryReport | None:
    """Select the canonical latest secondary metric report for a delivery."""
    if not reports:
        return None
    matching = [r for r in reports if r.matches_case_metric]
    pool = matching if matching else list(reports)
    latest = [r for r in pool if r.is_latest_snapshot]
    candidates = latest if latest else pool
    candidates.sort(
        key=lambda r: (r.record.reported_on, natural_sort_key(r.record.report_id)),
        reverse=True,
    )
    return candidates[0]


def _effective_report_status(
    classified_status: str,
    settles_on: str | None,
    as_of: str,
) -> str:
    """Resolve effective settlement status at the case as_of cutoff."""
    if classified_status == "pending":
        return "pending"
    if settles_on is not None and settles_on > as_of:
        return "pending"
    if classified_status == "available":
        return "confirmed"
    return "unavailable"


def _split_csv_list(raw: str | None) -> tuple[str, ...]:
    if not raw:
        return ()
    parts = [part.strip() for part in raw.split(",") if part.strip()]
    return tuple(parts)


class Stage4DecisionEngine:
    """Pure deterministic engine computing policy-compliant allocations and metrics."""

    @classmethod
    def compute(
        cls,
        case_evidence: CaseEvidenceBundle,
        stage3_evidence: Stage3EvidenceBundle | None = None,
    ) -> DeterministicDecisionPlan:
        """Compute exact metrics, allocations, caps, and side outputs for one case."""
        case = case_evidence.case
        as_of = case.as_of
        deadline = case.decision_deadline
        budget_dec = Decimal(str(case.budget_usd))
        limit_dec = Decimal(str(case.secondary_limit_pct))

        eligible_scope_map: dict[str, CaseScopeRecord] = {
            s.scope_id: s
            for s in case_evidence.eligible_scopes
            if s.scope_type == "case" and s.eligible == 1
        }
        all_scope_map: dict[str, CaseScopeRecord] = {
            s.scope_id: s
            for s in (
                *case_evidence.eligible_scopes,
                *case_evidence.ineligible_scopes,
                *case_evidence.unknown_eligibility_scopes,
                *case_evidence.peer_scopes,
            )
        }

        # 1. Compute active scope caps and ad-specific caps
        scope_caps: dict[str, Decimal] = {}
        for scope_id, scope in eligible_scope_map.items():
            base_cap = (
                Decimal(str(scope.max_spend_usd))
                if scope.max_spend_usd is not None
                else budget_dec
            )
            scope_caps[scope_id] = max(Decimal("0"), base_cap)

        ad_caps: dict[tuple[str, str], Decimal] = {}
        active_limit_ids: list[str] = []
        active_limit_reasons: dict[tuple[str | None, str], list[str]] = defaultdict(list)

        for lim in case_evidence.direct_ad_limits:
            if not lim.is_active_at_as_of:
                continue
            rec = lim.record
            active_limit_ids.append(rec.limit_id)
            if rec.scope_id not in eligible_scope_map:
                continue
            if rec.ad_id is None:
                if rec.remaining_capacity == 0:
                    scope_caps[rec.scope_id] = Decimal("0")
                elif rec.max_spend_usd is not None:
                    scope_caps[rec.scope_id] = min(
                        scope_caps[rec.scope_id],
                        max(Decimal("0"), Decimal(str(rec.max_spend_usd))),
                    )
                if rec.reason:
                    active_limit_reasons[(None, rec.scope_id)].append(
                        f"{rec.limit_id}: {rec.reason}"
                    )
            else:
                key = (rec.ad_id, rec.scope_id)
                if rec.remaining_capacity == 0:
                    ad_caps[key] = Decimal("0")
                elif rec.max_spend_usd is not None:
                    cap_val = max(Decimal("0"), Decimal(str(rec.max_spend_usd)))
                    if key in ad_caps:
                        ad_caps[key] = min(ad_caps[key], cap_val)
                    else:
                        ad_caps[key] = cap_val
                if rec.reason:
                    active_limit_reasons[key].append(f"{rec.limit_id}: {rec.reason}")

        # 2. Index direct outcome and secondary reports by delivery_id
        outcomes_by_delivery: dict[str, list[ClassifiedOutcomeReport]] = defaultdict(list)
        for rep in case_evidence.direct_outcome_reports:
            outcomes_by_delivery[rep.record.delivery_id].append(rep)

        secondaries_by_delivery: dict[str, list[ClassifiedSecondaryReport]] = defaultdict(list)
        for rep in case_evidence.direct_secondary_reports:
            secondaries_by_delivery[rep.record.delivery_id].append(rep)

        # 3. Partition visible direct deliveries into eligible vs ineligible scopes
        eligible_deliveries_by_pair: dict[tuple[str, str], list[ScopedDeliveryView]] = defaultdict(list)
        ineligible_deliveries_by_pair: dict[tuple[str, str], list[ScopedDeliveryView]] = defaultdict(list)

        for view in case_evidence.direct_deliveries:
            d = view.delivery
            if d.scope_id in eligible_scope_map and view.scope_type == "case" and view.scope_eligible == 1:
                eligible_deliveries_by_pair[(d.ad_id, d.scope_id)].append(view)
            else:
                ineligible_deliveries_by_pair[(d.ad_id, d.scope_id)].append(view)

        # 4. Evaluate every eligible-scope (ad_id, scope_id) candidate
        decision_metrics: list[DecisionMetricItem] = []
        rank_decimal_by_pair: dict[tuple[str, str], tuple[Decimal, ...]] = {}
        pending_items_raw: list[tuple[str, str, str, str, str, str, str, str | None, bool | None, int | float | None]] = []

        sorted_pairs = sorted(
            eligible_deliveries_by_pair.keys(),
            key=lambda pair: (natural_sort_key(pair[1]), natural_sort_key(pair[0])),
        )

        for ad_id, scope_id in sorted_pairs:
            views = eligible_deliveries_by_pair[(ad_id, scope_id)]
            delivery_ids = tuple(
                sorted((v.delivery.delivery_id for v in views), key=natural_sort_key)
            )

            # Aggregate spend across deliveries sharing (ad_id, scope_id)
            spend_vals = [
                Decimal(str(v.delivery.spend_usd))
                for v in views
                if v.delivery.spend_usd is not None
            ]
            total_spend_dec: Decimal | None = (
                sum(spend_vals, Decimal("0")) if len(spend_vals) == len(views) else None
            )

            # Aggregate primary outcome reports
            outcome_report_ids: list[str] = []
            primary_statuses: list[str] = []
            outcome_counts: list[int] = []
            primary_settles_dates: list[str] = []

            for v in views:
                did = v.delivery.delivery_id
                canonical_out = _select_canonical_outcome(outcomes_by_delivery.get(did, []))
                if canonical_out is None:
                    primary_statuses.append("unavailable")
                else:
                    outcome_report_ids.append(canonical_out.record.report_id)
                    eff = _effective_report_status(
                        canonical_out.status, canonical_out.record.settles_on, as_of
                    )
                    if eff == "confirmed" and canonical_out.record.count is not None:
                        primary_statuses.append("confirmed")
                        outcome_counts.append(int(canonical_out.record.count))
                    elif eff == "pending":
                        primary_statuses.append("pending")
                        if canonical_out.record.settles_on:
                            primary_settles_dates.append(canonical_out.record.settles_on)
                        pending_items_raw.append(
                            (
                                ad_id,
                                scope_id,
                                canonical_out.record.report_id,
                                did,
                                "primary",
                                case.success_event,
                                canonical_out.record.reported_on,
                                canonical_out.record.settles_on,
                                canonical_out.settles_on_or_before_deadline,
                                None,
                            )
                        )
                    else:
                        primary_statuses.append("unavailable")

            if all(s == "confirmed" for s in primary_statuses) and primary_statuses:
                primary_status = "confirmed"
                total_outcomes: int | None = sum(outcome_counts)
            elif any(s == "pending" for s in primary_statuses):
                primary_status = "pending"
                total_outcomes = None
            else:
                primary_status = "unavailable"
                total_outcomes = None

            # Compute primary metric value & exact rank key
            primary_name = case.objective
            primary_value: int | float | None = None
            primary_unit = "USD"
            rank_key_dec: tuple[Decimal, ...] | None = None
            net_value_dec: Decimal | None = None

            if primary_name == "cost_per_outcome":
                primary_unit = "USD"
                if (
                    primary_status == "confirmed"
                    and total_outcomes is not None
                    and total_outcomes > 0
                    and total_spend_dec is not None
                ):
                    cpo_dec = total_spend_dec / Decimal(total_outcomes)
                    primary_value = _round2(cpo_dec)
                    # Lower CPO is better -> ascending rank key
                    rank_key_dec = (cpo_dec,)
                elif primary_status == "confirmed" and (total_outcomes == 0 or total_spend_dec is None):
                    primary_status = "unavailable"
                    primary_value = None

            elif primary_name == "max_confirmed_outcomes":
                primary_unit = "count"
                if primary_status == "confirmed" and total_outcomes is not None:
                    primary_value = int(total_outcomes)
                    if total_spend_dec is not None and total_spend_dec > Decimal("0"):
                        efficiency = Decimal(total_outcomes) / total_spend_dec
                    else:
                        efficiency = Decimal(total_outcomes)
                    # Higher efficiency is better -> negate for ASC sort; tie-break outcomes DESC
                    rank_key_dec = (-efficiency, -Decimal(total_outcomes))

            elif primary_name == "net_value":
                primary_unit = "USD"
                if (
                    primary_status == "confirmed"
                    and total_outcomes is not None
                    and total_spend_dec is not None
                ):
                    outcome_val_dec = Decimal(str(case.outcome_value_usd or 0))
                    incentive_dec = Decimal(str(case.incentive_cost_usd or 0))
                    unit_net = outcome_val_dec - incentive_dec
                    net_value_dec = Decimal(total_outcomes) * unit_net - total_spend_dec
                    primary_value = _round2(net_value_dec)
                    if total_spend_dec > Decimal("0"):
                        roi = net_value_dec / total_spend_dec
                    else:
                        roi = net_value_dec
                    # Higher ROI is better -> negate for ASC sort; tie-break net_value DESC
                    rank_key_dec = (-roi, -net_value_dec)
            else:
                # Generic fallback
                primary_unit = "USD"
                if primary_status == "confirmed" and total_outcomes is not None:
                    primary_value = int(total_outcomes)
                    rank_key_dec = (-Decimal(total_outcomes),)

            # Aggregate secondary reports
            secondary_report_ids: list[str] = []
            secondary_statuses: list[str] = []
            sec_numerators: list[int] = []
            sec_denominators: list[int] = []
            sec_windows: list[int] = []
            sec_settles_dates: list[str] = []

            for v in views:
                did = v.delivery.delivery_id
                canonical_sec = _select_canonical_secondary(
                    secondaries_by_delivery.get(did, [])
                )
                if canonical_sec is None:
                    secondary_statuses.append("unavailable")
                else:
                    secondary_report_ids.append(canonical_sec.record.report_id)
                    eff = _effective_report_status(
                        canonical_sec.status, canonical_sec.record.settles_on, as_of
                    )
                    if canonical_sec.record.window_days is not None:
                        sec_windows.append(int(canonical_sec.record.window_days))
                    if (
                        eff == "confirmed"
                        and canonical_sec.record.numerator is not None
                        and canonical_sec.record.denominator is not None
                        and canonical_sec.record.denominator > 0
                    ):
                        secondary_statuses.append("confirmed")
                        sec_numerators.append(int(canonical_sec.record.numerator))
                        sec_denominators.append(int(canonical_sec.record.denominator))
                    elif eff == "pending":
                        secondary_statuses.append("pending")
                        if canonical_sec.record.settles_on:
                            sec_settles_dates.append(canonical_sec.record.settles_on)
                        pending_items_raw.append(
                            (
                                ad_id,
                                scope_id,
                                canonical_sec.record.report_id,
                                did,
                                "secondary",
                                case.secondary_metric,
                                canonical_sec.record.reported_on,
                                canonical_sec.record.settles_on,
                                canonical_sec.settles_on_or_before_deadline,
                                primary_value,
                            )
                        )
                    else:
                        secondary_statuses.append("unavailable")

            secondary_value: float | None = None
            secondary_meets_limit: bool | None = None
            total_sec_num: int | None = None
            total_sec_den: int | None = None

            if all(s == "confirmed" for s in secondary_statuses) and secondary_statuses:
                secondary_status = "confirmed"
                total_sec_num = sum(sec_numerators)
                total_sec_den = sum(sec_denominators)
                if total_sec_den > 0:
                    rate_dec = (Decimal(total_sec_num) * Decimal("100")) / Decimal(total_sec_den)
                    secondary_value = _round2(rate_dec)
                    secondary_meets_limit = _check_operator(
                        rate_dec, case.secondary_operator, limit_dec
                    )
                else:
                    secondary_status = "unavailable"
            elif any(s == "pending" for s in secondary_statuses):
                secondary_status = "pending"
            else:
                secondary_status = "unavailable"

            # Policy 1 & Cap qualification check
            scope_cap_dec = scope_caps[scope_id]
            ad_cap_dec = ad_caps.get((ad_id, scope_id))
            disq_reasons: list[str] = []

            if primary_status != "confirmed":
                disq_reasons.append(f"primary metric is {primary_status} at as_of ({as_of})")
            elif total_outcomes is None or total_outcomes <= 0:
                disq_reasons.append("qualifying outcomes <= 0")
            elif primary_name == "net_value" and (net_value_dec is None or net_value_dec <= Decimal("0")):
                disq_reasons.append(f"net_value ({primary_value}) <= 0")

            if secondary_status != "confirmed":
                disq_reasons.append(
                    f"secondary metric {case.secondary_metric} is {secondary_status} at as_of ({as_of})"
                )
            elif secondary_meets_limit is not True:
                disq_reasons.append(
                    f"secondary metric {case.secondary_metric} ({secondary_value}%) "
                    f"violates {case.secondary_operator} {case.secondary_limit_pct}%"
                )

            if scope_cap_dec <= Decimal("0"):
                disq_reasons.append(f"eligible scope {scope_id} has $0 remaining spend capacity")
            if ad_cap_dec is not None and ad_cap_dec <= Decimal("0"):
                disq_reasons.append(f"ad-specific cap on ({ad_id}, {scope_id}) is $0")

            qualifies = len(disq_reasons) == 0 and rank_key_dec is not None
            if rank_key_dec is not None:
                rank_decimal_by_pair[(ad_id, scope_id)] = rank_key_dec

            item = DecisionMetricItem(
                ad_variant_id=ad_id,
                scope_id=scope_id,
                spend_usd=_round2(total_spend_dec) if total_spend_dec is not None else None,
                qualifying_outcomes=total_outcomes,
                primary_name=primary_name,
                primary_value=primary_value,
                primary_unit=primary_unit,
                primary_status=primary_status,
                secondary_name=case.secondary_metric,
                secondary_value=secondary_value,
                secondary_unit="percent",
                secondary_status=secondary_status,
                secondary_operator=case.secondary_operator,
                secondary_limit=float(case.secondary_limit_pct),
                secondary_meets_limit=secondary_meets_limit,
                secondary_numerator=total_sec_num,
                secondary_denominator=total_sec_den,
                secondary_window_days=max(sec_windows) if sec_windows else None,
                secondary_settles_on=max(sec_settles_dates) if sec_settles_dates else None,
                primary_settles_on=max(primary_settles_dates) if primary_settles_dates else None,
                delivery_ids=delivery_ids,
                outcome_report_ids=tuple(sorted(outcome_report_ids, key=natural_sort_key)),
                secondary_report_ids=tuple(sorted(secondary_report_ids, key=natural_sort_key)),
                qualifies_for_funding=qualifies,
                disqualification_reason="; ".join(disq_reasons) if disq_reasons else None,
                scope_cap_usd=float(scope_cap_dec),
                ad_cap_usd=float(ad_cap_dec) if ad_cap_dec is not None else None,
                rank_key=tuple(str(x) for x in rank_key_dec) if rank_key_dec is not None else (),
            )
            decision_metrics.append(item)

        # 5. Policy 2 strict rank-order greedy allocation
        qualified_items = [m for m in decision_metrics if m.qualifies_for_funding]
        qualified_items.sort(
            key=lambda m: (
                rank_decimal_by_pair[(m.ad_variant_id, m.scope_id)],
                natural_sort_key(m.ad_variant_id),
                natural_sort_key(m.scope_id),
            )
        )

        remaining_budget = budget_dec
        remaining_scope: dict[str, Decimal] = dict(scope_caps)
        allocations: list[AllocationItem] = []
        funded_pairs: set[tuple[str, str]] = set()
        scope_winner_by_scope: dict[str, DecisionMetricItem] = {}

        for rank_idx, cand in enumerate(qualified_items, start=1):
            if cand.scope_id not in scope_winner_by_scope:
                scope_winner_by_scope[cand.scope_id] = cand
            if remaining_budget <= Decimal("0"):
                continue
            rem_sc = remaining_scope.get(cand.scope_id, Decimal("0"))
            if rem_sc <= Decimal("0"):
                continue
            ad_cap_dec = ad_caps.get((cand.ad_variant_id, cand.scope_id))
            max_allowed = min(remaining_budget, rem_sc)
            binding = "budget" if remaining_budget <= rem_sc else "scope_cap"
            if ad_cap_dec is not None and ad_cap_dec < max_allowed:
                max_allowed = ad_cap_dec
                binding = "ad_cap"

            if max_allowed > Decimal("0"):
                allocations.append(
                    AllocationItem(
                        ad_variant_id=cand.ad_variant_id,
                        scope_id=cand.scope_id,
                        allocation_usd=format_usd_number(max_allowed),
                        rank=rank_idx,
                        binding_constraint=binding,
                    )
                )
                funded_pairs.add((cand.ad_variant_id, cand.scope_id))
                remaining_budget -= max_allowed
                remaining_scope[cand.scope_id] = rem_sc - max_allowed

        total_allocated_dec = budget_dec - remaining_budget
        unallocated_dec = remaining_budget

        # 6. Excluded advertisements (non-funded eligible + ineligible scopes)
        excluded_records: list[ExcludedCandidateRecord] = []
        for m in decision_metrics:
            if (m.ad_variant_id, m.scope_id) in funded_pairs:
                continue
            reason = m.disqualification_reason
            if not reason:
                if remaining_scope.get(m.scope_id, Decimal("0")) <= Decimal("0"):
                    winner = scope_winner_by_scope.get(m.scope_id)
                    if winner is not None:
                        reason = (
                            f"outranked in {m.scope_id} by {winner.ad_variant_id} "
                            f"(scope capacity exhausted)"
                        )
                    else:
                        reason = f"scope {m.scope_id} capacity exhausted"
                elif remaining_budget <= Decimal("0"):
                    reason = "outranked; remaining campaign budget exhausted"
                else:
                    reason = "not funded under strict rank-order policy"
            excluded_records.append(
                ExcludedCandidateRecord(
                    ad_variant_id=m.ad_variant_id,
                    scope_id=m.scope_id,
                    scope_eligible=1,
                    scope_type="case",
                    reason=reason,
                    delivery_ids=m.delivery_ids,
                    spend_usd=m.spend_usd,
                    qualifying_outcomes=m.qualifying_outcomes,
                    primary_value=m.primary_value,
                    secondary_value=m.secondary_value,
                    secondary_status=m.secondary_status,
                )
            )

        for (ad_id, scope_id), views in sorted(
            ineligible_deliveries_by_pair.items(),
            key=lambda kv: (natural_sort_key(kv[0][1]), natural_sort_key(kv[0][0])),
        ):
            scope_rec = all_scope_map.get(scope_id)
            scope_elig = scope_rec.eligible if scope_rec is not None else None
            scope_type = scope_rec.scope_type if scope_rec is not None else "case"
            delivery_ids = tuple(
                sorted((v.delivery.delivery_id for v in views), key=natural_sort_key)
            )
            spend_vals = [
                Decimal(str(v.delivery.spend_usd))
                for v in views
                if v.delivery.spend_usd is not None
            ]
            spend_sum = _round2(sum(spend_vals, Decimal("0"))) if spend_vals else None
            out_counts: list[int] = []
            for v in views:
                co = _select_canonical_outcome(outcomes_by_delivery.get(v.delivery.delivery_id, []))
                if co is not None and co.status == "available" and co.record.count is not None:
                    out_counts.append(int(co.record.count))
            excluded_records.append(
                ExcludedCandidateRecord(
                    ad_variant_id=ad_id,
                    scope_id=scope_id,
                    scope_eligible=scope_elig,
                    scope_type=scope_type,
                    reason=(
                        f"ineligible scope ({scope_id}, eligible={scope_elig}, "
                        f"audience={scope_rec.audience if scope_rec else 'unknown'}, "
                        f"region={scope_rec.region if scope_rec else 'unknown'})"
                    ),
                    delivery_ids=delivery_ids,
                    spend_usd=spend_sum,
                    qualifying_outcomes=sum(out_counts) if out_counts else None,
                )
            )

        # 7. Pending evidence counterfactuals
        pending_evidence: list[PendingEvidenceItem] = []
        for (
            p_ad,
            p_scope,
            p_rep_id,
            p_del_id,
            p_kind,
            p_metric,
            p_rep_on,
            p_settles,
            p_before_dl,
            p_prim_val,
        ) in pending_items_raw:
            winner = scope_winner_by_scope.get(p_scope)
            would_beat: bool | None = None
            cand_rank = rank_decimal_by_pair.get((p_ad, p_scope))
            if winner is None:
                # If no confirmed winner exists in this scope, clearing pending would win if scope cap > 0
                if cand_rank is not None and scope_caps.get(p_scope, Decimal("0")) > Decimal("0"):
                    would_beat = True
            else:
                winner_rank = rank_decimal_by_pair.get((winner.ad_variant_id, winner.scope_id))
                if cand_rank is not None and winner_rank is not None:
                    would_beat = cand_rank < winner_rank

            pending_evidence.append(
                PendingEvidenceItem(
                    ad_variant_id=p_ad,
                    scope_id=p_scope,
                    report_id=p_rep_id,
                    delivery_id=p_del_id,
                    evidence_kind=p_kind,  # type: ignore[arg-type]
                    metric_name=p_metric,
                    reported_on=p_rep_on,
                    settles_on=p_settles,
                    settles_on_or_before_deadline=p_before_dl,
                    would_beat_current_scope_winner=would_beat,
                    candidate_primary_value=p_prim_val,
                    scope_winner_ad_id=winner.ad_variant_id if winner else None,
                    scope_winner_primary_value=winner.primary_value if winner else None,
                )
            )

        # 8. Video segment summaries
        delivery_lookup: dict[str, tuple[str, str]] = {}
        for v in (*case_evidence.direct_deliveries, *case_evidence.peer_deliveries):
            delivery_lookup[v.delivery.delivery_id] = (v.delivery.ad_id, v.delivery.scope_id)

        def _build_seg_summary(
            seg: VideoSegmentMetricRecord, *, is_peer: bool
        ) -> VideoSegmentSummary:
            ad_id_s, scope_id_s = delivery_lookup.get(seg.delivery_id, (None, None))
            retention_pct: float | None = None
            cta_per_100: float | None = None
            if seg.playbacks_at_start and seg.playbacks_at_start > 0:
                if seg.playbacks_at_end is not None:
                    retention_pct = _round2(
                        (Decimal(seg.playbacks_at_end) * Decimal("100"))
                        / Decimal(seg.playbacks_at_start)
                    )
                if seg.cta_clicks is not None:
                    cta_per_100 = _round2(
                        (Decimal(seg.cta_clicks) * Decimal("100"))
                        / Decimal(seg.playbacks_at_start)
                    )
            return VideoSegmentSummary(
                segment_report_id=seg.segment_report_id,
                delivery_id=seg.delivery_id,
                ad_id=ad_id_s,
                scope_id=scope_id_s,
                is_peer=is_peer,
                segment_start_ms=seg.segment_start_ms,
                segment_end_ms=seg.segment_end_ms,
                timestamp_label=_format_segment_range(seg.segment_start_ms, seg.segment_end_ms),
                playbacks_at_start=seg.playbacks_at_start,
                playbacks_at_end=seg.playbacks_at_end,
                cta_clicks=seg.cta_clicks,
                retention_pct=retention_pct,
                cta_clicks_per_100_playbacks=cta_per_100,
                reported_on=seg.reported_on,
            )

        video_summaries = tuple(
            [
                _build_seg_summary(s, is_peer=False)
                for s in case_evidence.direct_video_segments
            ]
            + [
                _build_seg_summary(s, is_peer=True)
                for s in case_evidence.peer_video_segments
            ]
        )

        # 9. Analyzed comparisons seed from Stage 3 evidence (when available)
        comparison_seeds: list[AnalyzedComparisonSeed] = []
        if stage3_evidence is not None:
            for exp in stage3_evidence.direct_experiments:
                arm_summaries: list[dict[str, Any]] = []
                for arm in exp.arms:
                    arm_summaries.append(
                        {
                            "arm_id": arm.arm_id,
                            "delivery_id": arm.delivery_id,
                            "ad_id": arm.ad_id,
                            "scope_id": arm.scope_id,
                            "spend_usd": arm.spend_usd,
                            "primary_outcome_count": arm.primary_outcome_count,
                            "primary_outcome_status": arm.primary_outcome_status,
                            "cpo_usd": arm.cpo_usd,
                            "net_value_usd": arm.net_value_usd,
                            "secondary_numerator": arm.secondary_numerator,
                            "secondary_denominator": arm.secondary_denominator,
                            "secondary_rate_pct": arm.secondary_rate_pct,
                            "secondary_meets_limit": arm.secondary_meets_limit,
                            "secondary_status": arm.secondary_status,
                            "secondary_settles_on": arm.secondary_settles_on,
                        }
                    )
                comparison_seeds.append(
                    AnalyzedComparisonSeed(
                        comparison_id=exp.comparison_id,
                        arms=tuple(a.arm_id for a in exp.arms),
                        varied=_split_csv_list(exp.changed_element),
                        held_fixed=_split_csv_list(exp.held_fixed),
                        is_valid_controlled=exp.is_valid_controlled,
                        experiment_status=exp.experiment_status,
                        arm_summaries=tuple(arm_summaries),
                    )
                )
        else:
            # Fallback seed from CaseEvidenceBundle.direct_ab_tests when Stage 3 not passed
            for grp in case_evidence.direct_ab_tests:
                comparison_seeds.append(
                    AnalyzedComparisonSeed(
                        comparison_id=grp.comparison_id,
                        arms=tuple(a.arm_id for a in grp.arms),
                        varied=_split_csv_list(grp.changed_element),
                        held_fixed=_split_csv_list(grp.held_fixed),
                        is_valid_controlled=grp.is_multi_arm_complete,
                        experiment_status="visible",
                        arm_summaries=tuple(
                            {
                                "arm_id": a.arm_id,
                                "delivery_id": a.delivery_id,
                            }
                            for a in grp.arms
                        ),
                    )
                )

        # 10. Baseline evidence refs (deterministic, 100% grounded in valid_source_ids)
        baseline_refs: list[dict[str, str]] = []
        seen_ref_ids: set[str] = set()

        def _add_ref(source_id: str, detail: str) -> None:
            if source_id in seen_ref_ids:
                return
            if source_id not in case_evidence.valid_source_ids:
                return
            seen_ref_ids.add(source_id)
            baseline_refs.append({"source_id": source_id, "detail": detail})

        _add_ref(
            case.case_id,
            (
                f"Objective: {case.objective} ({case.success_event}); budget "
                f"${format_usd_number(budget_dec)}; secondary limit "
                f"{case.secondary_metric} {case.secondary_operator} "
                f"{case.secondary_limit_pct}%; as_of {as_of}."
            ),
        )

        for sc in case_evidence.eligible_scopes:
            cap_val = scope_caps.get(sc.scope_id, budget_dec)
            loc = sc.region or sc.country or sc.scope_id
            _add_ref(
                sc.scope_id,
                f"Eligible placement in {loc}. Spend cap ${format_usd_number(cap_val)}.",
            )

        for lim in case_evidence.direct_ad_limits:
            if not lim.is_active_at_as_of:
                continue
            r = lim.record
            cap_desc = (
                f"remaining_capacity={r.remaining_capacity}"
                if r.remaining_capacity == 0
                else (
                    f"max_spend_usd=${format_usd_number(r.max_spend_usd)}"
                    if r.max_spend_usd is not None
                    else "active constraint"
                )
            )
            target = f"{r.ad_id} in {r.scope_id}" if r.ad_id else f"scope {r.scope_id}"
            _add_ref(r.limit_id, f"Active limit for {target}: {cap_desc}.")

        for m in decision_metrics:
            for did in m.delivery_ids:
                _add_ref(
                    did,
                    f"{m.ad_variant_id} ran in {m.scope_id} with spend ${m.spend_usd}.",
                )
            for oid in m.outcome_report_ids:
                _add_ref(
                    oid,
                    f"Qualifying outcome report for {m.ad_variant_id} in {m.scope_id}: "
                    f"{m.qualifying_outcomes} ({m.primary_status}).",
                )
            for sid in m.secondary_report_ids:
                if m.secondary_status == "confirmed":
                    _add_ref(
                        sid,
                        f"{m.secondary_name} for {m.ad_variant_id} in {m.scope_id}: "
                        f"{m.secondary_numerator} of {m.secondary_denominator} "
                        f"({m.secondary_value}%).",
                    )
                else:
                    _add_ref(
                        sid,
                        f"{m.secondary_name} for {m.ad_variant_id} in {m.scope_id} is "
                        f"{m.secondary_status}"
                        + (
                            f" (settles {m.secondary_settles_on})."
                            if m.secondary_settles_on
                            else "."
                        ),
                    )

        for grp in case_evidence.direct_ab_tests:
            _add_ref(
                grp.comparison_id,
                f"Visible A/B comparison ({grp.distinct_arm_count} arms): "
                f"varied={grp.changed_element or 'unspecified'}.",
            )

        for seg in video_summaries:
            if not seg.is_peer:
                _add_ref(
                    seg.segment_report_id,
                    f"Video segment {seg.timestamp_label} for {seg.delivery_id}: "
                    f"CTA clicks={seg.cta_clicks}, playbacks_at_start={seg.playbacks_at_start}.",
                )

        allowed_source_ids = set(case_evidence.valid_source_ids)
        if stage3_evidence is not None:
            allowed_source_ids.update(stage3_evidence.allowed_source_ids)

        return DeterministicDecisionPlan(
            case_id=case.case_id,
            campaign_id=case.campaign_id,
            as_of=as_of,
            decision_deadline=deadline,
            budget_usd=format_usd_number(budget_dec),
            objective=case.objective,
            success_event=case.success_event,
            secondary_metric=case.secondary_metric,
            secondary_operator=case.secondary_operator,
            secondary_limit_pct=float(case.secondary_limit_pct),
            allocations=tuple(allocations),
            total_allocated_usd=format_usd_number(total_allocated_dec),
            unallocated_budget_usd=format_usd_number(unallocated_dec),
            decision_metrics=tuple(decision_metrics),
            excluded_advertisements=tuple(excluded_records),
            pending_evidence=tuple(pending_evidence),
            video_segment_summaries=video_summaries,
            baseline_evidence_refs=tuple(baseline_refs),
            analyzed_comparisons_seed=tuple(comparison_seeds),
            scope_caps_usd={k: format_usd_number(v) for k, v in scope_caps.items()},
            ad_caps_usd={k: format_usd_number(v) for k, v in ad_caps.items()},
            active_limit_ids=tuple(sorted(set(active_limit_ids), key=natural_sort_key)),
            allowed_source_ids=frozenset(allowed_source_ids),
        )


__all__ = [
    "Stage4DecisionEngine",
]
