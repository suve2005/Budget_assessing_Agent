"""Deterministic experiment evidence retrieval and metric synthesis for Stage 3.

Reuses Stage 1's EvidenceRetriever (enforcing active-case isolation and as_of filtering),
joins visible A/B test arms to deliveries, scopes, ads, primary outcome reports, and
secondary metric reports, classifies validity and settlement status, and computes
descriptive pairwise arm comparisons without any inferential statistics.
"""

from __future__ import annotations

from pathlib import Path

from campaign_prep.models import AdRecord, CaseScopeRecord
from stage1_context.evidence_retriever import EvidenceRetriever
from stage1_context.models import (
    AbTestGroup,
    CaseEvidenceBundle,
    ClassifiedOutcomeReport,
    ClassifiedSecondaryReport,
    ScopedDeliveryView,
    natural_sort_key,
)
from stage2_ads.context_writer import is_ab_test_group_valid_controlled
from stage3_experiments.models import (
    ComparisonStatus,
    ExperimentArmView,
    ExperimentGroupView,
    ExperimentMetricComparison,
    ExperimentStatus,
    OutcomeStatus,
    Stage3EvidenceBundle,
)

_SCOPE_COMPARE_FIELDS: tuple[str, ...] = (
    "scope_id",
    "country",
    "region",
    "audience",
    "platform",
    "channel",
    "device",
    "os",
    "language",
    "age_band",
)


def _select_primary_outcome(
    reports: list[ClassifiedOutcomeReport],
) -> ClassifiedOutcomeReport | None:
    """Select the canonical primary outcome report matching the case success_event."""
    matching = [r for r in reports if r.matches_success_event]
    if not matching:
        return None
    matching.sort(
        key=lambda r: (
            0 if r.is_latest_snapshot else 1,
            0 if r.status == "available" else 1,
            r.record.reported_on,
            natural_sort_key(r.record.report_id),
        )
    )
    # Prefer latest snapshot, then latest reported_on
    latest = [r for r in matching if r.is_latest_snapshot]
    candidates = latest if latest else matching
    candidates.sort(
        key=lambda r: (r.record.reported_on, natural_sort_key(r.record.report_id)),
        reverse=True,
    )
    return candidates[0]


def _select_secondary_report(
    reports: list[ClassifiedSecondaryReport],
) -> ClassifiedSecondaryReport | None:
    """Select the canonical secondary metric report for a delivery."""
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


def _effective_status(
    classified_status: str,
    settles_on: str | None,
    as_of: str,
) -> OutcomeStatus:
    """Determine effective settlement status as of the case cutoff."""
    if classified_status == "pending":
        return "pending"
    if settles_on is not None and settles_on > as_of:
        return "pending"
    if classified_status == "available":
        return "available"
    return "missing"


def _collect_distinct_non_empty(values: list[str | None]) -> list[str]:
    seen: list[str] = []
    for v in values:
        if isinstance(v, str):
            stripped = v.strip()
            if stripped and stripped not in seen:
                seen.append(stripped)
    return seen


class Stage3ExperimentRetriever:
    """Deterministic retrieval, joining, and validity classification for Stage 3 experiments."""

    def __init__(self, workspace_db_path: str | Path) -> None:
        self._db_path = Path(workspace_db_path)

    def retrieve_for_case(self, case_id: str) -> Stage3EvidenceBundle:
        """Retrieve CaseEvidenceBundle via Stage 1 EvidenceRetriever and build Stage3EvidenceBundle."""
        case_evidence = EvidenceRetriever(self._db_path).retrieve_case_evidence(case_id)
        return self.build_stage3_evidence(case_evidence)

    def build_stage3_evidence(
        self, case_evidence: CaseEvidenceBundle
    ) -> Stage3EvidenceBundle:
        """Build a deterministic Stage3EvidenceBundle from a Stage 1 CaseEvidenceBundle."""
        delivery_by_id: dict[str, ScopedDeliveryView] = {
            v.delivery.delivery_id: v
            for v in (*case_evidence.direct_deliveries, *case_evidence.peer_deliveries)
        }
        scope_by_id: dict[str, CaseScopeRecord] = {
            s.scope_id: s
            for s in (
                *case_evidence.eligible_scopes,
                *case_evidence.ineligible_scopes,
                *case_evidence.unknown_eligibility_scopes,
                *case_evidence.peer_scopes,
            )
        }
        ad_by_id: dict[str, AdRecord] = {
            a.ad_id: a for a in (*case_evidence.campaign_ads, *case_evidence.peer_ads)
        }

        outcomes_by_delivery: dict[str, list[ClassifiedOutcomeReport]] = {}
        for rep in (
            *case_evidence.direct_outcome_reports,
            *case_evidence.peer_outcome_reports,
        ):
            outcomes_by_delivery.setdefault(rep.record.delivery_id, []).append(rep)

        secondary_by_delivery: dict[str, list[ClassifiedSecondaryReport]] = {}
        for rep in (
            *case_evidence.direct_secondary_reports,
            *case_evidence.peer_secondary_reports,
        ):
            secondary_by_delivery.setdefault(rep.record.delivery_id, []).append(rep)

        direct_groups = tuple(
            sorted(
                (
                    self._build_group_view(
                        grp,
                        is_peer=False,
                        case_evidence=case_evidence,
                        delivery_by_id=delivery_by_id,
                        scope_by_id=scope_by_id,
                        ad_by_id=ad_by_id,
                        outcomes_by_delivery=outcomes_by_delivery,
                        secondary_by_delivery=secondary_by_delivery,
                    )
                    for grp in case_evidence.direct_ab_tests
                ),
                key=lambda g: (g.reported_on, natural_sort_key(g.comparison_id)),
            )
        )

        peer_groups = tuple(
            sorted(
                (
                    self._build_group_view(
                        grp,
                        is_peer=True,
                        case_evidence=case_evidence,
                        delivery_by_id=delivery_by_id,
                        scope_by_id=scope_by_id,
                        ad_by_id=ad_by_id,
                        outcomes_by_delivery=outcomes_by_delivery,
                        secondary_by_delivery=secondary_by_delivery,
                    )
                    for grp in case_evidence.peer_ab_tests
                ),
                key=lambda g: (g.reported_on, natural_sort_key(g.comparison_id)),
            )
        )

        has_valid_complete = any(
            g.is_valid_controlled
            and g.experiment_status == "completed_confirmed"
            and not g.is_peer
            for g in direct_groups
        )

        arm_ids = {
            arm.arm_id
            for grp in (*direct_groups, *peer_groups)
            for arm in grp.arms
            if arm.arm_id
        }
        asset_ids = {
            f"{m.ad_id}:asset_{m.position}" for m in case_evidence.ad_media_assets
        }
        allowed_source_ids = frozenset(
            set(case_evidence.valid_source_ids) | arm_ids | asset_ids
        )

        return Stage3EvidenceBundle(
            case_id=case_evidence.case.case_id,
            campaign_id=case_evidence.campaign_id,
            as_of=case_evidence.case.as_of,
            case_evidence=case_evidence,
            direct_experiments=direct_groups,
            peer_experiments=peer_groups,
            has_valid_complete_controlled_experiment=has_valid_complete,
            allowed_source_ids=allowed_source_ids,
        )

    def _build_group_view(
        self,
        grp: AbTestGroup,
        *,
        is_peer: bool,
        case_evidence: CaseEvidenceBundle,
        delivery_by_id: dict[str, ScopedDeliveryView],
        scope_by_id: dict[str, CaseScopeRecord],
        ad_by_id: dict[str, AdRecord],
        outcomes_by_delivery: dict[str, list[ClassifiedOutcomeReport]],
        secondary_by_delivery: dict[str, list[ClassifiedSecondaryReport]],
    ) -> ExperimentGroupView:
        case = case_evidence.case
        as_of = case.as_of

        sorted_records = sorted(
            grp.arms,
            key=lambda a: (natural_sort_key(a.arm_id), natural_sort_key(a.delivery_id)),
        )

        arm_views: list[ExperimentArmView] = []
        for rec in sorted_records:
            dview = delivery_by_id.get(rec.delivery_id)
            delivery = dview.delivery if dview is not None else None
            scope = scope_by_id.get(delivery.scope_id) if delivery is not None else None
            ad = ad_by_id.get(delivery.ad_id) if delivery is not None else None

            impressions = delivery.impressions if delivery is not None else None
            clicks = delivery.clicks if delivery is not None else None
            spend_usd = delivery.spend_usd if delivery is not None else None

            ctr_pct: float | None = None
            if impressions is not None and impressions > 0 and clicks is not None:
                ctr_pct = round((clicks / impressions) * 100.0, 4)

            primary_rep = _select_primary_outcome(
                outcomes_by_delivery.get(rec.delivery_id, [])
            )
            if primary_rep is not None:
                primary_status = _effective_status(
                    primary_rep.status, primary_rep.record.settles_on, as_of
                )
                primary_count = primary_rep.record.count
                primary_report_id = primary_rep.record.report_id
                primary_event = primary_rep.record.event
                primary_reported_on = primary_rep.record.reported_on
                primary_settles_on = primary_rep.record.settles_on
            else:
                primary_status = "missing"
                primary_count = None
                primary_report_id = None
                primary_event = None
                primary_reported_on = None
                primary_settles_on = None

            cpo_usd: float | None = None
            if (
                primary_status == "available"
                and primary_count is not None
                and primary_count > 0
                and spend_usd is not None
            ):
                cpo_usd = round(spend_usd / primary_count, 4)

            net_value_usd: float | None = None
            if (
                case.objective == "net_value"
                and primary_status == "available"
                and primary_count is not None
                and spend_usd is not None
                and case.outcome_value_usd is not None
            ):
                unit_val = case.outcome_value_usd - (case.incentive_cost_usd or 0.0)
                net_value_usd = round(primary_count * unit_val - spend_usd, 4)

            sec_rep = _select_secondary_report(
                secondary_by_delivery.get(rec.delivery_id, [])
            )
            if sec_rep is not None:
                sec_status = _effective_status(
                    sec_rep.status, sec_rep.record.settles_on, as_of
                )
                sec_report_id = sec_rep.record.report_id
                sec_metric = sec_rep.record.metric
                sec_num = sec_rep.record.numerator
                sec_den = sec_rep.record.denominator
                sec_rate = sec_rep.rate_pct
                sec_meets = sec_rep.meets_limit
                sec_reported_on = sec_rep.record.reported_on
                sec_settles_on = sec_rep.record.settles_on
                sec_window = sec_rep.record.window_days
            else:
                sec_status = "missing"
                sec_report_id = None
                sec_metric = None
                sec_num = None
                sec_den = None
                sec_rate = None
                sec_meets = None
                sec_reported_on = None
                sec_settles_on = None
                sec_window = None

            arm_views.append(
                ExperimentArmView(
                    comparison_id=rec.comparison_id,
                    arm_id=rec.arm_id,
                    delivery_id=rec.delivery_id,
                    ad_id=delivery.ad_id if delivery is not None else None,
                    brand=ad.brand if ad is not None else None,
                    ad_source=ad.ad_source if ad is not None else None,
                    scope_id=delivery.scope_id if delivery is not None else None,
                    scope_type=dview.scope_type if dview is not None else None,
                    eligible=(
                        dview.scope_eligible
                        if dview is not None and dview.scope_eligible is not None
                        else (scope.eligible if scope is not None else None)
                    ),
                    country=scope.country if scope is not None else None,
                    region=scope.region if scope is not None else None,
                    audience=scope.audience if scope is not None else None,
                    platform=scope.platform if scope is not None else None,
                    channel=scope.channel if scope is not None else None,
                    device=scope.device if scope is not None else None,
                    os=scope.os if scope is not None else None,
                    language=scope.language if scope is not None else None,
                    age_band=scope.age_band if scope is not None else None,
                    delivery_date=delivery.delivery_date if delivery is not None else None,
                    spend_usd=spend_usd,
                    impressions=impressions,
                    clicks=clicks,
                    ctr_pct=ctr_pct,
                    interactions=delivery.interactions if delivery is not None else None,
                    video_starts=delivery.video_starts if delivery is not None else None,
                    assignment_method=rec.assignment_method,
                    changed_element=rec.changed_element,
                    held_fixed=rec.held_fixed,
                    reported_on=rec.reported_on,
                    primary_outcome_report_id=primary_report_id,
                    primary_outcome_event=primary_event,
                    primary_outcome_count=primary_count,
                    primary_outcome_status=primary_status,
                    primary_outcome_reported_on=primary_reported_on,
                    primary_outcome_settles_on=primary_settles_on,
                    cpo_usd=cpo_usd,
                    net_value_usd=net_value_usd,
                    secondary_report_id=sec_report_id,
                    secondary_metric=sec_metric,
                    secondary_numerator=sec_num,
                    secondary_denominator=sec_den,
                    secondary_rate_pct=sec_rate,
                    secondary_meets_limit=sec_meets,
                    secondary_status=sec_status,
                    secondary_reported_on=sec_reported_on,
                    secondary_settles_on=sec_settles_on,
                    secondary_window_days=sec_window,
                )
            )

        distinct_arm_ids = {a.arm_id for a in arm_views}
        distinct_arm_count = len(distinct_arm_ids)
        is_multi_arm_complete = distinct_arm_count >= 2

        validity_reasons: list[str] = []
        confounders: list[str] = []
        applicability_notes: list[str] = []

        # Aggregate metadata across all arms and flag cross-arm mismatches
        distinct_methods = _collect_distinct_non_empty(
            [grp.assignment_method, *(a.assignment_method for a in arm_views)]
        )
        distinct_changed = _collect_distinct_non_empty(
            [grp.changed_element, *(a.changed_element for a in arm_views)]
        )
        distinct_held = _collect_distinct_non_empty(
            [grp.held_fixed, *(a.held_fixed for a in arm_views)]
        )

        effective_assignment = distinct_methods[0] if distinct_methods else None
        effective_changed = distinct_changed[0] if distinct_changed else None
        effective_held = distinct_held[0] if distinct_held else None

        if len(distinct_methods) > 1:
            msg = (
                f"Cross-arm assignment_method mismatch in '{grp.comparison_id}': "
                f"{distinct_methods}."
            )
            validity_reasons.append(msg)
            confounders.append(msg)
        if len(distinct_changed) > 1:
            msg = (
                f"Cross-arm changed_element mismatch in '{grp.comparison_id}': "
                f"{distinct_changed}."
            )
            validity_reasons.append(msg)
            confounders.append(msg)
        if len(distinct_held) > 1:
            msg = (
                f"Cross-arm held_fixed mismatch in '{grp.comparison_id}': "
                f"{distinct_held}."
            )
            validity_reasons.append(msg)
            confounders.append(msg)

        # Base controlled validity via Stage 2's canonical classifier
        base_valid = is_ab_test_group_valid_controlled(grp)
        if not is_multi_arm_complete:
            validity_reasons.append(
                f"Only {distinct_arm_count} distinct arm(s) visible on or before as_of='{as_of}' "
                "(requires >= 2 distinct arms for a valid comparison)."
            )
        if not base_valid and is_multi_arm_complete:
            validity_reasons.append(
                "Experiment design fails controlled validity checks "
                "(non-randomized/observational assignment, multi-variable/confounded "
                "changed_element, or empty/missing held_fixed)."
            )

        # Cross-arm scope & delivery_date comparability checks (structural confounders)
        structural_confounders: list[str] = []
        if distinct_arm_count >= 2:
            for field_name in _SCOPE_COMPARE_FIELDS:
                vals = {
                    getattr(a, field_name)
                    for a in arm_views
                    if getattr(a, field_name) is not None
                }
                if len(vals) > 1:
                    structural_confounders.append(
                        f"Arms differ on '{field_name}': {sorted(str(v) for v in vals)}."
                    )
            delivery_dates = {
                a.delivery_date for a in arm_views if a.delivery_date is not None
            }
            if len(delivery_dates) > 1:
                structural_confounders.append(
                    f"Arms ran on different delivery_date values: {sorted(delivery_dates)}."
                )

        has_structural_confounder = bool(structural_confounders)
        if has_structural_confounder:
            confounders.extend(structural_confounders)
            validity_reasons.append(
                "Experiment has structural cross-arm confounder(s) "
                f"(scope, targeting, or delivery_date mismatch): {' '.join(structural_confounders)}"
            )

        # Settlement checks
        has_any_pending_primary = any(
            a.primary_outcome_status == "pending"
            or (
                a.primary_outcome_settles_on is not None
                and a.primary_outcome_settles_on > as_of
            )
            for a in arm_views
        )
        has_all_primary_settled = bool(arm_views) and all(
            a.primary_outcome_status == "available"
            and a.primary_outcome_count is not None
            and (
                a.primary_outcome_settles_on is None
                or a.primary_outcome_settles_on <= as_of
            )
            for a in arm_views
        )
        has_any_secondary = any(a.secondary_report_id is not None for a in arm_views)
        has_any_pending_secondary = any(
            a.secondary_status == "pending"
            or (a.secondary_settles_on is not None and a.secondary_settles_on > as_of)
            for a in arm_views
        )
        has_all_secondary_settled = bool(arm_views) and all(
            a.secondary_status == "available"
            and (a.secondary_settles_on is None or a.secondary_settles_on <= as_of)
            for a in arm_views
        )

        if has_any_pending_primary:
            validity_reasons.append(
                f"One or more arms have pending primary outcome settlement after as_of='{as_of}'."
            )
        elif not has_all_primary_settled:
            validity_reasons.append(
                "One or more arms are missing settled primary outcome counts."
            )
        if has_any_pending_secondary:
            validity_reasons.append(
                f"One or more arms have pending secondary metric settlement after as_of='{as_of}'."
            )
        elif has_any_secondary and not has_all_secondary_settled:
            validity_reasons.append(
                "Secondary metric reports are missing for at least one arm."
            )

        # Applicability notes
        if is_peer:
            applicability_notes.append(
                "Peer-brand experiment (quarantined, non-bookable directional context only)."
            )
        for a in arm_views:
            if a.eligible == 0:
                applicability_notes.append(
                    f"Arm '{a.arm_id}' ({a.delivery_id}, scope '{a.scope_id}') ran in an "
                    "ineligible scope (eligible=0, non-bookable)."
                )
            elif a.eligible is None and not is_peer:
                applicability_notes.append(
                    f"Arm '{a.arm_id}' ({a.delivery_id}, scope '{a.scope_id}') has unknown "
                    "scope eligibility (eligible=unknown)."
                )
            if a.secondary_meets_limit is False:
                applicability_notes.append(
                    f"Arm '{a.arm_id}' ({a.delivery_id}) violates the secondary metric "
                    f"guardrail ({a.secondary_metric}={a.secondary_rate_pct}% vs limit "
                    f"{case.secondary_operator} {case.secondary_limit_pct}%)."
                )
            if (
                a.secondary_metric is not None
                and a.secondary_metric != case.secondary_metric
            ):
                applicability_notes.append(
                    f"Arm '{a.arm_id}' ({a.delivery_id}) secondary metric "
                    f"'{a.secondary_metric}' differs from case secondary metric "
                    f"'{case.secondary_metric}'."
                )

        is_valid_controlled = (
            base_valid and is_multi_arm_complete and not has_structural_confounder
        )

        experiment_status: ExperimentStatus
        if is_peer:
            experiment_status = "peer_quarantined"
        elif not is_multi_arm_complete:
            experiment_status = "incomplete_single_arm"
        elif not is_valid_controlled:
            experiment_status = "confounded_or_invalid"
        elif has_any_pending_primary or has_any_pending_secondary:
            experiment_status = "pending_settlement"
        elif not has_all_primary_settled:
            experiment_status = "incomplete_missing_outcomes"
        else:
            experiment_status = "completed_confirmed"

        comparisons = self._compute_pairwise_comparisons(grp.comparison_id, arm_views)

        return ExperimentGroupView(
            comparison_id=grp.comparison_id,
            is_peer=is_peer,
            reported_on=grp.reported_on,
            assignment_method=effective_assignment,
            changed_element=effective_changed,
            held_fixed=effective_held,
            arms=tuple(arm_views),
            distinct_arm_count=distinct_arm_count,
            is_multi_arm_complete=is_multi_arm_complete,
            has_all_primary_settled=has_all_primary_settled,
            has_all_secondary_settled=has_all_secondary_settled,
            is_valid_controlled=is_valid_controlled,
            experiment_status=experiment_status,
            validity_reasons=tuple(validity_reasons),
            confounders=tuple(confounders),
            applicability_notes=tuple(applicability_notes),
            comparisons=comparisons,
        )

    @staticmethod
    def _compute_pairwise_comparisons(
        comparison_id: str,
        arm_views: list[ExperimentArmView],
    ) -> tuple[ExperimentMetricComparison, ...]:
        """Compute descriptive pairwise arm comparisons (no inferential statistics)."""
        if len(arm_views) < 2:
            return ()

        # Take one representative per distinct arm_id in natural sort order
        ordered = sorted(
            arm_views,
            key=lambda a: (natural_sort_key(a.arm_id), natural_sort_key(a.delivery_id)),
        )
        comparisons: list[ExperimentMetricComparison] = []
        for i in range(len(ordered)):
            for j in range(i + 1, len(ordered)):
                base = ordered[i]
                treat = ordered[j]
                if base.arm_id == treat.arm_id:
                    continue

                notes: list[str] = []

                both_primary_settled = (
                    base.primary_outcome_status == "available"
                    and treat.primary_outcome_status == "available"
                )
                any_unsettled = (
                    base.primary_outcome_status == "pending"
                    or treat.primary_outcome_status == "pending"
                    or base.secondary_status == "pending"
                    or treat.secondary_status == "pending"
                )

                cpo_abs: float | None = None
                cpo_rel: float | None = None
                if (
                    both_primary_settled
                    and base.cpo_usd is not None
                    and treat.cpo_usd is not None
                ):
                    cpo_abs = round(treat.cpo_usd - base.cpo_usd, 4)
                    if base.cpo_usd > 0:
                        cpo_rel = round(
                            ((treat.cpo_usd - base.cpo_usd) / base.cpo_usd) * 100.0, 4
                        )
                    else:
                        notes.append("Baseline CPO is zero; relative CPO diff unavailable.")

                count_abs: int | None = None
                count_rel: float | None = None
                if (
                    both_primary_settled
                    and base.primary_outcome_count is not None
                    and treat.primary_outcome_count is not None
                ):
                    count_abs = treat.primary_outcome_count - base.primary_outcome_count
                    if base.primary_outcome_count > 0:
                        count_rel = round(
                            (count_abs / base.primary_outcome_count) * 100.0, 4
                        )
                    else:
                        notes.append(
                            "Baseline primary outcome count is zero; relative outcome diff unavailable."
                        )

                sec_diff_pp: float | None = None
                if (
                    base.secondary_status == "available"
                    and treat.secondary_status == "available"
                    and base.secondary_rate_pct is not None
                    and treat.secondary_rate_pct is not None
                ):
                    sec_diff_pp = round(
                        treat.secondary_rate_pct - base.secondary_rate_pct, 4
                    )

                ctr_diff_pp: float | None = None
                if base.ctr_pct is not None and treat.ctr_pct is not None:
                    ctr_diff_pp = round(treat.ctr_pct - base.ctr_pct, 4)

                spend_diff: float | None = None
                if base.spend_usd is not None and treat.spend_usd is not None:
                    spend_diff = round(treat.spend_usd - base.spend_usd, 4)

                comp_status: ComparisonStatus
                if any_unsettled:
                    comp_status = "unsettled"
                    notes.append("At least one arm has pending metric settlement.")
                elif (
                    not both_primary_settled
                    or base.primary_outcome_count is None
                    or treat.primary_outcome_count is None
                    or base.spend_usd is None
                    or treat.spend_usd is None
                ):
                    comp_status = "incomplete_metrics"
                    notes.append("Primary outcome or spend metrics incomplete for at least one arm.")
                elif base.primary_outcome_count == 0 or base.cpo_usd is None or base.cpo_usd <= 0:
                    comp_status = "zero_baseline"
                else:
                    comp_status = "comparable"

                comparisons.append(
                    ExperimentMetricComparison(
                        comparison_id=comparison_id,
                        baseline_arm_id=base.arm_id,
                        treatment_arm_id=treat.arm_id,
                        baseline_delivery_id=base.delivery_id,
                        treatment_delivery_id=treat.delivery_id,
                        cpo_abs_diff_usd=cpo_abs,
                        cpo_rel_diff_pct=cpo_rel,
                        outcome_count_abs_diff=count_abs,
                        outcome_count_rel_diff_pct=count_rel,
                        secondary_rate_diff_pp=sec_diff_pp,
                        ctr_diff_pp=ctr_diff_pp,
                        spend_abs_diff_usd=spend_diff,
                        comparison_status=comp_status,
                        notes=tuple(notes),
                    )
                )
        return tuple(comparisons)


def retrieve_experiment_evidence_for_case(
    workspace_db_path: str | Path, case_id: str
) -> Stage3EvidenceBundle:
    """Retrieve a complete deterministic Stage3EvidenceBundle for a case."""
    return Stage3ExperimentRetriever(workspace_db_path).retrieve_for_case(case_id)


__all__ = [
    "Stage3ExperimentRetriever",
    "retrieve_experiment_evidence_for_case",
]
