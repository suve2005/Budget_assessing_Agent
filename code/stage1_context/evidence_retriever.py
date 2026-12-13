"""As-of filtered, scope-isolated SQLite evidence retriever for Stage 1."""

from __future__ import annotations

from collections.abc import Sequence
from contextlib import closing
from decimal import Decimal
from pathlib import Path
import sqlite3

from campaign_prep import (
    DEFAULT_WORKSPACE_DB_PATH,
    AbTestRecord,
    AdLimitRecord,
    AdMediaAsset,
    AdRecord,
    CaseRequest,
    CaseScopeRecord,
    DeliveryRecord,
    OutcomeReportRecord,
    SecondaryReportRecord,
    VideoSegmentMetricRecord,
    connect_workspace,
)

from .models import (
    AbTestGroup,
    CaseEvidenceBundle,
    CaseNotFoundError,
    ClassifiedAdLimit,
    ClassifiedOutcomeReport,
    ClassifiedSecondaryReport,
    MissingEvidenceGap,
    ScopedDeliveryView,
    WorkspaceNotPopulatedError,
    natural_sort_key,
)

_SQL_IN_CHUNK_SIZE: int = 500
_DATED_TABLE_NAMES: tuple[str, ...] = (
    "ad_limits",
    "delivery_report",
    "outcome_reports",
    "secondary_reports",
    "ab_tests",
    "video_segment_metrics",
)


def _query_in_chunks(
    conn: sqlite3.Connection,
    select_prefix: str,
    column_name: str,
    values: Sequence[str],
) -> list[sqlite3.Row]:
    if not values:
        return []
    rows: list[sqlite3.Row] = []
    for start in range(0, len(values), _SQL_IN_CHUNK_SIZE):
        chunk = values[start : start + _SQL_IN_CHUNK_SIZE]
        placeholders = ", ".join("?" for _ in chunk)
        sql = f"{select_prefix} WHERE {column_name} IN ({placeholders})"
        rows.extend(conn.execute(sql, tuple(chunk)).fetchall())
    return rows


def _row_to_case(row: sqlite3.Row) -> CaseRequest:
    return CaseRequest(
        case_id=str(row["case_id"]),
        campaign_id=str(row["campaign_id"]),
        question=str(row["question"]),
        as_of=str(row["as_of"]),
        decision_deadline=str(row["decision_deadline"]),
        budget_usd=float(row["budget_usd"]),
        objective=str(row["objective"]),
        success_event=str(row["success_event"]),
        outcome_value_usd=(
            float(row["outcome_value_usd"])
            if row["outcome_value_usd"] is not None
            else None
        ),
        incentive_cost_usd=(
            float(row["incentive_cost_usd"])
            if row["incentive_cost_usd"] is not None
            else None
        ),
        secondary_metric=str(row["secondary_metric"]),
        secondary_operator=str(row["secondary_operator"]),
        secondary_limit_pct=float(row["secondary_limit_pct"]),
    )


def _row_to_scope(row: sqlite3.Row) -> CaseScopeRecord:
    return CaseScopeRecord(
        scope_id=str(row["scope_id"]),
        campaign_id=str(row["campaign_id"]),
        case_id=str(row["case_id"]) if row["case_id"] is not None else None,
        scope_type=str(row["scope_type"]),
        country=row["country"],
        region=row["region"],
        audience=row["audience"],
        platform=row["platform"],
        channel=row["channel"],
        device=row["device"],
        os=row["os"],
        language=row["language"],
        age_band=row["age_band"],
        eligible=int(row["eligible"]) if row["eligible"] is not None else None,
        max_spend_usd=(
            float(row["max_spend_usd"]) if row["max_spend_usd"] is not None else None
        ),
    )


def _row_to_ad_limit(row: sqlite3.Row) -> AdLimitRecord:
    return AdLimitRecord(
        limit_id=str(row["limit_id"]),
        scope_id=str(row["scope_id"]),
        ad_id=str(row["ad_id"]) if row["ad_id"] is not None else None,
        max_spend_usd=(
            float(row["max_spend_usd"]) if row["max_spend_usd"] is not None else None
        ),
        remaining_capacity=(
            int(row["remaining_capacity"])
            if row["remaining_capacity"] is not None
            else None
        ),
        effective_on=str(row["effective_on"]) if row["effective_on"] is not None else None,
        reported_on=str(row["reported_on"]) if row["reported_on"] is not None else None,
        reason=row["reason"],
    )


def _row_to_delivery(row: sqlite3.Row) -> DeliveryRecord:
    return DeliveryRecord(
        delivery_id=str(row["delivery_id"]),
        scope_id=str(row["scope_id"]),
        ad_id=str(row["ad_id"]),
        delivery_date=str(row["delivery_date"]),
        impressions=int(row["impressions"]) if row["impressions"] is not None else None,
        clicks=int(row["clicks"]) if row["clicks"] is not None else None,
        interactions=int(row["interactions"]) if row["interactions"] is not None else None,
        video_starts=int(row["video_starts"]) if row["video_starts"] is not None else None,
        spend_usd=float(row["spend_usd"]) if row["spend_usd"] is not None else None,
    )


def _row_to_outcome_report(row: sqlite3.Row) -> OutcomeReportRecord:
    return OutcomeReportRecord(
        report_id=str(row["report_id"]),
        delivery_id=str(row["delivery_id"]),
        event=str(row["event"]),
        stage=str(row["stage"]),
        count=int(row["count"]) if row["count"] is not None else None,
        reported_on=str(row["reported_on"]),
        settles_on=str(row["settles_on"]) if row["settles_on"] is not None else None,
        measurement_definition=row["measurement_definition"],
    )


def _row_to_secondary_report(row: sqlite3.Row) -> SecondaryReportRecord:
    return SecondaryReportRecord(
        report_id=str(row["report_id"]),
        delivery_id=str(row["delivery_id"]),
        metric=str(row["metric"]),
        numerator=int(row["numerator"]) if row["numerator"] is not None else None,
        denominator=int(row["denominator"]) if row["denominator"] is not None else None,
        window_days=int(row["window_days"]) if row["window_days"] is not None else None,
        reported_on=str(row["reported_on"]),
        settles_on=str(row["settles_on"]) if row["settles_on"] is not None else None,
    )


def _row_to_ab_test(row: sqlite3.Row) -> AbTestRecord:
    return AbTestRecord(
        comparison_id=str(row["comparison_id"]),
        arm_id=str(row["arm_id"]),
        delivery_id=str(row["delivery_id"]),
        assignment_method=row["assignment_method"],
        changed_element=row["changed_element"],
        held_fixed=row["held_fixed"],
        reported_on=str(row["reported_on"]),
    )


def _row_to_video_segment(row: sqlite3.Row) -> VideoSegmentMetricRecord:
    return VideoSegmentMetricRecord(
        segment_report_id=str(row["segment_report_id"]),
        delivery_id=str(row["delivery_id"]),
        segment_start_ms=int(row["segment_start_ms"]),
        segment_end_ms=int(row["segment_end_ms"]),
        playbacks_at_start=(
            int(row["playbacks_at_start"])
            if row["playbacks_at_start"] is not None
            else None
        ),
        playbacks_at_end=(
            int(row["playbacks_at_end"]) if row["playbacks_at_end"] is not None else None
        ),
        cta_clicks=int(row["cta_clicks"]) if row["cta_clicks"] is not None else None,
        reported_on=str(row["reported_on"]),
    )


def _row_to_ad(row: sqlite3.Row) -> AdRecord:
    return AdRecord(
        ad_id=str(row["ad_id"]),
        campaign_id=str(row["campaign_id"]),
        ad_copy=row["ad_copy"],
        cta=row["cta"],
        media_path=row["media_path"],
        ad_source=str(row["ad_source"]),
        brand=row["brand"],
    )


def _row_to_media_asset(row: sqlite3.Row) -> AdMediaAsset:
    return AdMediaAsset(
        ad_id=str(row["ad_id"]),
        position=int(row["position"]),
        media_path=str(row["media_path"]),
        media_type=str(row["media_type"]),
        file_ext=str(row["file_ext"]),
    )


def _evaluate_secondary_limit(
    numerator: int,
    denominator: int,
    operator: str,
    limit_pct: float,
) -> bool | None:
    """Evaluate numerator/denominator * 100 against limit_pct using exact Decimal arithmetic."""
    if denominator <= 0:
        return None
    lhs = Decimal(numerator) * Decimal(100)
    rhs = Decimal(str(limit_pct)) * Decimal(denominator)
    if operator == "<=":
        return lhs <= rhs
    if operator == ">=":
        return lhs >= rhs
    return None


def _is_ad_limit_visible(record: AdLimitRecord, as_of: str) -> bool:
    if record.reported_on is not None:
        return record.reported_on <= as_of
    if record.effective_on is not None:
        return record.effective_on <= as_of
    return True


def _classify_ad_limit(
    record: AdLimitRecord,
    *,
    as_of: str,
    decision_deadline: str,
) -> ClassifiedAdLimit:
    applies_to = "ad_specific" if record.ad_id is not None else "scope_wide"
    is_future = record.effective_on is not None and record.effective_on > as_of
    temporal_status = "future_effective" if is_future else "active"
    effective_on_or_before_deadline = (
        None if record.effective_on is None else (record.effective_on <= decision_deadline)
    )
    return ClassifiedAdLimit(
        record=record,
        applies_to=applies_to,
        temporal_status=temporal_status,
        is_active_at_as_of=not is_future,
        effective_on_or_before_deadline=effective_on_or_before_deadline,
    )


def _classify_outcome_reports(
    records: Sequence[OutcomeReportRecord],
    *,
    case: CaseRequest,
) -> tuple[ClassifiedOutcomeReport, ...]:
    latest_by_key: dict[tuple[str, str], str] = {}
    for rec in records:
        key = (rec.delivery_id, rec.event)
        prev = latest_by_key.get(key)
        if prev is None or rec.reported_on > prev:
            latest_by_key[key] = rec.reported_on

    classified: list[ClassifiedOutcomeReport] = []
    for rec in sorted(
        records,
        key=lambda r: (
            natural_sort_key(r.delivery_id),
            r.stage,
            r.event,
            r.reported_on,
            natural_sort_key(r.report_id),
        ),
    ):
        is_pending = rec.count is None or (
            rec.settles_on is not None and rec.settles_on > case.as_of
        )
        status = "pending" if is_pending else "available"
        settles_on_or_before_deadline = (
            None if rec.settles_on is None else (rec.settles_on <= case.decision_deadline)
        )
        classified.append(
            ClassifiedOutcomeReport(
                record=rec,
                status=status,
                matches_success_event=(
                    rec.stage == "outcome" and rec.event == case.success_event
                ),
                is_latest_snapshot=(
                    rec.reported_on == latest_by_key[(rec.delivery_id, rec.event)]
                ),
                settles_on_or_before_deadline=settles_on_or_before_deadline,
            )
        )
    return tuple(classified)


def _classify_secondary_reports(
    records: Sequence[SecondaryReportRecord],
    *,
    case: CaseRequest,
) -> tuple[ClassifiedSecondaryReport, ...]:
    latest_by_key: dict[tuple[str, str], str] = {}
    for rec in records:
        key = (rec.delivery_id, rec.metric)
        prev = latest_by_key.get(key)
        if prev is None or rec.reported_on > prev:
            latest_by_key[key] = rec.reported_on

    classified: list[ClassifiedSecondaryReport] = []
    for rec in sorted(
        records,
        key=lambda r: (
            natural_sort_key(r.delivery_id),
            r.metric,
            r.reported_on,
            natural_sort_key(r.report_id),
        ),
    ):
        is_pending = (
            rec.numerator is None
            or rec.denominator is None
            or (rec.settles_on is not None and rec.settles_on > case.as_of)
        )
        status = "pending" if is_pending else "available"
        matches_case_metric = rec.metric == case.secondary_metric

        rate_pct: float | None = None
        meets_limit: bool | None = None
        if (
            status == "available"
            and rec.numerator is not None
            and rec.denominator is not None
            and rec.denominator > 0
        ):
            rate_pct = (rec.numerator / rec.denominator) * 100.0
            if matches_case_metric:
                meets_limit = _evaluate_secondary_limit(
                    rec.numerator,
                    rec.denominator,
                    case.secondary_operator,
                    case.secondary_limit_pct,
                )

        settles_on_or_before_deadline = (
            None if rec.settles_on is None else (rec.settles_on <= case.decision_deadline)
        )
        classified.append(
            ClassifiedSecondaryReport(
                record=rec,
                status=status,
                matches_case_metric=matches_case_metric,
                is_latest_snapshot=(
                    rec.reported_on == latest_by_key[(rec.delivery_id, rec.metric)]
                ),
                rate_pct=rate_pct,
                meets_limit=meets_limit,
                settles_on_or_before_deadline=settles_on_or_before_deadline,
            )
        )
    return tuple(classified)


def _group_ab_tests(records: Sequence[AbTestRecord]) -> tuple[AbTestGroup, ...]:
    by_comparison: dict[str, list[AbTestRecord]] = {}
    for rec in records:
        by_comparison.setdefault(rec.comparison_id, []).append(rec)

    groups: list[AbTestGroup] = []
    for comparison_id in sorted(by_comparison.keys(), key=natural_sort_key):
        arms = tuple(
            sorted(
                by_comparison[comparison_id],
                key=lambda a: (natural_sort_key(a.arm_id), natural_sort_key(a.delivery_id)),
            )
        )
        reported_on = max(arm.reported_on for arm in arms)
        assignment_method = next(
            (arm.assignment_method for arm in arms if arm.assignment_method), None
        )
        changed_element = next(
            (arm.changed_element for arm in arms if arm.changed_element), None
        )
        held_fixed = next((arm.held_fixed for arm in arms if arm.held_fixed), None)
        distinct_arm_count = len({arm.arm_id for arm in arms})
        groups.append(
            AbTestGroup(
                comparison_id=comparison_id,
                reported_on=reported_on,
                assignment_method=assignment_method,
                changed_element=changed_element,
                held_fixed=held_fixed,
                arms=arms,
                distinct_arm_count=distinct_arm_count,
                is_multi_arm_complete=distinct_arm_count >= 2,
            )
        )
    return tuple(groups)


class EvidenceRetriever:
    """Retrieves strictly as-of filtered, scope-isolated case evidence from SQLite."""

    def __init__(self, db_path: Path | str = DEFAULT_WORKSPACE_DB_PATH) -> None:
        self.db_path: Path = Path(db_path)

    def retrieve_case_evidence(self, case_id: str) -> CaseEvidenceBundle:
        """Query the workspace SQLite DB and assemble a complete CaseEvidenceBundle."""
        with closing(connect_workspace(self.db_path, read_only=True)) as conn:
            case_row = conn.execute(
                """
                SELECT
                    case_id, campaign_id, question, as_of, decision_deadline,
                    budget_usd, objective, success_event, outcome_value_usd,
                    incentive_cost_usd, secondary_metric, secondary_operator,
                    secondary_limit_pct
                FROM cases
                WHERE case_id = ?
                """,
                (case_id,),
            ).fetchone()
            if case_row is None:
                raise CaseNotFoundError(
                    f"Case '{case_id}' was not found in workspace '{self.db_path}'."
                )
            case = _row_to_case(case_row)

            campaign_row = conn.execute(
                """
                SELECT campaign_id, brand_slug, title, brief_path
                FROM campaigns
                WHERE campaign_id = ?
                """,
                (case.campaign_id,),
            ).fetchone()
            if campaign_row is None:
                raise WorkspaceNotPopulatedError(
                    f"Campaign '{case.campaign_id}' referenced by case '{case_id}' "
                    f"is missing from workspace '{self.db_path}'."
                )

            brand_slug = str(campaign_row["brand_slug"])
            campaign_title = str(campaign_row["title"])
            brief_path = str(campaign_row["brief_path"])

            # 1. Scope isolation: direct scopes for THIS case_id ONLY + peer scopes
            direct_scope_rows = conn.execute(
                """
                SELECT
                    scope_id, campaign_id, case_id, scope_type, country, region,
                    audience, platform, channel, device, os, language, age_band,
                    eligible, max_spend_usd
                FROM case_scopes
                WHERE case_id = ? AND scope_type = 'case'
                """,
                (case.case_id,),
            ).fetchall()
            peer_scope_rows = conn.execute(
                """
                SELECT
                    scope_id, campaign_id, case_id, scope_type, country, region,
                    audience, platform, channel, device, os, language, age_band,
                    eligible, max_spend_usd
                FROM case_scopes
                WHERE campaign_id = ? AND scope_type = 'peer' AND case_id IS NULL
                """,
                (case.campaign_id,),
            ).fetchall()

            direct_scopes = sorted(
                (_row_to_scope(row) for row in direct_scope_rows),
                key=lambda s: natural_sort_key(s.scope_id),
            )
            peer_scopes = tuple(
                sorted(
                    (_row_to_scope(row) for row in peer_scope_rows),
                    key=lambda s: natural_sort_key(s.scope_id),
                )
            )

            eligible_scopes = tuple(s for s in direct_scopes if s.eligible == 1)
            ineligible_scopes = tuple(s for s in direct_scopes if s.eligible == 0)
            unknown_eligibility_scopes = tuple(s for s in direct_scopes if s.eligible is None)

            scope_by_id: dict[str, CaseScopeRecord] = {
                s.scope_id: s for s in (*direct_scopes, *peer_scopes)
            }
            direct_scope_ids = {s.scope_id for s in direct_scopes}
            all_scope_ids = sorted(scope_by_id.keys(), key=natural_sort_key)

            excluded_counts: dict[str, int] = {name: 0 for name in _DATED_TABLE_NAMES}
            excluded_ids: set[str] = set()

            # 2. Ad limits (strictly filtered by as_of)
            ad_limit_rows = _query_in_chunks(
                conn,
                (
                    "SELECT limit_id, scope_id, ad_id, max_spend_usd, remaining_capacity, "
                    "effective_on, reported_on, reason FROM ad_limits"
                ),
                "scope_id",
                all_scope_ids,
            )
            direct_ad_limits_list: list[ClassifiedAdLimit] = []
            peer_ad_limits_list: list[ClassifiedAdLimit] = []
            for row in ad_limit_rows:
                rec = _row_to_ad_limit(row)
                if not _is_ad_limit_visible(rec, case.as_of):
                    excluded_counts["ad_limits"] += 1
                    excluded_ids.add(rec.limit_id)
                    continue
                classified_limit = _classify_ad_limit(
                    rec,
                    as_of=case.as_of,
                    decision_deadline=case.decision_deadline,
                )
                if rec.scope_id in direct_scope_ids:
                    direct_ad_limits_list.append(classified_limit)
                else:
                    peer_ad_limits_list.append(classified_limit)

            direct_ad_limits = tuple(
                sorted(
                    direct_ad_limits_list,
                    key=lambda item: natural_sort_key(item.record.limit_id),
                )
            )
            peer_ad_limits = tuple(
                sorted(
                    peer_ad_limits_list,
                    key=lambda item: natural_sort_key(item.record.limit_id),
                )
            )

            # 3. Deliveries (strictly filtered by delivery_date <= as_of)
            delivery_rows = _query_in_chunks(
                conn,
                (
                    "SELECT delivery_id, scope_id, ad_id, delivery_date, impressions, "
                    "clicks, interactions, video_starts, spend_usd FROM delivery_report"
                ),
                "scope_id",
                all_scope_ids,
            )
            direct_deliveries_list: list[ScopedDeliveryView] = []
            peer_deliveries_list: list[ScopedDeliveryView] = []
            visible_direct_delivery_ids: set[str] = set()
            visible_peer_delivery_ids: set[str] = set()
            all_scope_delivery_ids: list[str] = []

            for row in delivery_rows:
                rec = _row_to_delivery(row)
                all_scope_delivery_ids.append(rec.delivery_id)
                if rec.delivery_date > case.as_of:
                    excluded_counts["delivery_report"] += 1
                    excluded_ids.add(rec.delivery_id)
                    continue
                scope = scope_by_id[rec.scope_id]
                scope_type = "case" if scope.scope_type == "case" else "peer"
                view = ScopedDeliveryView(
                    delivery=rec,
                    scope_type=scope_type,
                    scope_eligible=scope.eligible,
                )
                if rec.scope_id in direct_scope_ids:
                    direct_deliveries_list.append(view)
                    visible_direct_delivery_ids.add(rec.delivery_id)
                else:
                    peer_deliveries_list.append(view)
                    visible_peer_delivery_ids.add(rec.delivery_id)

            direct_deliveries = tuple(
                sorted(
                    direct_deliveries_list,
                    key=lambda v: natural_sort_key(v.delivery.delivery_id),
                )
            )
            peer_deliveries = tuple(
                sorted(
                    peer_deliveries_list,
                    key=lambda v: natural_sort_key(v.delivery.delivery_id),
                )
            )
            visible_all_delivery_ids = visible_direct_delivery_ids | visible_peer_delivery_ids
            sorted_all_scope_delivery_ids = sorted(all_scope_delivery_ids, key=natural_sort_key)

            # 4. Outcome reports (strictly filtered by reported_on <= as_of & visible delivery)
            outcome_rows = _query_in_chunks(
                conn,
                (
                    "SELECT report_id, delivery_id, event, stage, count, reported_on, "
                    "settles_on, measurement_definition FROM outcome_reports"
                ),
                "delivery_id",
                sorted_all_scope_delivery_ids,
            )
            visible_direct_outcomes: list[OutcomeReportRecord] = []
            visible_peer_outcomes: list[OutcomeReportRecord] = []
            for row in outcome_rows:
                rec = _row_to_outcome_report(row)
                if rec.delivery_id not in visible_all_delivery_ids or rec.reported_on > case.as_of:
                    excluded_counts["outcome_reports"] += 1
                    excluded_ids.add(rec.report_id)
                    continue
                if rec.delivery_id in visible_direct_delivery_ids:
                    visible_direct_outcomes.append(rec)
                else:
                    visible_peer_outcomes.append(rec)

            direct_outcome_reports = _classify_outcome_reports(
                visible_direct_outcomes, case=case
            )
            peer_outcome_reports = _classify_outcome_reports(
                visible_peer_outcomes, case=case
            )

            # 5. Secondary reports (strictly filtered by reported_on <= as_of & visible delivery)
            secondary_rows = _query_in_chunks(
                conn,
                (
                    "SELECT report_id, delivery_id, metric, numerator, denominator, "
                    "window_days, reported_on, settles_on FROM secondary_reports"
                ),
                "delivery_id",
                sorted_all_scope_delivery_ids,
            )
            visible_direct_secondary: list[SecondaryReportRecord] = []
            visible_peer_secondary: list[SecondaryReportRecord] = []
            for row in secondary_rows:
                rec = _row_to_secondary_report(row)
                if rec.delivery_id not in visible_all_delivery_ids or rec.reported_on > case.as_of:
                    excluded_counts["secondary_reports"] += 1
                    excluded_ids.add(rec.report_id)
                    continue
                if rec.delivery_id in visible_direct_delivery_ids:
                    visible_direct_secondary.append(rec)
                else:
                    visible_peer_secondary.append(rec)

            direct_secondary_reports = _classify_secondary_reports(
                visible_direct_secondary, case=case
            )
            peer_secondary_reports = _classify_secondary_reports(
                visible_peer_secondary, case=case
            )

            # 6. Missing evidence gaps for visible direct deliveries
            deliveries_with_outcome = {
                rep.record.delivery_id
                for rep in direct_outcome_reports
                if rep.record.stage == "outcome"
            }
            deliveries_with_secondary = {
                rep.record.delivery_id
                for rep in direct_secondary_reports
                if rep.matches_case_metric
            }
            gaps: list[MissingEvidenceGap] = []
            for view in direct_deliveries:
                d = view.delivery
                if d.delivery_id not in deliveries_with_outcome:
                    gaps.append(
                        MissingEvidenceGap(
                            delivery_id=d.delivery_id,
                            ad_id=d.ad_id,
                            scope_id=d.scope_id,
                            evidence_kind="outcome",
                            expected_metric=case.success_event,
                            status="unavailable",
                            reason=(
                                f"No outcome report (stage='outcome') visible for delivery "
                                f"'{d.delivery_id}' on or before as_of '{case.as_of}'."
                            ),
                        )
                    )
                if d.delivery_id not in deliveries_with_secondary:
                    gaps.append(
                        MissingEvidenceGap(
                            delivery_id=d.delivery_id,
                            ad_id=d.ad_id,
                            scope_id=d.scope_id,
                            evidence_kind="secondary",
                            expected_metric=case.secondary_metric,
                            status="unavailable",
                            reason=(
                                f"No secondary report for metric '{case.secondary_metric}' "
                                f"visible for delivery '{d.delivery_id}' on or before "
                                f"as_of '{case.as_of}'."
                            ),
                        )
                    )
            missing_evidence_gaps = tuple(gaps)

            # 7. A/B tests (strictly filtered by reported_on <= as_of & visible delivery)
            ab_rows = _query_in_chunks(
                conn,
                (
                    "SELECT comparison_id, arm_id, delivery_id, assignment_method, "
                    "changed_element, held_fixed, reported_on FROM ab_tests"
                ),
                "delivery_id",
                sorted_all_scope_delivery_ids,
            )
            visible_ab_records: list[AbTestRecord] = []
            for row in ab_rows:
                rec = _row_to_ab_test(row)
                if rec.delivery_id not in visible_all_delivery_ids or rec.reported_on > case.as_of:
                    excluded_counts["ab_tests"] += 1
                    excluded_ids.add(rec.comparison_id)
                    continue
                visible_ab_records.append(rec)

            all_ab_groups = _group_ab_tests(visible_ab_records)
            direct_ab_tests = tuple(
                grp
                for grp in all_ab_groups
                if any(arm.delivery_id in visible_direct_delivery_ids for arm in grp.arms)
            )
            peer_ab_tests = tuple(
                grp
                for grp in all_ab_groups
                if all(arm.delivery_id not in visible_direct_delivery_ids for arm in grp.arms)
            )

            # 8. Video segment metrics (strictly filtered by reported_on <= as_of & visible delivery)
            video_rows = _query_in_chunks(
                conn,
                (
                    "SELECT segment_report_id, delivery_id, segment_start_ms, segment_end_ms, "
                    "playbacks_at_start, playbacks_at_end, cta_clicks, reported_on "
                    "FROM video_segment_metrics"
                ),
                "delivery_id",
                sorted_all_scope_delivery_ids,
            )
            direct_video_list: list[VideoSegmentMetricRecord] = []
            peer_video_list: list[VideoSegmentMetricRecord] = []
            for row in video_rows:
                rec = _row_to_video_segment(row)
                if rec.delivery_id not in visible_all_delivery_ids or rec.reported_on > case.as_of:
                    excluded_counts["video_segment_metrics"] += 1
                    excluded_ids.add(rec.segment_report_id)
                    continue
                if rec.delivery_id in visible_direct_delivery_ids:
                    direct_video_list.append(rec)
                else:
                    peer_video_list.append(rec)

            video_sort_key = lambda s: (
                natural_sort_key(s.delivery_id),
                s.segment_start_ms,
                natural_sort_key(s.segment_report_id),
            )
            direct_video_segments = tuple(sorted(direct_video_list, key=video_sort_key))
            peer_video_segments = tuple(sorted(peer_video_list, key=video_sort_key))

            # 9. Referenced ads and media assets ONLY
            referenced_ad_ids = sorted(
                {
                    *(v.delivery.ad_id for v in direct_deliveries),
                    *(v.delivery.ad_id for v in peer_deliveries),
                    *(
                        lim.record.ad_id
                        for lim in direct_ad_limits
                        if lim.record.ad_id is not None
                    ),
                    *(
                        lim.record.ad_id
                        for lim in peer_ad_limits
                        if lim.record.ad_id is not None
                    ),
                },
                key=natural_sort_key,
            )

            ad_rows = _query_in_chunks(
                conn,
                "SELECT ad_id, campaign_id, ad_copy, cta, media_path, ad_source, brand FROM ads",
                "ad_id",
                referenced_ad_ids,
            )
            all_ads = sorted(
                (_row_to_ad(row) for row in ad_rows),
                key=lambda a: natural_sort_key(a.ad_id),
            )
            campaign_ads = tuple(a for a in all_ads if a.ad_source == "campaign")
            peer_ads = tuple(a for a in all_ads if a.ad_source == "peer")

            media_rows = _query_in_chunks(
                conn,
                (
                    "SELECT ad_id, position, media_path, media_type, file_ext "
                    "FROM ad_media_assets"
                ),
                "ad_id",
                referenced_ad_ids,
            )
            ad_media_assets = tuple(
                sorted(
                    (_row_to_media_asset(row) for row in media_rows),
                    key=lambda m: (natural_sort_key(m.ad_id), m.position),
                )
            )

        # 10. Grounded source-ID registry and quarantined post-as_of ID registry
        valid_ids: set[str] = {
            case.case_id,
            case.campaign_id,
            brief_path,
            *(s.scope_id for s in eligible_scopes),
            *(s.scope_id for s in ineligible_scopes),
            *(s.scope_id for s in unknown_eligibility_scopes),
            *(s.scope_id for s in peer_scopes),
            *(a.ad_id for a in campaign_ads),
            *(a.ad_id for a in peer_ads),
            *(lim.record.limit_id for lim in direct_ad_limits),
            *(lim.record.limit_id for lim in peer_ad_limits),
            *(v.delivery.delivery_id for v in direct_deliveries),
            *(v.delivery.delivery_id for v in peer_deliveries),
            *(r.record.report_id for r in direct_outcome_reports),
            *(r.record.report_id for r in peer_outcome_reports),
            *(r.record.report_id for r in direct_secondary_reports),
            *(r.record.report_id for r in peer_secondary_reports),
            *(g.comparison_id for g in direct_ab_tests),
            *(g.comparison_id for g in peer_ab_tests),
            *(v.segment_report_id for v in direct_video_segments),
            *(v.segment_report_id for v in peer_video_segments),
        }
        valid_source_ids = frozenset(valid_ids)
        excluded_post_as_of_source_ids = frozenset(excluded_ids - valid_source_ids)

        return CaseEvidenceBundle(
            case=case,
            campaign_id=case.campaign_id,
            brand_slug=brand_slug,
            campaign_title=campaign_title,
            brief_path=brief_path,
            eligible_scopes=eligible_scopes,
            ineligible_scopes=ineligible_scopes,
            unknown_eligibility_scopes=unknown_eligibility_scopes,
            peer_scopes=peer_scopes,
            direct_ad_limits=direct_ad_limits,
            peer_ad_limits=peer_ad_limits,
            direct_deliveries=direct_deliveries,
            peer_deliveries=peer_deliveries,
            direct_outcome_reports=direct_outcome_reports,
            peer_outcome_reports=peer_outcome_reports,
            direct_secondary_reports=direct_secondary_reports,
            peer_secondary_reports=peer_secondary_reports,
            missing_evidence_gaps=missing_evidence_gaps,
            direct_ab_tests=direct_ab_tests,
            peer_ab_tests=peer_ab_tests,
            direct_video_segments=direct_video_segments,
            peer_video_segments=peer_video_segments,
            campaign_ads=campaign_ads,
            peer_ads=peer_ads,
            ad_media_assets=ad_media_assets,
            valid_source_ids=valid_source_ids,
            excluded_post_as_of_counts=excluded_counts,
            excluded_post_as_of_source_ids=excluded_post_as_of_source_ids,
        )


__all__ = ["EvidenceRetriever"]
