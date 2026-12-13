"""Single-campaign SQLite workspace populator with transactional and FK enforcement."""

from __future__ import annotations

from contextlib import closing
from datetime import datetime, timezone
from pathlib import Path
import sqlite3

from campaign_prep import (
    DEFAULT_WORKSPACE_DB_PATH,
    SCHEMA_VERSION,
    WORKSPACE_TABLE_ORDER,
    CampaignDataBundle,
    WorkspaceSchemaError,
    connect_workspace,
)

from .models import (
    SAMPLE_REQUESTS_FILENAME,
    Stage1ContextError,
    WorkspaceConflictError,
    WorkspaceLoadResult,
)


def _quote_identifier(identifier: str) -> str:
    return '"' + identifier.replace('"', '""') + '"'


def _utc_now_iso() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def _expected_row_counts(bundle: CampaignDataBundle) -> dict[str, int]:
    return {
        "campaigns": 1,
        "supporting_data_sources": len(bundle.supporting_data_sources),
        "cases": len(bundle.cases),
        "ads": len(bundle.ads),
        "ad_media_assets": len(bundle.ad_media_assets),
        "case_scopes": len(bundle.case_scopes),
        "ad_limits": len(bundle.ad_limits),
        "delivery_report": len(bundle.delivery_report),
        "outcome_reports": len(bundle.outcome_reports),
        "secondary_reports": len(bundle.secondary_reports),
        "ab_tests": len(bundle.ab_tests),
        "video_segment_metrics": len(bundle.video_segment_metrics),
    }


def _expected_pk_sets(bundle: CampaignDataBundle) -> dict[str, set[tuple[object, ...]]]:
    return {
        "campaigns": {(bundle.campaign_id,)},
        "supporting_data_sources": {(src.source_key,) for src in bundle.supporting_data_sources},
        "cases": {(case.case_id,) for case in bundle.cases},
        "ads": {(ad.ad_id,) for ad in bundle.ads},
        "ad_media_assets": {(asset.ad_id, asset.position) for asset in bundle.ad_media_assets},
        "case_scopes": {(scope.scope_id,) for scope in bundle.case_scopes},
        "ad_limits": {(limit.limit_id,) for limit in bundle.ad_limits},
        "delivery_report": {(delivery.delivery_id,) for delivery in bundle.delivery_report},
        "outcome_reports": {(report.report_id,) for report in bundle.outcome_reports},
        "secondary_reports": {(report.report_id,) for report in bundle.secondary_reports},
        "ab_tests": {
            (ab.comparison_id, ab.arm_id, ab.delivery_id) for ab in bundle.ab_tests
        },
        "video_segment_metrics": {
            (seg.segment_report_id,) for seg in bundle.video_segment_metrics
        },
    }


_PK_COLUMNS_BY_TABLE: dict[str, tuple[str, ...]] = {
    "campaigns": ("campaign_id",),
    "supporting_data_sources": ("source_key",),
    "cases": ("case_id",),
    "ads": ("ad_id",),
    "ad_media_assets": ("ad_id", "position"),
    "case_scopes": ("scope_id",),
    "ad_limits": ("limit_id",),
    "delivery_report": ("delivery_id",),
    "outcome_reports": ("report_id",),
    "secondary_reports": ("report_id",),
    "ab_tests": ("comparison_id", "arm_id", "delivery_id"),
    "video_segment_metrics": ("segment_report_id",),
}


class WorkspaceManager:
    """Manages atomic, idempotent single-campaign population of the workspace SQLite DB."""

    def __init__(self, db_path: Path | str = DEFAULT_WORKSPACE_DB_PATH) -> None:
        self.db_path: Path = Path(db_path)

    def _verify_schema(self, conn: sqlite3.Connection) -> None:
        uv_row = conn.execute("PRAGMA user_version;").fetchone()
        version = int(uv_row[0]) if uv_row is not None else 0
        if version != SCHEMA_VERSION:
            raise WorkspaceSchemaError(
                f"Workspace schema version mismatch in '{self.db_path}': "
                f"expected {SCHEMA_VERSION}, found {version}."
            )

        existing_tables = {
            str(row[0])
            for row in conn.execute(
                "SELECT name FROM sqlite_master "
                "WHERE type = 'table' AND name NOT LIKE 'sqlite_%'"
            ).fetchall()
        }
        missing_tables = [t for t in WORKSPACE_TABLE_ORDER if t not in existing_tables]
        if missing_tables:
            raise WorkspaceSchemaError(
                f"Workspace database '{self.db_path}' is missing required tables: {missing_tables}"
            )

    def _read_row_counts(self, conn: sqlite3.Connection) -> dict[str, int]:
        counts: dict[str, int] = {}
        for table_name in WORKSPACE_TABLE_ORDER:
            row = conn.execute(
                f"SELECT COUNT(*) FROM {_quote_identifier(table_name)}"
            ).fetchone()
            counts[table_name] = int(row[0]) if row is not None else 0
        return counts

    def _verify_consistent_populated_workspace(
        self,
        conn: sqlite3.Connection,
        bundle: CampaignDataBundle,
        existing_request_dataset: str,
    ) -> dict[str, int]:
        if existing_request_dataset != bundle.request_dataset:
            raise WorkspaceConflictError(
                f"Workspace already contains campaign '{bundle.campaign_id}' from "
                f"request dataset '{existing_request_dataset}', which conflicts with "
                f"'{bundle.request_dataset}'."
            )

        actual_counts = self._read_row_counts(conn)
        expected_counts = _expected_row_counts(bundle)
        mismatched_counts = {
            table: (actual_counts[table], expected_counts[table])
            for table in WORKSPACE_TABLE_ORDER
            if actual_counts[table] != expected_counts[table]
        }
        if mismatched_counts:
            raise WorkspaceConflictError(
                f"Workspace row counts for already-populated campaign '{bundle.campaign_id}' "
                f"do not match bundle (actual, expected): {mismatched_counts}."
            )

        expected_pks = _expected_pk_sets(bundle)
        for table_name in WORKSPACE_TABLE_ORDER:
            pk_cols = ", ".join(_quote_identifier(col) for col in _PK_COLUMNS_BY_TABLE[table_name])
            rows = conn.execute(
                f"SELECT {pk_cols} FROM {_quote_identifier(table_name)}"
            ).fetchall()
            actual_pk_set = {tuple(row) for row in rows}
            if actual_pk_set != expected_pks[table_name]:
                raise WorkspaceConflictError(
                    f"Workspace primary keys for table '{table_name}' do not match "
                    f"bundle for campaign '{bundle.campaign_id}'."
                )

        fk_violations = conn.execute("PRAGMA foreign_key_check;").fetchall()
        if fk_violations:
            raise WorkspaceConflictError(
                f"Workspace failed PRAGMA foreign_key_check for campaign "
                f"'{bundle.campaign_id}': {fk_violations!r}"
            )

        return actual_counts

    def _insert_bundle(
        self,
        conn: sqlite3.Connection,
        bundle: CampaignDataBundle,
        loaded_at: str,
    ) -> None:
        # 1. campaigns
        conn.execute(
            """
            INSERT INTO campaigns (
                campaign_id, brand_slug, title, brief_path, brief_markdown,
                about_section, success_criteria_section, budget_section,
                request_dataset, loaded_at
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                bundle.brief.campaign_id,
                bundle.brief.brand_slug,
                bundle.brief.title,
                bundle.brief.brief_path,
                bundle.brief.brief_markdown,
                bundle.brief.about_section,
                bundle.brief.success_criteria_section,
                bundle.brief.budget_section,
                bundle.request_dataset,
                loaded_at,
            ),
        )

        # 2. supporting_data_sources
        conn.executemany(
            """
            INSERT INTO supporting_data_sources (
                source_key, campaign_id, source_type, source_name,
                relative_path, exists_on_disk, record_count, notes
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?)
            """,
            [
                (
                    src.source_key,
                    src.campaign_id,
                    src.source_type,
                    src.source_name,
                    src.relative_path,
                    1 if src.exists_on_disk else 0,
                    src.record_count,
                    src.notes,
                )
                for src in bundle.supporting_data_sources
            ],
        )

        # 3. cases
        conn.executemany(
            """
            INSERT INTO cases (
                case_id, campaign_id, question, as_of, decision_deadline,
                budget_usd, objective, success_event, outcome_value_usd,
                incentive_cost_usd, secondary_metric, secondary_operator,
                secondary_limit_pct
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            [
                (
                    case.case_id,
                    case.campaign_id,
                    case.question,
                    case.as_of,
                    case.decision_deadline,
                    case.budget_usd,
                    case.objective,
                    case.success_event,
                    case.outcome_value_usd,
                    case.incentive_cost_usd,
                    case.secondary_metric,
                    case.secondary_operator,
                    case.secondary_limit_pct,
                )
                for case in bundle.cases
            ],
        )

        # 4. ads
        conn.executemany(
            """
            INSERT INTO ads (
                ad_id, campaign_id, ad_copy, cta, media_path, ad_source, brand
            ) VALUES (?, ?, ?, ?, ?, ?, ?)
            """,
            [
                (
                    ad.ad_id,
                    ad.campaign_id,
                    ad.ad_copy,
                    ad.cta,
                    ad.media_path,
                    ad.ad_source,
                    ad.brand,
                )
                for ad in bundle.ads
            ],
        )

        # 5. ad_media_assets
        conn.executemany(
            """
            INSERT INTO ad_media_assets (
                ad_id, position, media_path, media_type, file_ext
            ) VALUES (?, ?, ?, ?, ?)
            """,
            [
                (
                    asset.ad_id,
                    asset.position,
                    asset.media_path,
                    asset.media_type,
                    asset.file_ext,
                )
                for asset in bundle.ad_media_assets
            ],
        )

        # 6. case_scopes
        conn.executemany(
            """
            INSERT INTO case_scopes (
                scope_id, campaign_id, case_id, scope_type, country, region,
                audience, platform, channel, device, os, language, age_band,
                eligible, max_spend_usd
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            [
                (
                    scope.scope_id,
                    scope.campaign_id,
                    scope.case_id,
                    scope.scope_type,
                    scope.country,
                    scope.region,
                    scope.audience,
                    scope.platform,
                    scope.channel,
                    scope.device,
                    scope.os,
                    scope.language,
                    scope.age_band,
                    scope.eligible,
                    scope.max_spend_usd,
                )
                for scope in bundle.case_scopes
            ],
        )

        # 7. ad_limits
        conn.executemany(
            """
            INSERT INTO ad_limits (
                limit_id, scope_id, ad_id, max_spend_usd, remaining_capacity,
                effective_on, reported_on, reason
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?)
            """,
            [
                (
                    limit.limit_id,
                    limit.scope_id,
                    limit.ad_id,
                    limit.max_spend_usd,
                    limit.remaining_capacity,
                    limit.effective_on,
                    limit.reported_on,
                    limit.reason,
                )
                for limit in bundle.ad_limits
            ],
        )

        # 8. delivery_report
        conn.executemany(
            """
            INSERT INTO delivery_report (
                delivery_id, scope_id, ad_id, delivery_date, impressions,
                clicks, interactions, video_starts, spend_usd
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            [
                (
                    delivery.delivery_id,
                    delivery.scope_id,
                    delivery.ad_id,
                    delivery.delivery_date,
                    delivery.impressions,
                    delivery.clicks,
                    delivery.interactions,
                    delivery.video_starts,
                    delivery.spend_usd,
                )
                for delivery in bundle.delivery_report
            ],
        )

        # 9. outcome_reports
        conn.executemany(
            """
            INSERT INTO outcome_reports (
                report_id, delivery_id, event, stage, count, reported_on,
                settles_on, measurement_definition
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?)
            """,
            [
                (
                    report.report_id,
                    report.delivery_id,
                    report.event,
                    report.stage,
                    report.count,
                    report.reported_on,
                    report.settles_on,
                    report.measurement_definition,
                )
                for report in bundle.outcome_reports
            ],
        )

        # 10. secondary_reports
        conn.executemany(
            """
            INSERT INTO secondary_reports (
                report_id, delivery_id, metric, numerator, denominator,
                window_days, reported_on, settles_on
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?)
            """,
            [
                (
                    report.report_id,
                    report.delivery_id,
                    report.metric,
                    report.numerator,
                    report.denominator,
                    report.window_days,
                    report.reported_on,
                    report.settles_on,
                )
                for report in bundle.secondary_reports
            ],
        )

        # 11. ab_tests
        conn.executemany(
            """
            INSERT INTO ab_tests (
                comparison_id, arm_id, delivery_id, assignment_method,
                changed_element, held_fixed, reported_on
            ) VALUES (?, ?, ?, ?, ?, ?, ?)
            """,
            [
                (
                    ab.comparison_id,
                    ab.arm_id,
                    ab.delivery_id,
                    ab.assignment_method,
                    ab.changed_element,
                    ab.held_fixed,
                    ab.reported_on,
                )
                for ab in bundle.ab_tests
            ],
        )

        # 12. video_segment_metrics
        conn.executemany(
            """
            INSERT INTO video_segment_metrics (
                segment_report_id, delivery_id, segment_start_ms,
                segment_end_ms, playbacks_at_start, playbacks_at_end,
                cta_clicks, reported_on
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?)
            """,
            [
                (
                    seg.segment_report_id,
                    seg.delivery_id,
                    seg.segment_start_ms,
                    seg.segment_end_ms,
                    seg.playbacks_at_start,
                    seg.playbacks_at_end,
                    seg.cta_clicks,
                    seg.reported_on,
                )
                for seg in bundle.video_segment_metrics
            ],
        )

    def populate_campaign(
        self,
        bundle: CampaignDataBundle,
        *,
        loaded_at: str | None = None,
        require_sample_dataset: bool = True,
    ) -> WorkspaceLoadResult:
        """Atomically populate the workspace SQLite database with a single campaign bundle.

        Preserves all campaign records without as_of filtering. Idempotent when the exact
        same campaign bundle is already populated; rejects conflicting campaigns or partial
        workspace state without mutating existing rows.
        """
        if require_sample_dataset and bundle.request_dataset != SAMPLE_REQUESTS_FILENAME:
            raise Stage1ContextError(
                f"Stage 1 workspace population requires '{SAMPLE_REQUESTS_FILENAME}'; "
                f"refusing bundle sourced from '{bundle.request_dataset}'."
            )

        if not self.db_path.is_file():
            raise WorkspaceSchemaError(f"Workspace database does not exist: {self.db_path}")

        with closing(connect_workspace(self.db_path, read_only=False)) as conn:
            self._verify_schema(conn)
            conn.isolation_level = None

            in_txn = False
            try:
                conn.execute("BEGIN IMMEDIATE;")
                in_txn = True

                existing_campaigns = conn.execute(
                    "SELECT campaign_id, request_dataset, loaded_at "
                    "FROM campaigns ORDER BY campaign_id"
                ).fetchall()

                if len(existing_campaigns) > 1:
                    found_ids = [str(row["campaign_id"]) for row in existing_campaigns]
                    raise WorkspaceConflictError(
                        f"Workspace contains multiple campaigns ({found_ids}); "
                        f"only single-campaign workspaces are supported."
                    )

                if len(existing_campaigns) == 1:
                    existing = existing_campaigns[0]
                    existing_cid = str(existing["campaign_id"])
                    if existing_cid != bundle.campaign_id:
                        raise WorkspaceConflictError(
                            f"Workspace is already populated with campaign '{existing_cid}'. "
                            f"Refusing to overwrite with '{bundle.campaign_id}' because "
                            f"clearing or rotating the workspace is out of scope for Stage 1."
                        )

                    actual_counts = self._verify_consistent_populated_workspace(
                        conn,
                        bundle,
                        existing_request_dataset=str(existing["request_dataset"]),
                    )
                    conn.execute("ROLLBACK;")
                    in_txn = False
                    return WorkspaceLoadResult(
                        campaign_id=bundle.campaign_id,
                        request_dataset=bundle.request_dataset,
                        already_populated=True,
                        loaded_at=str(existing["loaded_at"]),
                        row_counts=actual_counts,
                    )

                # Empty campaigns table: verify all 11 child tables are also empty
                actual_counts = self._read_row_counts(conn)
                non_empty_children = {
                    table: count
                    for table, count in actual_counts.items()
                    if table != "campaigns" and count > 0
                }
                if non_empty_children:
                    raise WorkspaceConflictError(
                        f"Workspace campaigns table is empty, but child tables contain "
                        f"unexpected rows: {non_empty_children}."
                    )

                effective_loaded_at = loaded_at if loaded_at is not None else _utc_now_iso()
                self._insert_bundle(conn, bundle, effective_loaded_at)

                fk_violations = conn.execute("PRAGMA foreign_key_check;").fetchall()
                if fk_violations:
                    raise WorkspaceSchemaError(
                        f"Foreign key check failed after populating campaign "
                        f"'{bundle.campaign_id}': {fk_violations!r}"
                    )

                conn.execute("COMMIT;")
                in_txn = False
                return WorkspaceLoadResult(
                    campaign_id=bundle.campaign_id,
                    request_dataset=bundle.request_dataset,
                    already_populated=False,
                    loaded_at=effective_loaded_at,
                    row_counts=_expected_row_counts(bundle),
                )
            except (WorkspaceConflictError, WorkspaceSchemaError, Stage1ContextError):
                if in_txn:
                    conn.execute("ROLLBACK;")
                raise
            except sqlite3.Error as exc:
                if in_txn:
                    conn.execute("ROLLBACK;")
                raise WorkspaceSchemaError(
                    f"SQLite error while populating campaign '{bundle.campaign_id}': {exc}"
                ) from exc


__all__ = ["WorkspaceManager"]
