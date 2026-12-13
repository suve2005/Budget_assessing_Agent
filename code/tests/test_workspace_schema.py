"""Verification tests for the Current Campaign Workspace SQLite schema and live DB."""

from __future__ import annotations

from contextlib import closing
from pathlib import Path
import sqlite3
import sys
import tempfile
import unittest

REPO_ROOT = Path(__file__).resolve().parents[2]
CODE_DIR = REPO_ROOT / "code"
if str(CODE_DIR) not in sys.path:
    sys.path.insert(0, str(CODE_DIR))

from campaign_prep import (  # noqa: E402
    DEFAULT_WORKSPACE_DB_PATH,
    EXPECTED_WORKSPACE_INDEXES,
    SCHEMA_VERSION,
    WORKSPACE_TABLE_ORDER,
    CampaignDataBundle,
    DatasetReader,
    WorkspaceSchemaError,
    connect_workspace,
    initialize_empty_workspace,
    inspect_workspace_schema,
)

LIVE_WORKSPACE_DB = REPO_ROOT / DEFAULT_WORKSPACE_DB_PATH
DATASET_DIR = REPO_ROOT / "dataset"

EXPECTED_TABLES_SORTED = tuple(sorted(WORKSPACE_TABLE_ORDER))
EXPECTED_INDEXES_SORTED = tuple(sorted(EXPECTED_WORKSPACE_INDEXES))


def _insert_synthetic_campaign(
    conn: sqlite3.Connection,
    *,
    campaign_id: str,
    prefix: str,
) -> None:
    """Populate all 12 workspace tables for one campaign with multi-case & peer data."""
    conn.execute("BEGIN")
    try:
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
                campaign_id,
                f"brand_{prefix}",
                f"Brand {prefix.upper()} Launch",
                f"campaign_briefs/brand_{prefix}.md",
                f"# Brand {prefix.upper()} Launch\n- **Campaign ID** `{campaign_id}`\n",
                "About section text.",
                "Success criteria text.",
                "Budget section text.",
                "marketing_requests.csv",
                "2026-12-12T00:00:00Z",
            ),
        )

        # 2. supporting_data_sources
        conn.execute(
            """
            INSERT INTO supporting_data_sources (
                source_key, campaign_id, source_type, source_name,
                relative_path, exists_on_disk, record_count, notes
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                f"{campaign_id}:request_csv:marketing_requests.csv",
                campaign_id,
                "request_csv",
                "marketing_requests.csv",
                "marketing_requests.csv",
                1,
                2,
                "cases=2",
            ),
        )
        conn.execute(
            """
            INSERT INTO supporting_data_sources (
                source_key, campaign_id, source_type, source_name,
                relative_path, exists_on_disk, record_count, notes
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                f"{campaign_id}:sqlite_db:ads",
                campaign_id,
                "sqlite_db",
                "ads.sqlite",
                "ads.sqlite",
                1,
                2,
                "direct_campaign_ads=1; peer_ads=1",
            ),
        )

        # 3. cases (multiple cases with distinct as_of dates under one campaign)
        case_1 = f"{prefix}_case_1"
        case_2 = f"{prefix}_case_2"
        conn.execute(
            """
            INSERT INTO cases (
                case_id, campaign_id, question, as_of, decision_deadline,
                budget_usd, objective, success_event, outcome_value_usd,
                incentive_cost_usd, secondary_metric, secondary_operator,
                secondary_limit_pct
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                case_1,
                campaign_id,
                "Allocate Q2 budget for wave 1?",
                "2026-06-01",
                "2026-06-10",
                50000.0,
                "cost_per_outcome",
                "purchase",
                None,
                None,
                "refund_rate",
                "<=",
                5.0,
            ),
        )
        conn.execute(
            """
            INSERT INTO cases (
                case_id, campaign_id, question, as_of, decision_deadline,
                budget_usd, objective, success_event, outcome_value_usd,
                incentive_cost_usd, secondary_metric, secondary_operator,
                secondary_limit_pct
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                case_2,
                campaign_id,
                "Allocate Q2 budget for wave 2?",
                "2026-06-15",
                "2026-06-25",
                75000.0,
                "net_value",
                "subscription",
                120.0,
                15.0,
                "retention_30d",
                ">=",
                40.0,
            ),
        )

        # 4. ads (one campaign ad + one peer ad)
        ad_camp = f"{prefix}_ad_1"
        ad_peer = f"{prefix}_ad_peer_1"
        conn.execute(
            """
            INSERT INTO ads (ad_id, campaign_id, ad_copy, cta, media_path, ad_source, brand)
            VALUES (?, ?, ?, ?, ?, ?, ?)
            """,
            (
                ad_camp,
                campaign_id,
                "Carousel launch copy",
                "Shop Now",
                f"media/{prefix}_1.jpg\nmedia/{prefix}_2.jpg\nmedia/{prefix}_3.mp4",
                "campaign",
                f"Brand {prefix}",
            ),
        )
        conn.execute(
            """
            INSERT INTO ads (ad_id, campaign_id, ad_copy, cta, media_path, ad_source, brand)
            VALUES (?, ?, ?, ?, ?, ?, ?)
            """,
            (
                ad_peer,
                campaign_id,
                "Peer benchmark video copy",
                "Learn More",
                f"media/{prefix}_peer.mp4",
                "peer",
                "Peer Brand",
            ),
        )

        # 5. ad_media_assets (multi-slide carousel + peer video)
        media_rows = (
            (ad_camp, 0, f"media/{prefix}_1.jpg", "image", ".jpg"),
            (ad_camp, 1, f"media/{prefix}_2.jpg", "image", ".jpg"),
            (ad_camp, 2, f"media/{prefix}_3.mp4", "video", ".mp4"),
            (ad_peer, 0, f"media/{prefix}_peer.mp4", "video", ".mp4"),
        )
        conn.executemany(
            """
            INSERT INTO ad_media_assets (ad_id, position, media_path, media_type, file_ext)
            VALUES (?, ?, ?, ?, ?)
            """,
            media_rows,
        )

        # 6. case_scopes (direct scopes for both cases + peer scope with case_id=NULL)
        scope_1 = f"{prefix}_scope_1"
        scope_2 = f"{prefix}_scope_2"
        scope_peer = f"{prefix}_scope_peer"
        conn.executemany(
            """
            INSERT INTO case_scopes (
                scope_id, campaign_id, case_id, scope_type, country, region,
                audience, platform, channel, device, os, language, age_band,
                eligible, max_spend_usd
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                (
                    scope_1,
                    campaign_id,
                    case_1,
                    "case",
                    "US",
                    "NA",
                    "prospecting",
                    "Meta",
                    "social",
                    "mobile",
                    "iOS",
                    "en",
                    "25-34",
                    1,
                    30000.0,
                ),
                (
                    scope_2,
                    campaign_id,
                    case_2,
                    "case",
                    "US",
                    "NA",
                    "retargeting",
                    "YouTube",
                    "video",
                    "desktop",
                    "macOS",
                    "en",
                    "35-44",
                    1,
                    40000.0,
                ),
                (
                    scope_peer,
                    campaign_id,
                    None,
                    "peer",
                    "US",
                    "NA",
                    "prospecting",
                    "Meta",
                    "social",
                    "mobile",
                    "iOS",
                    "en",
                    "25-34",
                    None,
                    None,
                ),
            ),
        )

        # 7. ad_limits (scope-level ad_id=NULL and ad-specific ad_id!=NULL)
        conn.executemany(
            """
            INSERT INTO ad_limits (
                limit_id, scope_id, ad_id, max_spend_usd, remaining_capacity,
                effective_on, reported_on, reason
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                (
                    f"{prefix}_lim_1",
                    scope_1,
                    None,
                    25000.0,
                    None,
                    "2026-06-01",
                    "2026-05-30",
                    "Channel cap",
                ),
                (
                    f"{prefix}_lim_2",
                    scope_2,
                    ad_camp,
                    None,
                    500,
                    "2026-06-15",
                    "2026-06-12",
                    "Inventory cap",
                ),
            ),
        )

        # 8. delivery_report (3 deliveries: 2 on direct scopes + 1 on peer scope)
        del_1 = f"{prefix}_del_1"
        del_2 = f"{prefix}_del_2"
        del_peer = f"{prefix}_del_peer"
        conn.executemany(
            """
            INSERT INTO delivery_report (
                delivery_id, scope_id, ad_id, delivery_date, impressions,
                clicks, interactions, video_starts, spend_usd
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                (del_1, scope_1, ad_camp, "2026-05-20", 100000, 2500, 3000, 15000, 5000.0),
                (del_2, scope_2, ad_camp, "2026-06-05", 120000, 3100, 3600, 18000, 6200.0),
                (del_peer, scope_peer, ad_peer, "2026-05-10", 80000, 1900, 2100, 12000, 4100.0),
            ),
        )

        # 9. outcome_reports (settled row + pending row with count=NULL, settles_on!=NULL)
        conn.executemany(
            """
            INSERT INTO outcome_reports (
                report_id, delivery_id, event, stage, count, reported_on,
                settles_on, measurement_definition
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                (
                    f"{prefix}_out_1",
                    del_1,
                    "purchase",
                    "outcome",
                    180,
                    "2026-05-28",
                    None,
                    "7d click-through confirmed purchase",
                ),
                (
                    f"{prefix}_out_2",
                    del_2,
                    "subscription",
                    "outcome",
                    None,
                    "2026-06-10",
                    "2026-06-24",
                    "14d settlement window",
                ),
            ),
        )

        # 10. secondary_reports (settled row + pending row with numerator=NULL)
        conn.executemany(
            """
            INSERT INTO secondary_reports (
                report_id, delivery_id, metric, numerator, denominator,
                window_days, reported_on, settles_on
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                (
                    f"{prefix}_sec_1",
                    del_1,
                    "refund_rate",
                    5,
                    180,
                    14,
                    "2026-05-29",
                    None,
                ),
                (
                    f"{prefix}_sec_2",
                    del_2,
                    "retention_30d",
                    None,
                    200,
                    30,
                    "2026-06-12",
                    "2026-07-05",
                ),
            ),
        )

        # 11. ab_tests (multi-delivery arm: 2 deliveries in arm_A + 1 delivery in arm_B)
        conn.executemany(
            """
            INSERT INTO ab_tests (
                comparison_id, arm_id, delivery_id, assignment_method,
                changed_element, held_fixed, reported_on
            ) VALUES (?, ?, ?, ?, ?, ?, ?)
            """,
            (
                (
                    f"{prefix}_cmp_1",
                    "arm_A",
                    del_1,
                    "randomized_split",
                    "creative_format",
                    "audience,channel",
                    "2026-05-30",
                ),
                (
                    f"{prefix}_cmp_1",
                    "arm_A",
                    del_2,
                    "randomized_split",
                    "creative_format",
                    "audience,channel",
                    "2026-05-30",
                ),
                (
                    f"{prefix}_cmp_1",
                    "arm_B",
                    del_peer,
                    "randomized_split",
                    "creative_format",
                    "audience,channel",
                    "2026-05-30",
                ),
            ),
        )

        # 12. video_segment_metrics
        conn.executemany(
            """
            INSERT INTO video_segment_metrics (
                segment_report_id, delivery_id, segment_start_ms, segment_end_ms,
                playbacks_at_start, playbacks_at_end, cta_clicks, reported_on
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                (f"{prefix}_vseg_1", del_1, 0, 3000, 15000, 11200, 120, "2026-05-25"),
                (f"{prefix}_vseg_2", del_1, 3000, 10000, 11200, 6400, 310, "2026-05-25"),
            ),
        )

        conn.commit()
    except Exception:
        conn.rollback()
        raise


def _insert_real_bundle(conn: sqlite3.Connection, bundle: CampaignDataBundle) -> None:
    """Insert a complete real CampaignDataBundle into a disposable workspace DB."""
    conn.execute("BEGIN")
    try:
        conn.execute(
            """
            INSERT INTO campaigns (
                campaign_id, brand_slug, title, brief_path, brief_markdown,
                about_section, success_criteria_section, budget_section,
                request_dataset, loaded_at
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                bundle.campaign_id,
                bundle.brief.brand_slug,
                bundle.brief.title,
                bundle.brief.brief_path,
                bundle.brief.brief_markdown,
                bundle.brief.about_section,
                bundle.brief.success_criteria_section,
                bundle.brief.budget_section,
                bundle.request_dataset,
                "2026-12-12T00:00:00Z",
            ),
        )
        conn.executemany(
            """
            INSERT INTO supporting_data_sources (
                source_key, campaign_id, source_type, source_name,
                relative_path, exists_on_disk, record_count, notes
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?)
            """,
            [
                (
                    s.source_key,
                    s.campaign_id,
                    s.source_type,
                    s.source_name,
                    s.relative_path,
                    int(s.exists_on_disk),
                    s.record_count,
                    s.notes,
                )
                for s in bundle.supporting_data_sources
            ],
        )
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
                    c.case_id,
                    c.campaign_id,
                    c.question,
                    c.as_of,
                    c.decision_deadline,
                    c.budget_usd,
                    c.objective,
                    c.success_event,
                    c.outcome_value_usd,
                    c.incentive_cost_usd,
                    c.secondary_metric,
                    c.secondary_operator,
                    c.secondary_limit_pct,
                )
                for c in bundle.cases
            ],
        )
        conn.executemany(
            """
            INSERT INTO ads (ad_id, campaign_id, ad_copy, cta, media_path, ad_source, brand)
            VALUES (?, ?, ?, ?, ?, ?, ?)
            """,
            [
                (a.ad_id, a.campaign_id, a.ad_copy, a.cta, a.media_path, a.ad_source, a.brand)
                for a in bundle.ads
            ],
        )
        conn.executemany(
            """
            INSERT INTO ad_media_assets (ad_id, position, media_path, media_type, file_ext)
            VALUES (?, ?, ?, ?, ?)
            """,
            [
                (m.ad_id, m.position, m.media_path, m.media_type, m.file_ext)
                for m in bundle.ad_media_assets
            ],
        )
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
                    sc.scope_id,
                    sc.campaign_id,
                    sc.case_id,
                    sc.scope_type,
                    sc.country,
                    sc.region,
                    sc.audience,
                    sc.platform,
                    sc.channel,
                    sc.device,
                    sc.os,
                    sc.language,
                    sc.age_band,
                    sc.eligible,
                    sc.max_spend_usd,
                )
                for sc in bundle.case_scopes
            ],
        )
        conn.executemany(
            """
            INSERT INTO ad_limits (
                limit_id, scope_id, ad_id, max_spend_usd, remaining_capacity,
                effective_on, reported_on, reason
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?)
            """,
            [
                (
                    al.limit_id,
                    al.scope_id,
                    al.ad_id,
                    al.max_spend_usd,
                    al.remaining_capacity,
                    al.effective_on,
                    al.reported_on,
                    al.reason,
                )
                for al in bundle.ad_limits
            ],
        )
        conn.executemany(
            """
            INSERT INTO delivery_report (
                delivery_id, scope_id, ad_id, delivery_date, impressions,
                clicks, interactions, video_starts, spend_usd
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            [
                (
                    d.delivery_id,
                    d.scope_id,
                    d.ad_id,
                    d.delivery_date,
                    d.impressions,
                    d.clicks,
                    d.interactions,
                    d.video_starts,
                    d.spend_usd,
                )
                for d in bundle.delivery_report
            ],
        )
        conn.executemany(
            """
            INSERT INTO outcome_reports (
                report_id, delivery_id, event, stage, count, reported_on,
                settles_on, measurement_definition
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?)
            """,
            [
                (
                    o.report_id,
                    o.delivery_id,
                    o.event,
                    o.stage,
                    o.count,
                    o.reported_on,
                    o.settles_on,
                    o.measurement_definition,
                )
                for o in bundle.outcome_reports
            ],
        )
        conn.executemany(
            """
            INSERT INTO secondary_reports (
                report_id, delivery_id, metric, numerator, denominator,
                window_days, reported_on, settles_on
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?)
            """,
            [
                (
                    sr.report_id,
                    sr.delivery_id,
                    sr.metric,
                    sr.numerator,
                    sr.denominator,
                    sr.window_days,
                    sr.reported_on,
                    sr.settles_on,
                )
                for sr in bundle.secondary_reports
            ],
        )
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
        conn.executemany(
            """
            INSERT INTO video_segment_metrics (
                segment_report_id, delivery_id, segment_start_ms, segment_end_ms,
                playbacks_at_start, playbacks_at_end, cta_clicks, reported_on
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?)
            """,
            [
                (
                    vm.segment_report_id,
                    vm.delivery_id,
                    vm.segment_start_ms,
                    vm.segment_end_ms,
                    vm.playbacks_at_start,
                    vm.playbacks_at_end,
                    vm.cta_clicks,
                    vm.reported_on,
                )
                for vm in bundle.video_segment_metrics
            ],
        )
        conn.commit()
    except Exception:
        conn.rollback()
        raise


class TestLiveWorkspaceDatabase(unittest.TestCase):
    """Criteria 1, 2, 3: Read-only verification of workspace/current_campaign.sqlite."""

    def test_live_workspace_db_exists_and_passes_schema_inspection(self) -> None:
        self.assertTrue(
            LIVE_WORKSPACE_DB.is_file(),
            f"Expected workspace SQLite database at {LIVE_WORKSPACE_DB}",
        )
        report = inspect_workspace_schema(LIVE_WORKSPACE_DB)

        self.assertEqual(report.schema_version, SCHEMA_VERSION)
        self.assertEqual(report.schema_version, 1)
        self.assertTrue(report.foreign_keys_enabled)
        self.assertEqual(report.foreign_key_violations, ())
        self.assertTrue(report.matches_expected_tables)
        self.assertEqual(len(report.tables), 12)
        self.assertEqual(report.tables, EXPECTED_TABLES_SORTED)
        self.assertEqual(len(report.indexes), 15)
        self.assertEqual(report.indexes, EXPECTED_INDEXES_SORTED)

        campaign_count = report.row_counts["campaigns"]
        self.assertIn(
            campaign_count,
            (0, 1),
            f"Live workspace DB must hold 0 or 1 campaign, found {campaign_count}.",
        )
        if campaign_count == 0:
            self.assertTrue(report.is_empty)
            self.assertEqual(
                report.row_counts,
                {table: 0 for table in EXPECTED_TABLES_SORTED},
            )
        else:
            self.assertFalse(report.is_empty)
            self.assertGreaterEqual(
                report.row_counts["cases"],
                1,
                "Populated live workspace DB must contain at least 1 case.",
            )
            self.assertGreaterEqual(
                report.row_counts["supporting_data_sources"],
                1,
                "Populated live workspace DB must contain at least 1 supporting data source.",
            )

    def test_live_workspace_db_direct_readonly_sqlite_checks(self) -> None:
        uri = f"{LIVE_WORKSPACE_DB.resolve().as_uri()}?mode=ro"
        with closing(sqlite3.connect(uri, uri=True)) as conn:
            conn.execute("PRAGMA foreign_keys = ON;")
            self.assertEqual(conn.execute("PRAGMA user_version;").fetchone()[0], 1)
            self.assertEqual(conn.execute("PRAGMA foreign_keys;").fetchone()[0], 1)
            self.assertEqual(conn.execute("PRAGMA foreign_key_check;").fetchall(), [])

            all_tables = tuple(
                row[0]
                for row in conn.execute(
                    "SELECT name FROM sqlite_master WHERE type = 'table' ORDER BY name"
                ).fetchall()
            )
            self.assertNotIn("sqlite_sequence", all_tables)
            self.assertEqual(all_tables, EXPECTED_TABLES_SORTED)

            explicit_indexes = tuple(
                row[0]
                for row in conn.execute(
                    "SELECT name FROM sqlite_master "
                    "WHERE type = 'index' AND name NOT LIKE 'sqlite_autoindex_%' "
                    "ORDER BY name"
                ).fetchall()
            )
            self.assertEqual(explicit_indexes, EXPECTED_INDEXES_SORTED)

            row_counts = {
                table: conn.execute(f'SELECT COUNT(*) FROM "{table}"').fetchone()[0]
                for table in all_tables
            }
            self.assertIn(
                row_counts["campaigns"],
                (0, 1),
                f"Live workspace DB must hold 0 or 1 campaign, found {row_counts['campaigns']}.",
            )
            if row_counts["campaigns"] == 0:
                for table, count in row_counts.items():
                    self.assertEqual(
                        count,
                        0,
                        f"Table '{table}' in empty live workspace DB must contain 0 rows, found {count}.",
                    )
            else:
                self.assertGreaterEqual(row_counts["cases"], 1)
                self.assertGreaterEqual(row_counts["supporting_data_sources"], 1)


class TestWorkspaceSchemaBehavior(unittest.TestCase):
    """Criteria 2, 4, 5: Schema lifecycle, multi-case campaign storage, constraints, and reuse."""

    def test_initialize_empty_workspace_idempotent_and_recreate(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_dir:
            tmp_db = Path(tmp_dir) / "nested" / "workspace.sqlite"
            created = initialize_empty_workspace(tmp_db)
            self.assertEqual(created, tmp_db)
            self.assertTrue(tmp_db.is_file())

            report = inspect_workspace_schema(tmp_db)
            self.assertEqual(report.schema_version, 1)
            self.assertTrue(report.matches_expected_tables)
            self.assertEqual(report.indexes, EXPECTED_INDEXES_SORTED)
            self.assertTrue(report.is_empty)

            # Re-initializing without recreate is idempotent
            initialize_empty_workspace(tmp_db, recreate=False)
            self.assertTrue(inspect_workspace_schema(tmp_db).is_empty)

            # Populate data, then recreate=True clears it completely
            with closing(connect_workspace(tmp_db)) as conn:
                _insert_synthetic_campaign(conn, campaign_id="campaign_temp", prefix="tmp")
            self.assertFalse(inspect_workspace_schema(tmp_db).is_empty)

            initialize_empty_workspace(tmp_db, recreate=True)
            recreated_report = inspect_workspace_schema(tmp_db)
            self.assertTrue(recreated_report.is_empty)
            self.assertTrue(recreated_report.matches_expected_tables)
            self.assertEqual(recreated_report.indexes, EXPECTED_INDEXES_SORTED)

    def test_memory_initialization_and_readonly_connection_guards(self) -> None:
        self.assertEqual(initialize_empty_workspace(":memory:"), ":memory:")

        with tempfile.TemporaryDirectory() as tmp_dir:
            missing_db = Path(tmp_dir) / "does_not_exist.sqlite"
            with self.assertRaises(WorkspaceSchemaError):
                connect_workspace(missing_db, read_only=True)

            tmp_db = Path(tmp_dir) / "ro_test.sqlite"
            initialize_empty_workspace(tmp_db)
            with closing(connect_workspace(tmp_db, read_only=True)) as conn:
                self.assertEqual(conn.execute("PRAGMA foreign_keys;").fetchone()[0], 1)
                with self.assertRaises(sqlite3.OperationalError):
                    conn.execute(
                        "INSERT INTO campaigns VALUES "
                        "('c1','b','t','p','m','a','s','bu','csv','2026-01-01T00:00:00Z')"
                    )

    def test_multi_case_single_campaign_full_12_table_storage(self) -> None:
        """Criterion 4: 1 campaign with 2 cases, direct+peer scopes, carousel, pending reports, multi-delivery AB arm."""
        with tempfile.TemporaryDirectory() as tmp_dir:
            tmp_db = Path(tmp_dir) / "multi_case.sqlite"
            initialize_empty_workspace(tmp_db)

            with closing(connect_workspace(tmp_db)) as conn:
                _insert_synthetic_campaign(conn, campaign_id="campaign_A", prefix="a")
                self.assertEqual(conn.execute("PRAGMA foreign_key_check;").fetchall(), [])

                # Verify multi-case rows and distinct as_of dates
                case_rows = conn.execute(
                    "SELECT case_id, as_of FROM cases WHERE campaign_id = 'campaign_A' ORDER BY as_of"
                ).fetchall()
                self.assertEqual(len(case_rows), 2)
                self.assertEqual(case_rows[0]["as_of"], "2026-06-01")
                self.assertEqual(case_rows[1]["as_of"], "2026-06-15")

                # Verify peer scope has case_id IS NULL
                peer_scopes = conn.execute(
                    "SELECT scope_id, case_id FROM case_scopes WHERE scope_type = 'peer'"
                ).fetchall()
                self.assertEqual(len(peer_scopes), 1)
                self.assertIsNone(peer_scopes[0]["case_id"])

                # Verify multi-delivery A/B arm has 2 deliveries
                arm_a_count = conn.execute(
                    "SELECT COUNT(*) FROM ab_tests WHERE comparison_id = 'a_cmp_1' AND arm_id = 'arm_A'"
                ).fetchone()[0]
                self.assertEqual(arm_a_count, 2)

                # Verify pending outcome & secondary reports stored cleanly
                pending_out = conn.execute(
                    "SELECT count, settles_on FROM outcome_reports WHERE report_id = 'a_out_2'"
                ).fetchone()
                self.assertIsNone(pending_out["count"])
                self.assertEqual(pending_out["settles_on"], "2026-06-24")

                pending_sec = conn.execute(
                    "SELECT numerator, settles_on FROM secondary_reports WHERE report_id = 'a_sec_2'"
                ).fetchone()
                self.assertIsNone(pending_sec["numerator"])
                self.assertEqual(pending_sec["settles_on"], "2026-07-05")

            report = inspect_workspace_schema(tmp_db)
            self.assertEqual(report.foreign_key_violations, ())
            for table in WORKSPACE_TABLE_ORDER:
                self.assertGreater(
                    report.row_counts[table],
                    0,
                    f"Expected non-zero rows in table '{table}' after loading synthetic campaign.",
                )

    def test_schema_constraints_reject_invalid_inputs(self) -> None:
        """Criterion 4 (negative): FK, CHECK, and UNIQUE constraints reject invalid rows."""
        with tempfile.TemporaryDirectory() as tmp_dir:
            tmp_db = Path(tmp_dir) / "constraints.sqlite"
            initialize_empty_workspace(tmp_db)

            with closing(connect_workspace(tmp_db)) as conn:
                _insert_synthetic_campaign(conn, campaign_id="campaign_A", prefix="a")

                bad_statements: tuple[tuple[str, str, tuple[object, ...]], ...] = (
                    (
                        "fk_unknown_campaign_in_cases",
                        "INSERT INTO cases VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?)",
                        (
                            "bad_case_fk",
                            "nonexistent_campaign",
                            "q",
                            "2026-06-01",
                            "2026-06-10",
                            1000.0,
                            "cost_per_outcome",
                            "purchase",
                            None,
                            None,
                            "refund_rate",
                            "<=",
                            5.0,
                        ),
                    ),
                    (
                        "fk_unknown_case_in_case_scopes",
                        "INSERT INTO case_scopes VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)",
                        (
                            "bad_scope_fk",
                            "campaign_A",
                            "nonexistent_case",
                            "case",
                            "US",
                            None,
                            None,
                            None,
                            None,
                            None,
                            None,
                            None,
                            None,
                            1,
                            100.0,
                        ),
                    ),
                    (
                        "fk_unknown_delivery_in_outcome_reports",
                        "INSERT INTO outcome_reports VALUES (?,?,?,?,?,?,?,?)",
                        (
                            "bad_out_fk",
                            "nonexistent_delivery",
                            "purchase",
                            "outcome",
                            10,
                            "2026-05-25",
                            None,
                            None,
                        ),
                    ),
                    (
                        "fk_unknown_ad_in_delivery_report",
                        "INSERT INTO delivery_report VALUES (?,?,?,?,?,?,?,?,?)",
                        (
                            "bad_del_fk",
                            "a_scope_1",
                            "nonexistent_ad",
                            "2026-05-25",
                            100,
                            10,
                            10,
                            0,
                            50.0,
                        ),
                    ),
                    (
                        "scope_type_case_with_null_case_id",
                        "INSERT INTO case_scopes VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)",
                        (
                            "bad_scope_case_null",
                            "campaign_A",
                            None,
                            "case",
                            "US",
                            None,
                            None,
                            None,
                            None,
                            None,
                            None,
                            None,
                            None,
                            1,
                            100.0,
                        ),
                    ),
                    (
                        "scope_type_peer_with_non_null_case_id",
                        "INSERT INTO case_scopes VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)",
                        (
                            "bad_scope_peer_case",
                            "campaign_A",
                            "a_case_1",
                            "peer",
                            "US",
                            None,
                            None,
                            None,
                            None,
                            None,
                            None,
                            None,
                            None,
                            None,
                            None,
                        ),
                    ),
                    (
                        "invalid_ad_source",
                        "INSERT INTO ads VALUES (?,?,?,?,?,?,?)",
                        ("bad_ad_src", "campaign_A", "copy", "cta", None, "external", "Brand"),
                    ),
                    (
                        "invalid_as_of_date_format",
                        "INSERT INTO cases VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?)",
                        (
                            "bad_case_date",
                            "campaign_A",
                            "q",
                            "2026/06/01",
                            "2026-06-10",
                            1000.0,
                            "cost_per_outcome",
                            "purchase",
                            None,
                            None,
                            "refund_rate",
                            "<=",
                            5.0,
                        ),
                    ),
                    (
                        "decision_deadline_before_as_of",
                        "INSERT INTO cases VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?)",
                        (
                            "bad_case_deadline",
                            "campaign_A",
                            "q",
                            "2026-06-15",
                            "2026-06-01",
                            1000.0,
                            "cost_per_outcome",
                            "purchase",
                            None,
                            None,
                            "refund_rate",
                            "<=",
                            5.0,
                        ),
                    ),
                    (
                        "invalid_delivery_date_format",
                        "INSERT INTO delivery_report VALUES (?,?,?,?,?,?,?,?,?)",
                        (
                            "bad_del_date",
                            "a_scope_1",
                            "a_ad_1",
                            "20-05-2026",
                            100,
                            10,
                            10,
                            0,
                            50.0,
                        ),
                    ),
                    (
                        "secondary_report_numerator_gt_denominator",
                        "INSERT INTO secondary_reports VALUES (?,?,?,?,?,?,?,?)",
                        (
                            "bad_sec_ratio",
                            "a_del_1",
                            "bounce_rate",
                            150,
                            100,
                            7,
                            "2026-05-29",
                            None,
                        ),
                    ),
                    (
                        "secondary_report_pending_with_numerator_not_null",
                        "INSERT INTO secondary_reports VALUES (?,?,?,?,?,?,?,?)",
                        (
                            "bad_sec_pending",
                            "a_del_1",
                            "churn_rate",
                            10,
                            100,
                            30,
                            "2026-05-29",
                            "2026-06-29",
                        ),
                    ),
                    (
                        "outcome_report_pending_with_count_not_null",
                        "INSERT INTO outcome_reports VALUES (?,?,?,?,?,?,?,?)",
                        (
                            "bad_out_pending",
                            "a_del_1",
                            "signup",
                            "outcome",
                            25,
                            "2026-05-29",
                            "2026-06-15",
                            None,
                        ),
                    ),
                    (
                        "duplicate_ad_media_asset_path",
                        "INSERT INTO ad_media_assets VALUES (?,?,?,?,?)",
                        ("a_ad_1", 99, "media/a_1.jpg", "image", ".jpg"),
                    ),
                    (
                        "ad_limit_both_caps_null",
                        "INSERT INTO ad_limits VALUES (?,?,?,?,?,?,?,?)",
                        ("bad_lim_null", "a_scope_1", "a_ad_1", None, None, None, None, "none"),
                    ),
                    (
                        "video_segment_playbacks_end_gt_start",
                        "INSERT INTO video_segment_metrics VALUES (?,?,?,?,?,?,?,?)",
                        ("bad_vseg_pb", "a_del_1", 10000, 15000, 100, 200, 5, "2026-05-25"),
                    ),
                    (
                        "video_segment_end_ms_lte_start_ms",
                        "INSERT INTO video_segment_metrics VALUES (?,?,?,?,?,?,?,?)",
                        ("bad_vseg_ms", "a_del_1", 5000, 5000, 100, 80, 5, "2026-05-25"),
                    ),
                )

                for label, sql, params in bad_statements:
                    with self.subTest(constraint=label):
                        with self.assertRaises(sqlite3.IntegrityError):
                            conn.execute(sql, params)
                        conn.rollback()

    def test_workspace_reusable_via_cascade_delete_between_campaigns(self) -> None:
        """Criterion 5: DELETE FROM campaigns cascades to 0 rows across all 12 tables and allows loading Campaign B."""
        with tempfile.TemporaryDirectory() as tmp_dir:
            tmp_db = Path(tmp_dir) / "reusable.sqlite"
            initialize_empty_workspace(tmp_db)

            # Load Campaign A
            with closing(connect_workspace(tmp_db)) as conn:
                _insert_synthetic_campaign(conn, campaign_id="campaign_A", prefix="a")

            report_a = inspect_workspace_schema(tmp_db)
            self.assertFalse(report_a.is_empty)
            for table in WORKSPACE_TABLE_ORDER:
                self.assertGreater(report_a.row_counts[table], 0)

            # Delete Campaign A -> CASCADE must leave strictly 0 rows in ALL 12 tables
            with closing(connect_workspace(tmp_db)) as conn:
                conn.execute("DELETE FROM campaigns WHERE campaign_id = ?", ("campaign_A",))
                conn.commit()
                self.assertEqual(conn.execute("PRAGMA foreign_key_check;").fetchall(), [])

            report_cleared = inspect_workspace_schema(tmp_db)
            self.assertTrue(report_cleared.is_empty)
            self.assertEqual(
                report_cleared.row_counts,
                {table: 0 for table in EXPECTED_TABLES_SORTED},
            )

            # Reuse exact same workspace DB (without rebuilding schema) for Campaign B
            with closing(connect_workspace(tmp_db)) as conn:
                _insert_synthetic_campaign(conn, campaign_id="campaign_B", prefix="b")
                self.assertEqual(conn.execute("PRAGMA foreign_key_check;").fetchall(), [])
                cids = [r[0] for r in conn.execute("SELECT campaign_id FROM campaigns").fetchall()]
                self.assertEqual(cids, ["campaign_B"])

            report_b = inspect_workspace_schema(tmp_db)
            self.assertFalse(report_b.is_empty)
            self.assertEqual(report_b.foreign_key_violations, ())
            for table in WORKSPACE_TABLE_ORDER:
                self.assertGreater(report_b.row_counts[table], 0)

    def test_real_prepared_campaigns_load_and_cascade_cleanly_in_temp_workspace(self) -> None:
        """End-to-end schema compatibility: real bundles (carousel, text-only, video, peer) load and cascade cleanly."""
        reader = DatasetReader(DATASET_DIR, requests_filename="marketing_requests.csv")
        sample_campaigns = ("campaign_01", "campaign_07", "campaign_13", "campaign_22")

        with tempfile.TemporaryDirectory() as tmp_dir:
            tmp_db = Path(tmp_dir) / "real_campaigns.sqlite"
            initialize_empty_workspace(tmp_db)

            with closing(connect_workspace(tmp_db)) as conn:
                for cid in sample_campaigns:
                    with self.subTest(campaign_id=cid):
                        bundle = reader.prepare_campaign(cid)
                        _insert_real_bundle(conn, bundle)
                        self.assertEqual(conn.execute("PRAGMA foreign_key_check;").fetchall(), [])
                        self.assertEqual(
                            conn.execute("SELECT COUNT(*) FROM cases").fetchone()[0],
                            len(bundle.cases),
                        )
                        self.assertEqual(
                            conn.execute("SELECT COUNT(*) FROM ads").fetchone()[0],
                            len(bundle.ads),
                        )

                        conn.execute("DELETE FROM campaigns WHERE campaign_id = ?", (cid,))
                        conn.commit()
                        for table in WORKSPACE_TABLE_ORDER:
                            remaining = conn.execute(f'SELECT COUNT(*) FROM "{table}"').fetchone()[0]
                            self.assertEqual(
                                remaining,
                                0,
                                f"Table '{table}' still has {remaining} rows after cascading delete of {cid}.",
                            )


if __name__ == "__main__":
    unittest.main()
