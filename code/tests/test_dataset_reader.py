"""Verification tests for the deterministic read-only DatasetReader."""

from __future__ import annotations

from contextlib import closing
import csv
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
    REQUIRED_REQUEST_CSV_HEADERS,
    SOURCE_SQLITE_DATABASES,
    DatasetIntegrityError,
    DatasetReader,
    UnknownCampaignError,
)

DATASET_DIR = REPO_ROOT / "dataset"
EXPECTED_CAMPAIGN_IDS = tuple(f"campaign_{i:02d}" for i in range(1, 31))


def _create_minimal_fixture_dataset(root: Path) -> None:
    """Create a minimal valid dataset directory for negative/integrity fixture tests."""
    root.mkdir(parents=True, exist_ok=True)
    briefs_dir = root / "campaign_briefs"
    briefs_dir.mkdir(exist_ok=True)

    # Valid marketing_requests.csv
    with (root / "marketing_requests.csv").open("w", encoding="utf-8", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(REQUIRED_REQUEST_CSV_HEADERS)
        writer.writerow(
            [
                "case_1",
                "campaign_01",
                "Where should we allocate?",
                "2026-06-01",
                "2026-06-10",
                "10000",
                "cost_per_outcome",
                "purchase",
                "",
                "",
                "refund_rate",
                "<=",
                "5.0",
            ]
        )

    # Valid brief
    (briefs_dir / "acme.md").write_text(
        "# Acme Campaign\n\n"
        "- **Campaign ID** `campaign_01`\n\n"
        "## What the campaign is about\nAbout Acme.\n\n"
        "## Success criteria\nLow CPA.\n\n"
        "## Budget\n$10,000.\n",
        encoding="utf-8",
    )

    # Create minimal empty source SQLite tables matching dataset schema
    table_ddls = {
        "ads.sqlite": (
            "CREATE TABLE ads (ad_id TEXT, campaign_id TEXT, ad_copy TEXT, cta TEXT, "
            "media_path TEXT, ad_source TEXT, brand TEXT)"
        ),
        "case_scopes.sqlite": (
            "CREATE TABLE case_scopes (scope_id TEXT, case_id TEXT, country TEXT, region TEXT, "
            "audience TEXT, platform TEXT, channel TEXT, device TEXT, os TEXT, language TEXT, "
            "age_band TEXT, eligible INTEGER, max_spend_usd REAL)"
        ),
        "ad_limits.sqlite": (
            "CREATE TABLE ad_limits (limit_id TEXT, scope_id TEXT, ad_id TEXT, "
            "max_spend_usd REAL, remaining_capacity INTEGER, effective_on TEXT, "
            "reported_on TEXT, reason TEXT)"
        ),
        "delivery_report.sqlite": (
            "CREATE TABLE delivery_report (delivery_id TEXT, scope_id TEXT, ad_id TEXT, "
            "delivery_date TEXT, impressions INTEGER, clicks INTEGER, interactions INTEGER, "
            "video_starts INTEGER, spend_usd REAL)"
        ),
        "outcome_reports.sqlite": (
            "CREATE TABLE outcome_reports (report_id TEXT, delivery_id TEXT, event TEXT, "
            "stage TEXT, count INTEGER, reported_on TEXT, settles_on TEXT, "
            "measurement_definition TEXT)"
        ),
        "secondary_reports.sqlite": (
            "CREATE TABLE secondary_reports (report_id TEXT, delivery_id TEXT, metric TEXT, "
            "numerator INTEGER, denominator INTEGER, window_days INTEGER, reported_on TEXT, "
            "settles_on TEXT)"
        ),
        "ab_tests.sqlite": (
            "CREATE TABLE ab_tests (comparison_id TEXT, arm_id TEXT, delivery_id TEXT, "
            "assignment_method TEXT, changed_element TEXT, held_fixed TEXT, reported_on TEXT)"
        ),
        "video_segment_metrics.sqlite": (
            "CREATE TABLE video_segment_metrics (segment_report_id TEXT, delivery_id TEXT, "
            "segment_start_ms INTEGER, segment_end_ms INTEGER, playbacks_at_start INTEGER, "
            "playbacks_at_end INTEGER, cta_clicks INTEGER, reported_on TEXT)"
        ),
    }
    for db_name, ddl in table_ddls.items():
        with closing(sqlite3.connect(root / db_name)) as conn:
            conn.execute(ddl)
            conn.commit()


class TestDatasetReaderRealDataset(unittest.TestCase):
    """Criterion 6: Deterministic read-only preparation across all 30 real campaigns."""

    def test_list_campaign_ids_returns_30_sorted_campaigns_on_both_csvs(self) -> None:
        for filename in ("marketing_requests.csv", "sample_marketing_requests.csv"):
            with self.subTest(requests_file=filename):
                reader = DatasetReader(DATASET_DIR, requests_filename=filename)
                campaign_ids = reader.list_campaign_ids()
                self.assertEqual(len(campaign_ids), 30)
                self.assertEqual(campaign_ids, EXPECTED_CAMPAIGN_IDS)

    def test_prepare_all_30_campaigns_scored_dataset_exact_totals_and_integrity(self) -> None:
        reader = DatasetReader(DATASET_DIR, requests_filename="marketing_requests.csv")
        seen_case_ids: set[str] = set()
        seen_ad_ids: set[str] = set()
        seen_peer_scope_ids: set[str] = set()
        total_direct_scopes = 0
        total_campaign_ads = 0
        total_peer_ads = 0

        expected_sqlite_names = {filename for _, filename in SOURCE_SQLITE_DATABASES}

        for cid in reader.list_campaign_ids():
            bundle = reader.prepare_campaign(cid)
            self.assertEqual(bundle.campaign_id, cid)
            self.assertEqual(bundle.request_dataset, "marketing_requests.csv")

            # Brief checks
            self.assertEqual(bundle.brief.campaign_id, cid)
            self.assertTrue(bundle.brief.brand_slug)
            self.assertTrue(bundle.brief.title)
            self.assertTrue(bundle.brief.about_section)
            self.assertTrue(bundle.brief.success_criteria_section)
            self.assertTrue(bundle.brief.budget_section)

            # Cases checks
            self.assertGreater(len(bundle.cases), 0)
            bundle_case_ids = {c.case_id for c in bundle.cases}
            self.assertEqual(len(bundle_case_ids), len(bundle.cases))
            self.assertTrue(seen_case_ids.isdisjoint(bundle_case_ids))
            seen_case_ids.update(bundle_case_ids)
            for case in bundle.cases:
                self.assertEqual(case.campaign_id, cid)

            # Ads checks
            bundle_ad_ids = {a.ad_id for a in bundle.ads}
            self.assertTrue(seen_ad_ids.isdisjoint(bundle_ad_ids))
            seen_ad_ids.update(bundle_ad_ids)
            total_campaign_ads += sum(1 for a in bundle.ads if a.ad_source == "campaign")
            total_peer_ads += sum(1 for a in bundle.ads if a.ad_source == "peer")

            # Scopes checks (direct vs peer)
            bundle_scope_ids = {s.scope_id for s in bundle.case_scopes}
            for scope in bundle.case_scopes:
                self.assertEqual(scope.campaign_id, cid)
                if scope.scope_type == "case":
                    self.assertIn(scope.case_id, bundle_case_ids)
                    total_direct_scopes += 1
                elif scope.scope_type == "peer":
                    self.assertIsNone(scope.case_id)
                    self.assertNotIn(scope.scope_id, seen_peer_scope_ids)
                    seen_peer_scope_ids.add(scope.scope_id)
                else:
                    self.fail(f"Unexpected scope_type: {scope.scope_type!r}")

            # Referential checks inside bundle
            bundle_delivery_ids = {d.delivery_id for d in bundle.delivery_report}
            for delivery in bundle.delivery_report:
                self.assertIn(delivery.ad_id, bundle_ad_ids)
                self.assertIn(delivery.scope_id, bundle_scope_ids)
            for limit in bundle.ad_limits:
                self.assertIn(limit.scope_id, bundle_scope_ids)
                if limit.ad_id is not None:
                    self.assertIn(limit.ad_id, bundle_ad_ids)
            for outcome in bundle.outcome_reports:
                self.assertIn(outcome.delivery_id, bundle_delivery_ids)
            for sec in bundle.secondary_reports:
                self.assertIn(sec.delivery_id, bundle_delivery_ids)
            for ab in bundle.ab_tests:
                self.assertIn(ab.delivery_id, bundle_delivery_ids)
            for vseg in bundle.video_segment_metrics:
                self.assertIn(vseg.delivery_id, bundle_delivery_ids)

            # Supporting data sources provenance checks
            self.assertGreaterEqual(len(bundle.supporting_data_sources), 10)
            source_types = [s.source_type for s in bundle.supporting_data_sources]
            self.assertEqual(source_types.count("request_csv"), 1)
            self.assertEqual(source_types.count("campaign_brief"), 1)
            sqlite_sources = {
                s.source_name
                for s in bundle.supporting_data_sources
                if s.source_type == "sqlite_db"
            }
            self.assertEqual(sqlite_sources, expected_sqlite_names)
            for src in bundle.supporting_data_sources:
                self.assertEqual(src.campaign_id, cid)
                self.assertTrue(
                    src.exists_on_disk,
                    f"Supporting data source missing on disk: {src.relative_path}",
                )

        # Independent exact dataset totals
        self.assertEqual(len(seen_case_ids), 500)
        self.assertEqual(len(seen_ad_ids), 221)
        self.assertEqual(total_campaign_ads, 207)
        self.assertEqual(total_peer_ads, 14)
        self.assertEqual(len(seen_peer_scope_ids), 45)
        self.assertEqual(total_direct_scopes, 1066)

    def test_prepare_all_30_campaigns_sample_dataset_exact_totals(self) -> None:
        reader = DatasetReader(DATASET_DIR, requests_filename="sample_marketing_requests.csv")
        total_cases = 0
        total_ads = 0
        total_peer_scopes = 0

        for cid in reader.list_campaign_ids():
            bundle = reader.prepare_campaign(cid)
            self.assertEqual(bundle.request_dataset, "sample_marketing_requests.csv")
            total_cases += len(bundle.cases)
            total_ads += len(bundle.ads)
            peer_scopes = [s for s in bundle.case_scopes if s.scope_type == "peer"]
            for scope in peer_scopes:
                self.assertIsNone(scope.case_id)
            total_peer_scopes += len(peer_scopes)
            for src in bundle.supporting_data_sources:
                self.assertTrue(src.exists_on_disk)

        self.assertEqual(total_cases, 37)
        self.assertEqual(total_ads, 221)
        self.assertEqual(total_peer_scopes, 45)

    def test_carousel_media_splitting_campaigns_07_and_22(self) -> None:
        reader = DatasetReader(DATASET_DIR, requests_filename="marketing_requests.csv")

        # campaign_07 (DailyObjects): 3 carousel ads with 8 slides each, 27 assets total
        b07 = reader.prepare_campaign("campaign_07")
        self.assertEqual(b07.brief.brand_slug, "dailyobjects")
        self.assertEqual(len(b07.ad_media_assets), 27)
        slides_07: dict[str, list[int]] = {}
        for asset in b07.ad_media_assets:
            self.assertFalse(asset.media_path.startswith("dataset/"))
            self.assertTrue((DATASET_DIR / asset.media_path).is_file())
            slides_07.setdefault(asset.ad_id, []).append(asset.position)
        carousel_07 = {ad_id: pos for ad_id, pos in slides_07.items() if len(pos) > 1}
        self.assertEqual(len(carousel_07), 3)
        for ad_id, positions in carousel_07.items():
            self.assertEqual(positions, list(range(8)), f"Unexpected slide order on {ad_id}")

        # campaign_22 (CHAGEE): 3 carousel ads with 3 slides each, 14 assets total
        b22 = reader.prepare_campaign("campaign_22")
        self.assertEqual(b22.brief.brand_slug, "chagee")
        self.assertEqual(len(b22.ad_media_assets), 14)
        slides_22: dict[str, list[int]] = {}
        for asset in b22.ad_media_assets:
            self.assertFalse(asset.media_path.startswith("dataset/"))
            self.assertTrue((DATASET_DIR / asset.media_path).is_file())
            slides_22.setdefault(asset.ad_id, []).append(asset.position)
        carousel_22 = {ad_id: pos for ad_id, pos in slides_22.items() if len(pos) > 1}
        self.assertEqual(len(carousel_22), 3)
        for ad_id, positions in carousel_22.items():
            self.assertEqual(positions, [0, 1, 2], f"Unexpected slide order on {ad_id}")

    def test_text_only_campaign_13_produces_zero_media_assets(self) -> None:
        reader = DatasetReader(DATASET_DIR, requests_filename="marketing_requests.csv")
        b13 = reader.prepare_campaign("campaign_13")
        self.assertEqual(b13.brief.brand_slug, "fanout")
        self.assertEqual(len(b13.ads), 7)
        self.assertEqual(b13.ad_media_assets, ())
        media_sources = [
            s for s in b13.supporting_data_sources if s.source_type == "media_asset"
        ]
        self.assertEqual(media_sources, [])

    def test_prepare_campaign_is_strictly_deterministic(self) -> None:
        reader_a = DatasetReader(DATASET_DIR, requests_filename="marketing_requests.csv")
        reader_b = DatasetReader(DATASET_DIR, requests_filename="marketing_requests.csv")
        for cid in ("campaign_01", "campaign_07", "campaign_13", "campaign_22"):
            with self.subTest(campaign_id=cid):
                first = reader_a.prepare_campaign(cid)
                second = reader_a.prepare_campaign(cid)
                fresh = reader_b.prepare_campaign(cid)
                self.assertEqual(first, second)
                self.assertEqual(first, fresh)

    def test_unknown_campaign_id_raises_unknown_campaign_error(self) -> None:
        reader = DatasetReader(DATASET_DIR, requests_filename="marketing_requests.csv")
        with self.assertRaises(UnknownCampaignError):
            reader.get_campaign_cases("campaign_999")
        with self.assertRaises(UnknownCampaignError):
            reader.prepare_campaign("campaign_999")


class TestDatasetReaderErrorHandling(unittest.TestCase):
    """Criterion 6: DatasetIntegrityError on malformed CSVs, missing briefs, and bad paths."""

    def test_missing_request_csv_raises_dataset_integrity_error(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_dir:
            reader = DatasetReader(Path(tmp_dir), requests_filename="missing.csv")
            with self.assertRaises(DatasetIntegrityError):
                reader.list_campaign_ids()

    def test_malformed_csv_header_mismatch_raises_dataset_integrity_error(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_dir:
            root = Path(tmp_dir)
            _create_minimal_fixture_dataset(root)
            (root / "marketing_requests.csv").write_text("case_id,wrong_col\nc1,x\n", encoding="utf-8")
            reader = DatasetReader(root)
            with self.assertRaises(DatasetIntegrityError):
                reader.list_campaign_ids()

    def test_malformed_csv_row_column_count_mismatch_raises_dataset_integrity_error(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_dir:
            root = Path(tmp_dir)
            _create_minimal_fixture_dataset(root)
            with (root / "marketing_requests.csv").open("a", encoding="utf-8", newline="") as f:
                f.write("case_2,campaign_01,truncated_row\n")
            reader = DatasetReader(root)
            with self.assertRaises(DatasetIntegrityError):
                reader.list_campaign_ids()

    def test_duplicate_case_id_raises_dataset_integrity_error(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_dir:
            root = Path(tmp_dir)
            _create_minimal_fixture_dataset(root)
            with (root / "marketing_requests.csv").open("a", encoding="utf-8", newline="") as f:
                writer = csv.writer(f)
                writer.writerow(
                    [
                        "case_1",
                        "campaign_01",
                        "Duplicate",
                        "2026-06-01",
                        "2026-06-10",
                        "5000",
                        "cost_per_outcome",
                        "purchase",
                        "",
                        "",
                        "refund_rate",
                        "<=",
                        "5.0",
                    ]
                )
            reader = DatasetReader(root)
            with self.assertRaises(DatasetIntegrityError):
                reader.list_campaign_ids()

    def test_invalid_numeric_field_in_csv_raises_dataset_integrity_error(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_dir:
            root = Path(tmp_dir)
            _create_minimal_fixture_dataset(root)
            with (root / "marketing_requests.csv").open("w", encoding="utf-8", newline="") as f:
                writer = csv.writer(f)
                writer.writerow(REQUIRED_REQUEST_CSV_HEADERS)
                writer.writerow(
                    [
                        "case_1",
                        "campaign_01",
                        "Bad budget",
                        "2026-06-01",
                        "2026-06-10",
                        "not_a_number",
                        "cost_per_outcome",
                        "purchase",
                        "",
                        "",
                        "refund_rate",
                        "<=",
                        "5.0",
                    ]
                )
            reader = DatasetReader(root)
            with self.assertRaises(DatasetIntegrityError):
                reader.list_campaign_ids()

    def test_missing_brief_for_campaign_raises_dataset_integrity_error(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_dir:
            root = Path(tmp_dir)
            _create_minimal_fixture_dataset(root)
            (root / "campaign_briefs" / "acme.md").unlink()
            reader = DatasetReader(root)
            with self.assertRaises(DatasetIntegrityError):
                reader.prepare_campaign("campaign_01")

    def test_brief_missing_required_h2_section_raises_dataset_integrity_error(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_dir:
            root = Path(tmp_dir)
            _create_minimal_fixture_dataset(root)
            (root / "campaign_briefs" / "acme.md").write_text(
                "# Acme\n- **Campaign ID** `campaign_01`\n## What the campaign is about\nOnly about.\n",
                encoding="utf-8",
            )
            reader = DatasetReader(root)
            with self.assertRaises(DatasetIntegrityError):
                reader.prepare_campaign("campaign_01")

    def test_missing_source_sqlite_db_raises_dataset_integrity_error(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_dir:
            root = Path(tmp_dir)
            _create_minimal_fixture_dataset(root)
            (root / "ads.sqlite").unlink()
            reader = DatasetReader(root)
            with self.assertRaises(DatasetIntegrityError):
                reader.prepare_campaign("campaign_01")

    def test_unsafe_media_path_traversal_raises_dataset_integrity_error(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_dir:
            root = Path(tmp_dir)
            _create_minimal_fixture_dataset(root)
            with closing(sqlite3.connect(root / "ads.sqlite")) as conn:
                conn.execute(
                    "INSERT INTO ads VALUES (?, ?, ?, ?, ?, ?, ?)",
                    ("ad_1", "campaign_01", "copy", "cta", "../escape.png", "campaign", "Acme"),
                )
                conn.commit()
            reader = DatasetReader(root)
            with self.assertRaises(DatasetIntegrityError):
                reader.prepare_campaign("campaign_01")


if __name__ == "__main__":
    unittest.main()
