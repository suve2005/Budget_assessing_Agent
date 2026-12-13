"""Read-only deterministic reader for preparing single-campaign data bundles."""

from __future__ import annotations

from collections.abc import Iterable, Sequence
from contextlib import closing
import csv
from pathlib import Path, PurePosixPath
import re
import sqlite3

from .models import (
    AbTestRecord,
    AdLimitRecord,
    AdMediaAsset,
    AdRecord,
    CampaignBrief,
    CampaignDataBundle,
    CaseRequest,
    CaseScopeRecord,
    DatasetIntegrityError,
    DeliveryRecord,
    OutcomeReportRecord,
    SecondaryReportRecord,
    SupportingDataSource,
    UnknownCampaignError,
    VideoSegmentMetricRecord,
)

REQUIRED_REQUEST_CSV_HEADERS: tuple[str, ...] = (
    "case_id",
    "campaign_id",
    "question",
    "as_of",
    "decision_deadline",
    "budget_usd",
    "objective",
    "success_event",
    "outcome_value_usd",
    "incentive_cost_usd",
    "secondary_metric",
    "secondary_operator",
    "secondary_limit_pct",
)

SOURCE_SQLITE_DATABASES: tuple[tuple[str, str], ...] = (
    ("ads", "ads.sqlite"),
    ("case_scopes", "case_scopes.sqlite"),
    ("ad_limits", "ad_limits.sqlite"),
    ("delivery_report", "delivery_report.sqlite"),
    ("outcome_reports", "outcome_reports.sqlite"),
    ("secondary_reports", "secondary_reports.sqlite"),
    ("ab_tests", "ab_tests.sqlite"),
    ("video_segment_metrics", "video_segment_metrics.sqlite"),
)

_IMAGE_EXTENSIONS: frozenset[str] = frozenset({".jpg", ".jpeg", ".png", ".webp"})
_VIDEO_EXTENSIONS: frozenset[str] = frozenset({".mp4", ".mov", ".webm"})
_NATURAL_SPLIT_RE = re.compile(r"(\d+)")
_BRIEF_CAMPAIGN_ID_RE = re.compile(r"(?m)^-\s+\*\*Campaign ID\*\*\s+`([^`]+)`\s*$")
_BRIEF_TITLE_RE = re.compile(r"(?m)^#\s+(.+?)\s*$")
_BRIEF_H2_RE = re.compile(r"(?m)^##\s+(.+?)\s*$")
_SQL_IN_CHUNK_SIZE: int = 500


def _natural_sort_key(value: str) -> tuple[tuple[int, int | str], ...]:
    """Return a deterministic natural sort key (e.g. case_2 < case_10)."""
    parts: list[tuple[int, int | str]] = []
    for token in _NATURAL_SPLIT_RE.split(value):
        if not token:
            continue
        if token.isdigit():
            parts.append((0, int(token)))
        else:
            parts.append((1, token))
    return tuple(parts)


def _chunked(items: Sequence[str], size: int = _SQL_IN_CHUNK_SIZE) -> Iterable[Sequence[str]]:
    """Yield slices of ``items`` bounded by ``size`` for safe SQLite IN clauses."""
    for start in range(0, len(items), size):
        yield items[start : start + size]


def _parse_required_float(raw: str | None, *, field_name: str, case_id: str) -> float:
    if raw is None or raw.strip() == "":
        raise DatasetIntegrityError(
            f"Missing required numeric field '{field_name}' for case '{case_id}'."
        )
    try:
        return float(raw.strip())
    except ValueError as exc:
        raise DatasetIntegrityError(
            f"Invalid float value {raw!r} for field '{field_name}' in case '{case_id}'."
        ) from exc


def _parse_optional_float(raw: str | None, *, field_name: str, case_id: str) -> float | None:
    if raw is None or raw.strip() == "":
        return None
    try:
        return float(raw.strip())
    except ValueError as exc:
        raise DatasetIntegrityError(
            f"Invalid float value {raw!r} for field '{field_name}' in case '{case_id}'."
        ) from exc


def _normalize_media_path(raw_line: str, *, ad_id: str) -> str:
    """Normalize a single media path line to a POSIX path relative to ``dataset/``."""
    cleaned = raw_line.strip().replace("\\", "/")
    if not cleaned:
        raise DatasetIntegrityError(f"Empty media path entry encountered for ad '{ad_id}'.")
    posix = PurePosixPath(cleaned)
    if posix.is_absolute() or ".." in posix.parts:
        raise DatasetIntegrityError(
            f"Unsafe media path {raw_line!r} for ad '{ad_id}'."
        )
    parts = [part for part in posix.parts if part not in ("", ".")]
    if parts and parts[0] == "dataset":
        parts = parts[1:]
    if not parts:
        raise DatasetIntegrityError(
            f"Normalized media path is empty for ad '{ad_id}' from {raw_line!r}."
        )
    return PurePosixPath(*parts).as_posix()


def _classify_media_type(file_ext: str) -> str:
    ext = file_ext.lower()
    if ext in _IMAGE_EXTENSIONS:
        return "image"
    if ext in _VIDEO_EXTENSIONS:
        return "video"
    return "other"


def _parse_brief_markdown(
    *,
    campaign_id: str,
    brief_file: Path,
    brief_rel_path: str,
    markdown: str,
) -> CampaignBrief:
    """Extract title and required H2 sections from a campaign brief markdown file."""
    title_match = _BRIEF_TITLE_RE.search(markdown)
    if title_match is None:
        raise DatasetIntegrityError(
            f"Campaign brief '{brief_rel_path}' is missing a top-level '# <title>' heading."
        )
    title = title_match.group(1).strip()

    h2_matches = list(_BRIEF_H2_RE.finditer(markdown))
    sections: dict[str, str] = {}
    for idx, match in enumerate(h2_matches):
        heading = match.group(1).strip().lower()
        body_start = match.end()
        body_end = h2_matches[idx + 1].start() if idx + 1 < len(h2_matches) else len(markdown)
        sections[heading] = markdown[body_start:body_end].strip()

    required_sections = {
        "what the campaign is about": "about_section",
        "success criteria": "success_criteria_section",
        "budget": "budget_section",
    }
    missing = [heading for heading in required_sections if heading not in sections]
    if missing:
        raise DatasetIntegrityError(
            f"Campaign brief '{brief_rel_path}' is missing required H2 sections: {missing}"
        )

    return CampaignBrief(
        campaign_id=campaign_id,
        brand_slug=brief_file.stem,
        title=title,
        brief_path=brief_rel_path,
        brief_markdown=markdown,
        about_section=sections["what the campaign is about"],
        success_criteria_section=sections["success criteria"],
        budget_section=sections["budget"],
    )


class DatasetReader:
    """Strictly read-only reader for the original dataset CSVs, briefs, SQLite DBs, and media."""

    def __init__(
        self,
        dataset_dir: Path | str,
        requests_filename: str = "marketing_requests.csv",
    ) -> None:
        self.dataset_dir: Path = Path(dataset_dir)
        self.requests_filename: str = requests_filename
        self._cases_by_campaign: dict[str, tuple[CaseRequest, ...]] | None = None
        self._briefs_by_campaign: dict[str, CampaignBrief] | None = None

    def _open_readonly_sqlite(self, db_filename: str) -> sqlite3.Connection:
        """Open a read-only source SQLite connection with foreign keys enabled and verified."""
        db_path = self.dataset_dir / db_filename
        if not db_path.is_file():
            raise DatasetIntegrityError(f"Required source SQLite database not found: {db_path}")
        try:
            uri = f"{db_path.resolve().as_uri()}?mode=ro"
            conn = sqlite3.connect(uri, uri=True)
        except sqlite3.Error as exc:
            raise DatasetIntegrityError(
                f"Failed to open read-only SQLite database '{db_path}': {exc}"
            ) from exc

        try:
            conn.row_factory = sqlite3.Row
            conn.execute("PRAGMA foreign_keys = ON;")
            fk_row = conn.execute("PRAGMA foreign_keys;").fetchone()
            if fk_row is None or fk_row[0] != 1:
                observed = None if fk_row is None else fk_row[0]
                raise DatasetIntegrityError(
                    f"Failed to verify PRAGMA foreign_keys = ON for source SQLite "
                    f"database '{db_path}': observed {observed!r}."
                )
        except sqlite3.Error as exc:
            conn.close()
            raise DatasetIntegrityError(
                f"Failed to configure read-only SQLite database '{db_path}': {exc}"
            ) from exc
        except Exception:
            conn.close()
            raise

        return conn

    def _query_in_chunks(
        self,
        db_filename: str,
        select_prefix: str,
        column_name: str,
        values: Sequence[str],
    ) -> list[sqlite3.Row]:
        if not values:
            return []
        results: list[sqlite3.Row] = []
        with closing(self._open_readonly_sqlite(db_filename)) as conn:
            for chunk in _chunked(values):
                placeholders = ", ".join("?" for _ in chunk)
                sql = f"{select_prefix} WHERE {column_name} IN ({placeholders})"
                results.extend(conn.execute(sql, tuple(chunk)).fetchall())
        return results

    def _load_cases_index(self) -> dict[str, tuple[CaseRequest, ...]]:
        if self._cases_by_campaign is not None:
            return self._cases_by_campaign

        csv_path = self.dataset_dir / self.requests_filename
        if not csv_path.is_file():
            raise DatasetIntegrityError(f"Request CSV file not found: {csv_path}")

        grouped: dict[str, list[CaseRequest]] = {}
        seen_case_ids: set[str] = set()

        with csv_path.open("r", encoding="utf-8", newline="") as handle:
            reader = csv.DictReader(handle)
            if reader.fieldnames is None:
                raise DatasetIntegrityError(f"Request CSV '{csv_path}' is empty.")
            if tuple(reader.fieldnames) != REQUIRED_REQUEST_CSV_HEADERS:
                raise DatasetIntegrityError(
                    f"Request CSV '{csv_path}' header mismatch. "
                    f"Expected {REQUIRED_REQUEST_CSV_HEADERS!r}, "
                    f"got {tuple(reader.fieldnames)!r}."
                )

            for row_num, row in enumerate(reader, start=2):
                if None in row or any(v is None for v in row.values()):
                    raise DatasetIntegrityError(
                        f"Malformed CSV row {row_num} in '{csv_path}': column count mismatch."
                    )
                case_id = row["case_id"].strip()
                campaign_id = row["campaign_id"].strip()
                if not case_id or not campaign_id:
                    raise DatasetIntegrityError(
                        f"Row {row_num} in '{csv_path}' is missing case_id or campaign_id."
                    )
                if case_id in seen_case_ids:
                    raise DatasetIntegrityError(
                        f"Duplicate case_id '{case_id}' found in '{csv_path}'."
                    )
                seen_case_ids.add(case_id)

                case = CaseRequest(
                    case_id=case_id,
                    campaign_id=campaign_id,
                    question=row["question"],
                    as_of=row["as_of"].strip(),
                    decision_deadline=row["decision_deadline"].strip(),
                    budget_usd=_parse_required_float(
                        row["budget_usd"], field_name="budget_usd", case_id=case_id
                    ),
                    objective=row["objective"].strip(),
                    success_event=row["success_event"].strip(),
                    outcome_value_usd=_parse_optional_float(
                        row["outcome_value_usd"],
                        field_name="outcome_value_usd",
                        case_id=case_id,
                    ),
                    incentive_cost_usd=_parse_optional_float(
                        row["incentive_cost_usd"],
                        field_name="incentive_cost_usd",
                        case_id=case_id,
                    ),
                    secondary_metric=row["secondary_metric"].strip(),
                    secondary_operator=row["secondary_operator"].strip(),
                    secondary_limit_pct=_parse_required_float(
                        row["secondary_limit_pct"],
                        field_name="secondary_limit_pct",
                        case_id=case_id,
                    ),
                )
                grouped.setdefault(campaign_id, []).append(case)

        self._cases_by_campaign = {
            cid: tuple(sorted(case_list, key=lambda c: _natural_sort_key(c.case_id)))
            for cid, case_list in grouped.items()
        }
        return self._cases_by_campaign

    def _load_briefs_index(self) -> dict[str, CampaignBrief]:
        if self._briefs_by_campaign is not None:
            return self._briefs_by_campaign

        briefs_dir = self.dataset_dir / "campaign_briefs"
        if not briefs_dir.is_dir():
            raise DatasetIntegrityError(f"Campaign briefs directory not found: {briefs_dir}")

        index: dict[str, CampaignBrief] = {}
        for brief_file in sorted(briefs_dir.glob("*.md")):
            markdown = brief_file.read_text(encoding="utf-8")
            matches = _BRIEF_CAMPAIGN_ID_RE.findall(markdown)
            rel_path = f"campaign_briefs/{brief_file.name}"
            if len(matches) != 1:
                raise DatasetIntegrityError(
                    f"Campaign brief '{rel_path}' must declare exactly one "
                    f"'- **Campaign ID** `<id>`' line; found {len(matches)}."
                )
            campaign_id = matches[0].strip()
            if campaign_id in index:
                raise DatasetIntegrityError(
                    f"Multiple campaign briefs match campaign_id '{campaign_id}': "
                    f"'{index[campaign_id].brief_path}' and '{rel_path}'."
                )
            index[campaign_id] = _parse_brief_markdown(
                campaign_id=campaign_id,
                brief_file=brief_file,
                brief_rel_path=rel_path,
                markdown=markdown,
            )

        self._briefs_by_campaign = index
        return self._briefs_by_campaign

    def list_campaign_ids(self) -> tuple[str, ...]:
        """Return naturally sorted unique campaign IDs from the configured request CSV."""
        cases_index = self._load_cases_index()
        return tuple(sorted(cases_index.keys(), key=_natural_sort_key))

    def get_campaign_cases(self, campaign_id: str) -> tuple[CaseRequest, ...]:
        """Return naturally sorted cases for ``campaign_id`` or raise ``UnknownCampaignError``."""
        cases_index = self._load_cases_index()
        if campaign_id not in cases_index:
            raise UnknownCampaignError(
                f"Campaign '{campaign_id}' not found in '{self.requests_filename}'."
            )
        return cases_index[campaign_id]

    def get_campaign_brief(self, campaign_id: str) -> CampaignBrief:
        """Return the parsed markdown brief matching ``campaign_id``."""
        briefs_index = self._load_briefs_index()
        if campaign_id not in briefs_index:
            raise DatasetIntegrityError(
                f"No campaign brief matched campaign_id '{campaign_id}' in "
                f"'{self.dataset_dir / 'campaign_briefs'}'."
            )
        return briefs_index[campaign_id]

    def prepare_campaign(self, campaign_id: str) -> CampaignDataBundle:
        """Deterministically gather and validate all data for a single campaign in memory."""
        cases = self.get_campaign_cases(campaign_id)
        brief = self.get_campaign_brief(campaign_id)

        # 1. Load ads (both campaign and peer) for this campaign_id
        with closing(self._open_readonly_sqlite("ads.sqlite")) as conn:
            ad_rows = conn.execute(
                "SELECT ad_id, campaign_id, ad_copy, cta, media_path, ad_source, brand "
                "FROM ads WHERE campaign_id = ?",
                (campaign_id,),
            ).fetchall()

        ads = tuple(
            sorted(
                (
                    AdRecord(
                        ad_id=str(row["ad_id"]),
                        campaign_id=str(row["campaign_id"]),
                        ad_copy=row["ad_copy"],
                        cta=row["cta"],
                        media_path=(
                            str(row["media_path"])
                            if row["media_path"] is not None and str(row["media_path"]).strip() != ""
                            else None
                        ),
                        ad_source=str(row["ad_source"]),
                        brand=row["brand"],
                    )
                    for row in ad_rows
                ),
                key=lambda r: _natural_sort_key(r.ad_id),
            )
        )
        loaded_ad_ids = {ad.ad_id for ad in ads}
        peer_ad_ids = [ad.ad_id for ad in ads if ad.ad_source == "peer"]
        campaign_ad_count = sum(1 for ad in ads if ad.ad_source == "campaign")
        peer_ad_count = len(peer_ad_ids)

        # 2. Parse ad media assets (splitting multi-line carousel paths deterministically)
        media_assets_list: list[AdMediaAsset] = []
        for ad in ads:
            if not ad.media_path:
                continue
            seen_paths_for_ad: set[str] = set()
            position = 0
            for raw_line in ad.media_path.splitlines():
                stripped = raw_line.strip()
                if not stripped:
                    continue
                norm_path = _normalize_media_path(stripped, ad_id=ad.ad_id)
                if norm_path in seen_paths_for_ad:
                    raise DatasetIntegrityError(
                        f"Duplicate media path '{norm_path}' listed on ad '{ad.ad_id}'."
                    )
                seen_paths_for_ad.add(norm_path)
                file_ext = PurePosixPath(norm_path).suffix.lower()
                media_assets_list.append(
                    AdMediaAsset(
                        ad_id=ad.ad_id,
                        position=position,
                        media_path=norm_path,
                        media_type=_classify_media_type(file_ext),
                        file_ext=file_ext,
                    )
                )
                position += 1

        ad_media_assets = tuple(
            sorted(
                media_assets_list,
                key=lambda r: (_natural_sort_key(r.ad_id), r.position),
            )
        )

        # 3. Direct case scopes
        case_ids = [case.case_id for case in cases]
        direct_scope_rows = self._query_in_chunks(
            "case_scopes.sqlite",
            (
                "SELECT scope_id, case_id, country, region, audience, platform, channel, "
                "device, os, language, age_band, eligible, max_spend_usd FROM case_scopes"
            ),
            "case_id",
            case_ids,
        )
        direct_scopes = [
            CaseScopeRecord(
                scope_id=str(row["scope_id"]),
                campaign_id=campaign_id,
                case_id=str(row["case_id"]) if row["case_id"] is not None else None,
                scope_type="case",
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
            for row in direct_scope_rows
        ]
        direct_scope_ids = {scope.scope_id for scope in direct_scopes}

        # 4. Direct deliveries and peer deliveries (unioned and deduplicated by delivery_id)
        delivery_select = (
            "SELECT delivery_id, scope_id, ad_id, delivery_date, impressions, clicks, "
            "interactions, video_starts, spend_usd FROM delivery_report"
        )
        direct_delivery_rows = self._query_in_chunks(
            "delivery_report.sqlite",
            delivery_select,
            "scope_id",
            sorted(direct_scope_ids, key=_natural_sort_key),
        )
        peer_delivery_rows = self._query_in_chunks(
            "delivery_report.sqlite",
            delivery_select,
            "ad_id",
            peer_ad_ids,
        )

        direct_delivery_ids = {str(row["delivery_id"]) for row in direct_delivery_rows}
        deliveries_by_id: dict[str, DeliveryRecord] = {}
        peer_candidate_scope_ids: set[str] = set()

        for row in (*direct_delivery_rows, *peer_delivery_rows):
            delivery_id = str(row["delivery_id"])
            if delivery_id in deliveries_by_id:
                continue
            scope_id = str(row["scope_id"])
            ad_id = str(row["ad_id"])
            if ad_id not in loaded_ad_ids:
                raise DatasetIntegrityError(
                    f"Delivery '{delivery_id}' for campaign '{campaign_id}' references "
                    f"ad_id '{ad_id}' which is not present in campaign ads."
                )
            if scope_id not in direct_scope_ids:
                peer_candidate_scope_ids.add(scope_id)
            deliveries_by_id[delivery_id] = DeliveryRecord(
                delivery_id=delivery_id,
                scope_id=scope_id,
                ad_id=ad_id,
                delivery_date=str(row["delivery_date"]),
                impressions=int(row["impressions"]) if row["impressions"] is not None else None,
                clicks=int(row["clicks"]) if row["clicks"] is not None else None,
                interactions=(
                    int(row["interactions"]) if row["interactions"] is not None else None
                ),
                video_starts=(
                    int(row["video_starts"]) if row["video_starts"] is not None else None
                ),
                spend_usd=float(row["spend_usd"]) if row["spend_usd"] is not None else None,
            )

        # 5. Peer scopes for peer deliveries not in direct_scope_ids
        peer_scope_rows = self._query_in_chunks(
            "case_scopes.sqlite",
            (
                "SELECT scope_id, case_id, country, region, audience, platform, channel, "
                "device, os, language, age_band, eligible, max_spend_usd FROM case_scopes"
            ),
            "scope_id",
            sorted(peer_candidate_scope_ids, key=_natural_sort_key),
        )
        found_peer_scope_ids: set[str] = set()
        peer_scopes: list[CaseScopeRecord] = []
        for row in peer_scope_rows:
            scope_id = str(row["scope_id"])
            if row["case_id"] is not None:
                raise DatasetIntegrityError(
                    f"Peer scope '{scope_id}' referenced by campaign '{campaign_id}' "
                    f"unexpectedly belongs to case_id '{row['case_id']}' (expected NULL)."
                )
            found_peer_scope_ids.add(scope_id)
            peer_scopes.append(
                CaseScopeRecord(
                    scope_id=scope_id,
                    campaign_id=campaign_id,
                    case_id=None,
                    scope_type="peer",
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
                        float(row["max_spend_usd"])
                        if row["max_spend_usd"] is not None
                        else None
                    ),
                )
            )

        missing_peer_scopes = peer_candidate_scope_ids - found_peer_scope_ids
        if missing_peer_scopes:
            raise DatasetIntegrityError(
                f"Peer delivery records for campaign '{campaign_id}' reference missing "
                f"scope_id(s): {sorted(missing_peer_scopes, key=_natural_sort_key)}"
            )

        case_scopes = tuple(
            sorted(
                (*direct_scopes, *peer_scopes),
                key=lambda r: _natural_sort_key(r.scope_id),
            )
        )
        all_scope_ids = [scope.scope_id for scope in case_scopes]

        delivery_report = tuple(
            sorted(
                deliveries_by_id.values(),
                key=lambda r: _natural_sort_key(r.delivery_id),
            )
        )
        all_delivery_ids = [delivery.delivery_id for delivery in delivery_report]
        peer_only_delivery_ids = set(all_delivery_ids) - direct_delivery_ids

        # 6. Ad limits across all campaign + peer scopes
        ad_limit_rows = self._query_in_chunks(
            "ad_limits.sqlite",
            (
                "SELECT limit_id, scope_id, ad_id, max_spend_usd, remaining_capacity, "
                "effective_on, reported_on, reason FROM ad_limits"
            ),
            "scope_id",
            all_scope_ids,
        )
        ad_limits_list: list[AdLimitRecord] = []
        for row in ad_limit_rows:
            ad_id_val = (
                str(row["ad_id"])
                if row["ad_id"] is not None and str(row["ad_id"]).strip() != ""
                else None
            )
            if ad_id_val is not None and ad_id_val not in loaded_ad_ids:
                raise DatasetIntegrityError(
                    f"Ad limit '{row['limit_id']}' for campaign '{campaign_id}' references "
                    f"ad_id '{ad_id_val}' which is not present in campaign ads."
                )
            ad_limits_list.append(
                AdLimitRecord(
                    limit_id=str(row["limit_id"]),
                    scope_id=str(row["scope_id"]),
                    ad_id=ad_id_val,
                    max_spend_usd=(
                        float(row["max_spend_usd"])
                        if row["max_spend_usd"] is not None
                        else None
                    ),
                    remaining_capacity=(
                        int(row["remaining_capacity"])
                        if row["remaining_capacity"] is not None
                        else None
                    ),
                    effective_on=row["effective_on"],
                    reported_on=row["reported_on"],
                    reason=row["reason"],
                )
            )
        ad_limits = tuple(
            sorted(ad_limits_list, key=lambda r: _natural_sort_key(r.limit_id))
        )

        # 7. Delivery-level reports (outcome_reports, secondary_reports, ab_tests, video_segment_metrics)
        outcome_rows = self._query_in_chunks(
            "outcome_reports.sqlite",
            (
                "SELECT report_id, delivery_id, event, stage, count, reported_on, "
                "settles_on, measurement_definition FROM outcome_reports"
            ),
            "delivery_id",
            all_delivery_ids,
        )
        outcome_reports = tuple(
            sorted(
                (
                    OutcomeReportRecord(
                        report_id=str(row["report_id"]),
                        delivery_id=str(row["delivery_id"]),
                        event=str(row["event"]),
                        stage=str(row["stage"]),
                        count=int(row["count"]) if row["count"] is not None else None,
                        reported_on=str(row["reported_on"]),
                        settles_on=row["settles_on"],
                        measurement_definition=row["measurement_definition"],
                    )
                    for row in outcome_rows
                ),
                key=lambda r: _natural_sort_key(r.report_id),
            )
        )

        secondary_rows = self._query_in_chunks(
            "secondary_reports.sqlite",
            (
                "SELECT report_id, delivery_id, metric, numerator, denominator, "
                "window_days, reported_on, settles_on FROM secondary_reports"
            ),
            "delivery_id",
            all_delivery_ids,
        )
        secondary_reports = tuple(
            sorted(
                (
                    SecondaryReportRecord(
                        report_id=str(row["report_id"]),
                        delivery_id=str(row["delivery_id"]),
                        metric=str(row["metric"]),
                        numerator=(
                            int(row["numerator"]) if row["numerator"] is not None else None
                        ),
                        denominator=(
                            int(row["denominator"]) if row["denominator"] is not None else None
                        ),
                        window_days=(
                            int(row["window_days"]) if row["window_days"] is not None else None
                        ),
                        reported_on=str(row["reported_on"]),
                        settles_on=row["settles_on"],
                    )
                    for row in secondary_rows
                ),
                key=lambda r: _natural_sort_key(r.report_id),
            )
        )

        ab_test_rows = self._query_in_chunks(
            "ab_tests.sqlite",
            (
                "SELECT comparison_id, arm_id, delivery_id, assignment_method, "
                "changed_element, held_fixed, reported_on FROM ab_tests"
            ),
            "delivery_id",
            all_delivery_ids,
        )
        ab_tests = tuple(
            sorted(
                (
                    AbTestRecord(
                        comparison_id=str(row["comparison_id"]),
                        arm_id=str(row["arm_id"]),
                        delivery_id=str(row["delivery_id"]),
                        assignment_method=row["assignment_method"],
                        changed_element=row["changed_element"],
                        held_fixed=row["held_fixed"],
                        reported_on=str(row["reported_on"]),
                    )
                    for row in ab_test_rows
                ),
                key=lambda r: (
                    _natural_sort_key(r.comparison_id),
                    _natural_sort_key(r.arm_id),
                    _natural_sort_key(r.delivery_id),
                ),
            )
        )

        video_rows = self._query_in_chunks(
            "video_segment_metrics.sqlite",
            (
                "SELECT segment_report_id, delivery_id, segment_start_ms, segment_end_ms, "
                "playbacks_at_start, playbacks_at_end, cta_clicks, reported_on "
                "FROM video_segment_metrics"
            ),
            "delivery_id",
            all_delivery_ids,
        )
        video_segment_metrics = tuple(
            sorted(
                (
                    VideoSegmentMetricRecord(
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
                            int(row["playbacks_at_end"])
                            if row["playbacks_at_end"] is not None
                            else None
                        ),
                        cta_clicks=(
                            int(row["cta_clicks"]) if row["cta_clicks"] is not None else None
                        ),
                        reported_on=str(row["reported_on"]),
                    )
                    for row in video_rows
                ),
                key=lambda r: _natural_sort_key(r.segment_report_id),
            )
        )

        # 8. Build supporting_data_sources provenance catalog
        supporting_data_sources = self._build_supporting_data_sources(
            campaign_id=campaign_id,
            brief=brief,
            cases_count=len(cases),
            ads_count=len(ads),
            campaign_ad_count=campaign_ad_count,
            peer_ad_count=peer_ad_count,
            direct_scope_count=len(direct_scopes),
            peer_scope_count=len(peer_scopes),
            direct_scope_ids=direct_scope_ids,
            ad_limits=ad_limits,
            delivery_report=delivery_report,
            direct_delivery_ids=direct_delivery_ids,
            peer_only_delivery_ids=peer_only_delivery_ids,
            outcome_reports=outcome_reports,
            secondary_reports=secondary_reports,
            ab_tests=ab_tests,
            video_segment_metrics=video_segment_metrics,
            ad_media_assets=ad_media_assets,
        )

        return CampaignDataBundle(
            campaign_id=campaign_id,
            request_dataset=self.requests_filename,
            brief=brief,
            cases=cases,
            ads=ads,
            ad_media_assets=ad_media_assets,
            case_scopes=case_scopes,
            ad_limits=ad_limits,
            delivery_report=delivery_report,
            outcome_reports=outcome_reports,
            secondary_reports=secondary_reports,
            ab_tests=ab_tests,
            video_segment_metrics=video_segment_metrics,
            supporting_data_sources=supporting_data_sources,
        )

    def _build_supporting_data_sources(
        self,
        *,
        campaign_id: str,
        brief: CampaignBrief,
        cases_count: int,
        ads_count: int,
        campaign_ad_count: int,
        peer_ad_count: int,
        direct_scope_count: int,
        peer_scope_count: int,
        direct_scope_ids: set[str],
        ad_limits: tuple[AdLimitRecord, ...],
        delivery_report: tuple[DeliveryRecord, ...],
        direct_delivery_ids: set[str],
        peer_only_delivery_ids: set[str],
        outcome_reports: tuple[OutcomeReportRecord, ...],
        secondary_reports: tuple[SecondaryReportRecord, ...],
        ab_tests: tuple[AbTestRecord, ...],
        video_segment_metrics: tuple[VideoSegmentMetricRecord, ...],
        ad_media_assets: tuple[AdMediaAsset, ...],
    ) -> tuple[SupportingDataSource, ...]:
        sources: list[SupportingDataSource] = []

        # Request CSV
        csv_rel = self.requests_filename
        sources.append(
            SupportingDataSource(
                source_key=f"{campaign_id}:request_csv:{csv_rel}",
                campaign_id=campaign_id,
                source_type="request_csv",
                source_name=PurePosixPath(csv_rel).name,
                relative_path=csv_rel,
                exists_on_disk=(self.dataset_dir / csv_rel).is_file(),
                record_count=cases_count,
                notes=f"cases={cases_count}",
            )
        )

        # Matched campaign brief
        sources.append(
            SupportingDataSource(
                source_key=f"{campaign_id}:campaign_brief:{brief.brand_slug}",
                campaign_id=campaign_id,
                source_type="campaign_brief",
                source_name=PurePosixPath(brief.brief_path).name,
                relative_path=brief.brief_path,
                exists_on_disk=(self.dataset_dir / brief.brief_path).is_file(),
                record_count=1,
                notes=f"brand_slug={brief.brand_slug}; title={brief.title}",
            )
        )

        # All 8 source SQLite databases with direct/peer breakdown
        direct_limits = sum(1 for r in ad_limits if r.scope_id in direct_scope_ids)
        peer_limits = len(ad_limits) - direct_limits

        direct_outcomes = sum(1 for r in outcome_reports if r.delivery_id in direct_delivery_ids)
        peer_outcomes = sum(1 for r in outcome_reports if r.delivery_id in peer_only_delivery_ids)

        direct_secondary = sum(
            1 for r in secondary_reports if r.delivery_id in direct_delivery_ids
        )
        peer_secondary = sum(
            1 for r in secondary_reports if r.delivery_id in peer_only_delivery_ids
        )

        direct_ab = sum(1 for r in ab_tests if r.delivery_id in direct_delivery_ids)
        peer_ab = sum(1 for r in ab_tests if r.delivery_id in peer_only_delivery_ids)

        direct_video = sum(
            1 for r in video_segment_metrics if r.delivery_id in direct_delivery_ids
        )
        peer_video = sum(
            1 for r in video_segment_metrics if r.delivery_id in peer_only_delivery_ids
        )

        sqlite_entries: tuple[tuple[str, str, int, str], ...] = (
            (
                "ads",
                "ads.sqlite",
                ads_count,
                f"direct_campaign_ads={campaign_ad_count}; peer_ads={peer_ad_count}",
            ),
            (
                "case_scopes",
                "case_scopes.sqlite",
                direct_scope_count + peer_scope_count,
                f"direct_case_scopes={direct_scope_count}; peer_scopes={peer_scope_count}",
            ),
            (
                "ad_limits",
                "ad_limits.sqlite",
                len(ad_limits),
                f"direct_scope_limits={direct_limits}; peer_scope_limits={peer_limits}",
            ),
            (
                "delivery_report",
                "delivery_report.sqlite",
                len(delivery_report),
                f"direct_deliveries={len(direct_delivery_ids)}; peer_deliveries={len(peer_only_delivery_ids)}",
            ),
            (
                "outcome_reports",
                "outcome_reports.sqlite",
                len(outcome_reports),
                f"direct_delivery_reports={direct_outcomes}; peer_delivery_reports={peer_outcomes}",
            ),
            (
                "secondary_reports",
                "secondary_reports.sqlite",
                len(secondary_reports),
                f"direct_delivery_reports={direct_secondary}; peer_delivery_reports={peer_secondary}",
            ),
            (
                "ab_tests",
                "ab_tests.sqlite",
                len(ab_tests),
                f"direct_delivery_rows={direct_ab}; peer_delivery_rows={peer_ab}",
            ),
            (
                "video_segment_metrics",
                "video_segment_metrics.sqlite",
                len(video_segment_metrics),
                f"direct_delivery_rows={direct_video}; peer_delivery_rows={peer_video}",
            ),
        )
        for db_key, db_filename, rec_count, note in sqlite_entries:
            sources.append(
                SupportingDataSource(
                    source_key=f"{campaign_id}:sqlite_db:{db_key}",
                    campaign_id=campaign_id,
                    source_type="sqlite_db",
                    source_name=db_filename,
                    relative_path=db_filename,
                    exists_on_disk=(self.dataset_dir / db_filename).is_file(),
                    record_count=rec_count,
                    notes=note,
                )
            )

        # Unique resolved media assets
        media_refs: dict[str, tuple[str, str, list[str]]] = {}
        for asset in ad_media_assets:
            entry = media_refs.get(asset.media_path)
            if entry is None:
                media_refs[asset.media_path] = (asset.media_type, asset.file_ext, [asset.ad_id])
            else:
                if asset.ad_id not in entry[2]:
                    entry[2].append(asset.ad_id)

        for media_path in sorted(media_refs.keys(), key=_natural_sort_key):
            media_type, file_ext, referencing_ads = media_refs[media_path]
            sorted_ad_ids = sorted(referencing_ads, key=_natural_sort_key)
            sources.append(
                SupportingDataSource(
                    source_key=f"{campaign_id}:media_asset:{media_path}",
                    campaign_id=campaign_id,
                    source_type="media_asset",
                    source_name=PurePosixPath(media_path).name,
                    relative_path=media_path,
                    exists_on_disk=(self.dataset_dir / media_path).is_file(),
                    record_count=len(sorted_ad_ids),
                    notes=(
                        f"media_type={media_type}; file_ext={file_ext}; "
                        f"ad_ids={','.join(sorted_ad_ids)}"
                    ),
                )
            )

        return tuple(sources)


__all__ = [
    "REQUIRED_REQUEST_CSV_HEADERS",
    "SOURCE_SQLITE_DATABASES",
    "DatasetReader",
]
