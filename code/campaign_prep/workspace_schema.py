"""SQLite schema definition and initialization for the Current Campaign Workspace."""

from __future__ import annotations

from contextlib import closing
from pathlib import Path
import sqlite3

from .models import WorkspaceSchemaError, WorkspaceSchemaReport

SCHEMA_VERSION: int = 1
DEFAULT_WORKSPACE_DB_PATH: Path = Path("workspace") / "current_campaign.sqlite"

WORKSPACE_TABLE_ORDER: tuple[str, ...] = (
    "campaigns",
    "supporting_data_sources",
    "cases",
    "ads",
    "ad_media_assets",
    "case_scopes",
    "ad_limits",
    "delivery_report",
    "outcome_reports",
    "secondary_reports",
    "ab_tests",
    "video_segment_metrics",
)

EXPECTED_WORKSPACE_INDEXES: tuple[str, ...] = (
    "idx_supporting_sources_campaign",
    "idx_cases_campaign_asof",
    "idx_ads_campaign_source",
    "idx_ad_media_assets_type",
    "idx_case_scopes_case_eligible",
    "idx_case_scopes_campaign_type",
    "idx_ad_limits_scope_ad",
    "idx_ad_limits_ad",
    "idx_delivery_report_scope_ad",
    "idx_delivery_report_ad",
    "idx_outcome_reports_delivery_stage",
    "idx_secondary_reports_delivery_metric",
    "idx_ab_tests_delivery",
    "idx_ab_tests_comparison_reported",
    "idx_video_segment_metrics_delivery",
)

_TABLE_DDL_STATEMENTS: tuple[str, ...] = (
    # Level 0: Campaign root entity
    """
    CREATE TABLE IF NOT EXISTS campaigns (
        campaign_id TEXT PRIMARY KEY NOT NULL,
        brand_slug TEXT NOT NULL,
        title TEXT NOT NULL,
        brief_path TEXT NOT NULL,
        brief_markdown TEXT NOT NULL,
        about_section TEXT NOT NULL,
        success_criteria_section TEXT NOT NULL,
        budget_section TEXT NOT NULL,
        request_dataset TEXT NOT NULL,
        loaded_at TEXT NOT NULL
    )
    """,
    # Level 1: Campaign children
    """
    CREATE TABLE IF NOT EXISTS supporting_data_sources (
        source_key TEXT PRIMARY KEY NOT NULL,
        campaign_id TEXT NOT NULL
            REFERENCES campaigns(campaign_id) ON DELETE CASCADE,
        source_type TEXT NOT NULL
            CHECK (source_type IN ('request_csv', 'campaign_brief', 'sqlite_db', 'media_asset')),
        source_name TEXT NOT NULL,
        relative_path TEXT NOT NULL,
        exists_on_disk INTEGER NOT NULL CHECK (exists_on_disk IN (0, 1)),
        record_count INTEGER CHECK (record_count >= 0),
        notes TEXT
    )
    """,
    """
    CREATE TABLE IF NOT EXISTS cases (
        case_id TEXT PRIMARY KEY NOT NULL,
        campaign_id TEXT NOT NULL
            REFERENCES campaigns(campaign_id) ON DELETE CASCADE,
        question TEXT NOT NULL,
        as_of TEXT NOT NULL
            CHECK (as_of GLOB '[0-9][0-9][0-9][0-9]-[0-9][0-9]-[0-9][0-9]'),
        decision_deadline TEXT NOT NULL
            CHECK (decision_deadline GLOB '[0-9][0-9][0-9][0-9]-[0-9][0-9]-[0-9][0-9]'),
        budget_usd REAL NOT NULL CHECK (budget_usd >= 0),
        objective TEXT NOT NULL
            CHECK (objective IN ('cost_per_outcome', 'max_confirmed_outcomes', 'net_value')),
        success_event TEXT NOT NULL,
        outcome_value_usd REAL CHECK (outcome_value_usd >= 0),
        incentive_cost_usd REAL CHECK (incentive_cost_usd >= 0),
        secondary_metric TEXT NOT NULL,
        secondary_operator TEXT NOT NULL CHECK (secondary_operator IN ('<=', '>=')),
        secondary_limit_pct REAL NOT NULL
            CHECK (secondary_limit_pct >= 0 AND secondary_limit_pct <= 100),
        CHECK (decision_deadline >= as_of)
    )
    """,
    """
    CREATE TABLE IF NOT EXISTS ads (
        ad_id TEXT PRIMARY KEY NOT NULL,
        campaign_id TEXT NOT NULL
            REFERENCES campaigns(campaign_id) ON DELETE CASCADE,
        ad_copy TEXT,
        cta TEXT,
        media_path TEXT,
        ad_source TEXT NOT NULL CHECK (ad_source IN ('campaign', 'peer')),
        brand TEXT
    )
    """,
    # Level 2: Media assets and targeting scopes
    """
    CREATE TABLE IF NOT EXISTS ad_media_assets (
        ad_id TEXT NOT NULL
            REFERENCES ads(ad_id) ON DELETE CASCADE,
        position INTEGER NOT NULL CHECK (position >= 0),
        media_path TEXT NOT NULL,
        media_type TEXT NOT NULL CHECK (media_type IN ('image', 'video', 'other')),
        file_ext TEXT NOT NULL,
        PRIMARY KEY (ad_id, position),
        UNIQUE (ad_id, media_path)
    )
    """,
    """
    CREATE TABLE IF NOT EXISTS case_scopes (
        scope_id TEXT PRIMARY KEY NOT NULL,
        campaign_id TEXT NOT NULL
            REFERENCES campaigns(campaign_id) ON DELETE CASCADE,
        case_id TEXT
            REFERENCES cases(case_id) ON DELETE CASCADE,
        scope_type TEXT NOT NULL CHECK (scope_type IN ('case', 'peer')),
        country TEXT,
        region TEXT,
        audience TEXT,
        platform TEXT,
        channel TEXT,
        device TEXT,
        os TEXT,
        language TEXT,
        age_band TEXT,
        eligible INTEGER CHECK (eligible IN (0, 1)),
        max_spend_usd REAL CHECK (max_spend_usd >= 0),
        CHECK (
            (scope_type = 'case' AND case_id IS NOT NULL)
            OR (scope_type = 'peer' AND case_id IS NULL)
        )
    )
    """,
    # Level 3: Ad limits and historical delivery records
    """
    CREATE TABLE IF NOT EXISTS ad_limits (
        limit_id TEXT PRIMARY KEY NOT NULL,
        scope_id TEXT NOT NULL
            REFERENCES case_scopes(scope_id) ON DELETE CASCADE,
        ad_id TEXT
            REFERENCES ads(ad_id) ON DELETE CASCADE,
        max_spend_usd REAL CHECK (max_spend_usd >= 0),
        remaining_capacity INTEGER CHECK (remaining_capacity >= 0),
        effective_on TEXT
            CHECK (effective_on IS NULL OR effective_on GLOB '[0-9][0-9][0-9][0-9]-[0-9][0-9]-[0-9][0-9]'),
        reported_on TEXT
            CHECK (reported_on IS NULL OR reported_on GLOB '[0-9][0-9][0-9][0-9]-[0-9][0-9]-[0-9][0-9]'),
        reason TEXT,
        CHECK (max_spend_usd IS NOT NULL OR remaining_capacity IS NOT NULL)
    )
    """,
    """
    CREATE TABLE IF NOT EXISTS delivery_report (
        delivery_id TEXT PRIMARY KEY NOT NULL,
        scope_id TEXT NOT NULL
            REFERENCES case_scopes(scope_id) ON DELETE CASCADE,
        ad_id TEXT NOT NULL
            REFERENCES ads(ad_id) ON DELETE CASCADE,
        delivery_date TEXT NOT NULL
            CHECK (delivery_date GLOB '[0-9][0-9][0-9][0-9]-[0-9][0-9]-[0-9][0-9]'),
        impressions INTEGER CHECK (impressions >= 0),
        clicks INTEGER CHECK (clicks >= 0),
        interactions INTEGER CHECK (interactions >= 0),
        video_starts INTEGER CHECK (video_starts >= 0),
        spend_usd REAL CHECK (spend_usd >= 0)
    )
    """,
    # Level 4: Delivery-level reports and experiment metrics
    """
    CREATE TABLE IF NOT EXISTS outcome_reports (
        report_id TEXT PRIMARY KEY NOT NULL,
        delivery_id TEXT NOT NULL
            REFERENCES delivery_report(delivery_id) ON DELETE CASCADE,
        event TEXT NOT NULL,
        stage TEXT NOT NULL CHECK (stage IN ('funnel', 'outcome')),
        count INTEGER CHECK (count >= 0),
        reported_on TEXT NOT NULL
            CHECK (reported_on GLOB '[0-9][0-9][0-9][0-9]-[0-9][0-9]-[0-9][0-9]'),
        settles_on TEXT
            CHECK (settles_on IS NULL OR settles_on GLOB '[0-9][0-9][0-9][0-9]-[0-9][0-9]-[0-9][0-9]'),
        measurement_definition TEXT,
        CHECK (settles_on IS NULL OR (count IS NULL AND settles_on >= reported_on)),
        UNIQUE (delivery_id, event, reported_on)
    )
    """,
    """
    CREATE TABLE IF NOT EXISTS secondary_reports (
        report_id TEXT PRIMARY KEY NOT NULL,
        delivery_id TEXT NOT NULL
            REFERENCES delivery_report(delivery_id) ON DELETE CASCADE,
        metric TEXT NOT NULL,
        numerator INTEGER CHECK (numerator >= 0),
        denominator INTEGER CHECK (denominator >= 0),
        window_days INTEGER CHECK (window_days >= 0),
        reported_on TEXT NOT NULL
            CHECK (reported_on GLOB '[0-9][0-9][0-9][0-9]-[0-9][0-9]-[0-9][0-9]'),
        settles_on TEXT
            CHECK (settles_on IS NULL OR settles_on GLOB '[0-9][0-9][0-9][0-9]-[0-9][0-9]-[0-9][0-9]'),
        CHECK (numerator IS NULL OR denominator IS NULL OR numerator <= denominator),
        CHECK (numerator IS NULL OR denominator IS NOT NULL),
        CHECK (settles_on IS NULL OR (numerator IS NULL AND settles_on >= reported_on)),
        UNIQUE (delivery_id, metric, reported_on)
    )
    """,
    """
    CREATE TABLE IF NOT EXISTS ab_tests (
        comparison_id TEXT NOT NULL,
        arm_id TEXT NOT NULL,
        delivery_id TEXT NOT NULL
            REFERENCES delivery_report(delivery_id) ON DELETE CASCADE,
        assignment_method TEXT,
        changed_element TEXT,
        held_fixed TEXT,
        reported_on TEXT NOT NULL
            CHECK (reported_on GLOB '[0-9][0-9][0-9][0-9]-[0-9][0-9]-[0-9][0-9]'),
        PRIMARY KEY (comparison_id, arm_id, delivery_id)
    )
    """,
    """
    CREATE TABLE IF NOT EXISTS video_segment_metrics (
        segment_report_id TEXT PRIMARY KEY NOT NULL,
        delivery_id TEXT NOT NULL
            REFERENCES delivery_report(delivery_id) ON DELETE CASCADE,
        segment_start_ms INTEGER NOT NULL CHECK (segment_start_ms >= 0),
        segment_end_ms INTEGER NOT NULL CHECK (segment_end_ms > segment_start_ms),
        playbacks_at_start INTEGER CHECK (playbacks_at_start >= 0),
        playbacks_at_end INTEGER CHECK (playbacks_at_end >= 0),
        cta_clicks INTEGER CHECK (cta_clicks >= 0),
        reported_on TEXT NOT NULL
            CHECK (reported_on GLOB '[0-9][0-9][0-9][0-9]-[0-9][0-9]-[0-9][0-9]'),
        CHECK (
            playbacks_at_start IS NULL
            OR playbacks_at_end IS NULL
            OR playbacks_at_end <= playbacks_at_start
        )
    )
    """,
)

_INDEX_DDL_STATEMENTS: tuple[str, ...] = (
    """
    CREATE INDEX IF NOT EXISTS idx_supporting_sources_campaign
        ON supporting_data_sources (campaign_id, source_type)
    """,
    """
    CREATE INDEX IF NOT EXISTS idx_cases_campaign_asof
        ON cases (campaign_id, as_of)
    """,
    """
    CREATE INDEX IF NOT EXISTS idx_ads_campaign_source
        ON ads (campaign_id, ad_source)
    """,
    """
    CREATE INDEX IF NOT EXISTS idx_ad_media_assets_type
        ON ad_media_assets (media_type)
    """,
    """
    CREATE INDEX IF NOT EXISTS idx_case_scopes_case_eligible
        ON case_scopes (case_id, eligible)
    """,
    """
    CREATE INDEX IF NOT EXISTS idx_case_scopes_campaign_type
        ON case_scopes (campaign_id, scope_type)
    """,
    """
    CREATE INDEX IF NOT EXISTS idx_ad_limits_scope_ad
        ON ad_limits (scope_id, ad_id, reported_on, effective_on)
    """,
    """
    CREATE INDEX IF NOT EXISTS idx_ad_limits_ad
        ON ad_limits (ad_id)
    """,
    """
    CREATE INDEX IF NOT EXISTS idx_delivery_report_scope_ad
        ON delivery_report (scope_id, ad_id, delivery_date)
    """,
    """
    CREATE INDEX IF NOT EXISTS idx_delivery_report_ad
        ON delivery_report (ad_id)
    """,
    """
    CREATE INDEX IF NOT EXISTS idx_outcome_reports_delivery_stage
        ON outcome_reports (delivery_id, stage, reported_on)
    """,
    """
    CREATE INDEX IF NOT EXISTS idx_secondary_reports_delivery_metric
        ON secondary_reports (delivery_id, metric, reported_on)
    """,
    """
    CREATE INDEX IF NOT EXISTS idx_ab_tests_delivery
        ON ab_tests (delivery_id)
    """,
    """
    CREATE INDEX IF NOT EXISTS idx_ab_tests_comparison_reported
        ON ab_tests (comparison_id, reported_on)
    """,
    """
    CREATE INDEX IF NOT EXISTS idx_video_segment_metrics_delivery
        ON video_segment_metrics (delivery_id, segment_start_ms)
    """,
)


def _is_memory_path(db_path: Path | str) -> bool:
    return str(db_path) == ":memory:"


def _quote_identifier(identifier: str) -> str:
    return '"' + identifier.replace('"', '""') + '"'


def connect_workspace(
    db_path: Path | str,
    *,
    read_only: bool = False,
) -> sqlite3.Connection:
    """Open a SQLite connection to the workspace database with foreign keys enforced.

    Every workspace SQLite connection MUST go through ``connect_workspace()`` so that
    ``PRAGMA foreign_keys = ON`` is consistently enabled and verified on each
    connection, not only during database creation.

    Args:
        db_path: Path to the SQLite database file, or ``":memory:"``.
        read_only: When True and ``db_path`` is file-backed, opens via ``?mode=ro`` URI.

    Returns:
        Configured ``sqlite3.Connection`` with ``row_factory = sqlite3.Row`` and
        verified ``PRAGMA foreign_keys = ON``.

    Raises:
        WorkspaceSchemaError: If opening the connection or enabling/verifying
            ``PRAGMA foreign_keys = ON`` fails.
    """
    try:
        if _is_memory_path(db_path):
            conn = sqlite3.connect(":memory:")
        elif read_only:
            path = Path(db_path)
            if not path.exists():
                raise WorkspaceSchemaError(f"Workspace database does not exist: {path}")
            uri = f"{path.resolve().as_uri()}?mode=ro"
            conn = sqlite3.connect(uri, uri=True)
        else:
            conn = sqlite3.connect(str(Path(db_path)))
    except WorkspaceSchemaError:
        raise
    except sqlite3.Error as exc:
        raise WorkspaceSchemaError(
            f"Failed to connect to workspace database '{db_path}': {exc}"
        ) from exc

    try:
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA foreign_keys = ON;")
        fk_row = conn.execute("PRAGMA foreign_keys;").fetchone()
        if fk_row is None or fk_row[0] != 1:
            observed = None if fk_row is None else fk_row[0]
            raise WorkspaceSchemaError(
                f"Failed to verify PRAGMA foreign_keys = ON for workspace database "
                f"'{db_path}': observed {observed!r}."
            )
    except sqlite3.Error as exc:
        conn.close()
        raise WorkspaceSchemaError(
            f"Failed to enable PRAGMA foreign_keys on workspace database '{db_path}': {exc}"
        ) from exc
    except Exception:
        conn.close()
        raise

    return conn


def _apply_empty_schema(conn: sqlite3.Connection) -> None:
    """Create all workspace tables, indexes, and schema version metadata atomically."""
    try:
        conn.execute("BEGIN")
        for statement in _TABLE_DDL_STATEMENTS:
            conn.execute(statement)
        for statement in _INDEX_DDL_STATEMENTS:
            conn.execute(statement)
        conn.execute(f"PRAGMA user_version = {SCHEMA_VERSION};")
        conn.commit()
    except sqlite3.Error as exc:
        conn.rollback()
        raise WorkspaceSchemaError(f"Failed to apply workspace schema DDL: {exc}") from exc

    violations = conn.execute("PRAGMA foreign_key_check;").fetchall()
    if violations:
        raise WorkspaceSchemaError(
            f"Foreign key check failed after workspace initialization: {violations!r}"
        )


def initialize_empty_workspace(
    db_path: Path | str = DEFAULT_WORKSPACE_DB_PATH,
    *,
    recreate: bool = False,
) -> Path | str:
    """Create an empty Current Campaign Workspace SQLite database with full schema DDL.

    Creates parent directories for file-backed databases, applies all 12 tables and
    15 indexes inside a transaction, sets ``PRAGMA user_version = 1``, and verifies
    ``PRAGMA foreign_key_check``. Inserts zero rows.

    Args:
        db_path: Target SQLite file path or ``":memory:"``.
        recreate: If True and the file-backed DB already exists, remove it first.

    Returns:
        Resolved ``Path`` for file-backed databases, or ``":memory:"``.
    """
    if _is_memory_path(db_path):
        with closing(connect_workspace(":memory:", read_only=False)) as conn:
            _apply_empty_schema(conn)
        return ":memory:"

    path = Path(db_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    if recreate:
        for candidate in (
            path,
            Path(f"{path}-wal"),
            Path(f"{path}-shm"),
            Path(f"{path}-journal"),
        ):
            if candidate.exists():
                candidate.unlink()

    with closing(connect_workspace(path, read_only=False)) as conn:
        _apply_empty_schema(conn)

    return path


def inspect_workspace_schema(
    db_path: Path | str = DEFAULT_WORKSPACE_DB_PATH,
) -> WorkspaceSchemaReport:
    """Inspect a workspace SQLite database and report schema, index, and row-count status.

    Args:
        db_path: Target SQLite file path or ``":memory:"``.

    Returns:
        Immutable ``WorkspaceSchemaReport`` describing tables, explicit indexes,
        row counts, PRAGMA settings, and foreign-key integrity.
    """
    is_memory = _is_memory_path(db_path)
    display_path = ":memory:" if is_memory else str(Path(db_path))

    with closing(connect_workspace(db_path, read_only=not is_memory)) as conn:
        fk_row = conn.execute("PRAGMA foreign_keys;").fetchone()
        foreign_keys_enabled = bool(fk_row[0]) if fk_row is not None else False

        uv_row = conn.execute("PRAGMA user_version;").fetchone()
        schema_version = int(uv_row[0]) if uv_row is not None else 0

        fk_violations = tuple(
            (str(row[0]), int(row[1]), str(row[2]), int(row[3]))
            for row in conn.execute("PRAGMA foreign_key_check;").fetchall()
        )

        tables = tuple(
            str(row[0])
            for row in conn.execute(
                "SELECT name FROM sqlite_master "
                "WHERE type = 'table' AND name NOT LIKE 'sqlite_%' "
                "ORDER BY name"
            ).fetchall()
        )

        indexes = tuple(
            str(row[0])
            for row in conn.execute(
                "SELECT name FROM sqlite_master "
                "WHERE type = 'index' AND name NOT LIKE 'sqlite_autoindex_%' "
                "ORDER BY name"
            ).fetchall()
        )

        row_counts: dict[str, int] = {}
        for table_name in tables:
            count_row = conn.execute(
                f"SELECT COUNT(*) FROM {_quote_identifier(table_name)}"
            ).fetchone()
            row_counts[table_name] = int(count_row[0]) if count_row is not None else 0

    is_empty = all(count == 0 for count in row_counts.values())
    matches_expected_tables = (
        len(tables) == len(WORKSPACE_TABLE_ORDER)
        and set(tables) == set(WORKSPACE_TABLE_ORDER)
    )

    return WorkspaceSchemaReport(
        db_path=display_path,
        schema_version=schema_version,
        foreign_keys_enabled=foreign_keys_enabled,
        tables=tables,
        indexes=indexes,
        row_counts=row_counts,
        foreign_key_violations=fk_violations,
        is_empty=is_empty,
        matches_expected_tables=matches_expected_tables,
    )


__all__ = [
    "SCHEMA_VERSION",
    "DEFAULT_WORKSPACE_DB_PATH",
    "WORKSPACE_TABLE_ORDER",
    "EXPECTED_WORKSPACE_INDEXES",
    "connect_workspace",
    "initialize_empty_workspace",
    "inspect_workspace_schema",
]
