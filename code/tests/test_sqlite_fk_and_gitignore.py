"""Independent verification tests for T-05 refinements: .gitignore and per-connection SQLite FK enforcement."""

from __future__ import annotations

import ast
from contextlib import closing
from pathlib import Path
import sqlite3
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

REPO_ROOT = Path(__file__).resolve().parents[2]
CODE_DIR = REPO_ROOT / "code"
MAIN_SCRIPT = CODE_DIR / "main.py"
DATASET_DIR = REPO_ROOT / "dataset"
GITIGNORE_PATH = REPO_ROOT / ".gitignore"

if str(CODE_DIR) not in sys.path:
    sys.path.insert(0, str(CODE_DIR))

from campaign_prep import (  # noqa: E402
    SOURCE_SQLITE_DATABASES,
    DatasetIntegrityError,
    DatasetReader,
    WorkspaceSchemaError,
    connect_workspace,
    initialize_empty_workspace,
)

ALLOWED_SQLITE_CONNECT_SITES: frozenset[tuple[str, str]] = frozenset(
    {
        ("code/campaign_prep/workspace_schema.py", "connect_workspace"),
        ("code/campaign_prep/dataset_reader.py", "DatasetReader._open_readonly_sqlite"),
    }
)


class _FakeCursor:
    """Minimal cursor double for PRAGMA foreign_keys verification tests."""

    def __init__(self, row: tuple[object, ...] | None) -> None:
        self._row = row

    def fetchone(self) -> tuple[object, ...] | None:
        return self._row


class _FakeConnection:
    """Minimal sqlite3.Connection double recording PRAGMA calls and close() invocation."""

    def __init__(
        self,
        *,
        pragma_check_row: tuple[object, ...] | None = (1,),
        enable_error: Exception | None = None,
        check_error: Exception | None = None,
    ) -> None:
        self._pragma_check_row = pragma_check_row
        self._enable_error = enable_error
        self._check_error = check_error
        self.row_factory: object = None
        self.closed: bool = False
        self.close_count: int = 0
        self.executed_sql: list[str] = []

    def execute(self, sql: str, *args: object, **kwargs: object) -> _FakeCursor:
        self.executed_sql.append(sql)
        normalized = " ".join(sql.strip().rstrip(";").upper().split())
        if normalized == "PRAGMA FOREIGN_KEYS = ON":
            if self._enable_error is not None:
                raise self._enable_error
            return _FakeCursor(None)
        if normalized == "PRAGMA FOREIGN_KEYS":
            if self._check_error is not None:
                raise self._check_error
            return _FakeCursor(self._pragma_check_row)
        return _FakeCursor(None)

    def close(self) -> None:
        self.closed = True
        self.close_count += 1


class _SqliteConnectCallFinder(ast.NodeVisitor):
    """AST visitor locating all sqlite3.connect / sqlite3.Connection calls and their enclosing scopes."""

    def __init__(self) -> None:
        self.sqlite_module_aliases: set[str] = set()
        self.direct_connect_aliases: set[str] = set()
        self._scope_stack: list[str] = []
        self.call_sites: list[tuple[str, int]] = []

    def visit_Import(self, node: ast.Import) -> None:
        for alias in node.names:
            if alias.name == "sqlite3":
                self.sqlite_module_aliases.add(alias.asname or alias.name)
        self.generic_visit(node)

    def visit_ImportFrom(self, node: ast.ImportFrom) -> None:
        if node.level == 0 and node.module == "sqlite3":
            for alias in node.names:
                if alias.name in ("connect", "Connection"):
                    self.direct_connect_aliases.add(alias.asname or alias.name)
        self.generic_visit(node)

    def visit_ClassDef(self, node: ast.ClassDef) -> None:
        self._scope_stack.append(node.name)
        try:
            self.generic_visit(node)
        finally:
            self._scope_stack.pop()

    def visit_FunctionDef(self, node: ast.FunctionDef) -> None:
        self._scope_stack.append(node.name)
        try:
            self.generic_visit(node)
        finally:
            self._scope_stack.pop()

    def visit_AsyncFunctionDef(self, node: ast.AsyncFunctionDef) -> None:
        self._scope_stack.append(node.name)
        try:
            self.generic_visit(node)
        finally:
            self._scope_stack.pop()

    def visit_Call(self, node: ast.Call) -> None:
        is_sqlite_connect = False
        func = node.func
        if isinstance(func, ast.Attribute) and isinstance(func.value, ast.Name):
            if (
                func.value.id in self.sqlite_module_aliases
                and func.attr in ("connect", "Connection")
            ):
                is_sqlite_connect = True
        elif isinstance(func, ast.Name) and func.id in self.direct_connect_aliases:
            is_sqlite_connect = True

        if is_sqlite_connect:
            enclosing = ".".join(self._scope_stack) if self._scope_stack else "<module>"
            self.call_sites.append((enclosing, node.lineno))

        self.generic_visit(node)


class TestWorkspaceGitignore(unittest.TestCase):
    """Verify .gitignore exists at repo root and ignores workspace SQLite DB and sidecar artifacts."""

    def test_gitignore_exists_at_repo_root_and_contains_workspace_rule(self) -> None:
        self.assertTrue(GITIGNORE_PATH.is_file(), f"Missing .gitignore at {GITIGNORE_PATH}")
        non_comment_lines = [
            line.strip()
            for line in GITIGNORE_PATH.read_text(encoding="utf-8").splitlines()
            if line.strip() and not line.strip().startswith("#")
        ]
        self.assertIn(
            "workspace/",
            non_comment_lines,
            f"Expected 'workspace/' rule in {GITIGNORE_PATH}; found {non_comment_lines!r}",
        )

    def test_git_check_ignore_matches_workspace_db_and_sidecar_artifacts(self) -> None:
        ignored_paths = (
            "workspace/current_campaign.sqlite",
            "workspace/current_campaign.sqlite-wal",
            "workspace/current_campaign.sqlite-shm",
            "workspace/current_campaign.sqlite-journal",
        )
        for rel_path in ignored_paths:
            with self.subTest(path=rel_path):
                proc = subprocess.run(
                    ["git", "check-ignore", "-v", rel_path],
                    cwd=str(REPO_ROOT),
                    capture_output=True,
                    text=True,
                    check=False,
                )
                self.assertEqual(
                    proc.returncode,
                    0,
                    msg=f"Expected '{rel_path}' to be ignored by git; stderr={proc.stderr!r}",
                )
                self.assertIn(".gitignore", proc.stdout)
                self.assertIn("workspace/", proc.stdout)
                self.assertIn(rel_path, proc.stdout)

        # Negative control: tracked/source project files must not be ignored
        for tracked_path in ("code/main.py", "dataset/marketing_requests.csv"):
            with self.subTest(non_ignored_path=tracked_path):
                proc = subprocess.run(
                    ["git", "check-ignore", tracked_path],
                    cwd=str(REPO_ROOT),
                    capture_output=True,
                    text=True,
                    check=False,
                )
                self.assertEqual(
                    proc.returncode,
                    1,
                    msg=f"Did not expect '{tracked_path}' to be ignored; stdout={proc.stdout!r}",
                )


class TestPerConnectionForeignKeysEnforcement(unittest.TestCase):
    """Verify every opened SQLite connection has PRAGMA foreign_keys == 1 and active enforcement."""

    def test_connect_workspace_memory_has_foreign_keys_enabled(self) -> None:
        with closing(connect_workspace(":memory:")) as conn:
            self.assertIs(conn.row_factory, sqlite3.Row)
            fk_row = conn.execute("PRAGMA foreign_keys;").fetchone()
            self.assertIsNotNone(fk_row)
            self.assertEqual(fk_row[0], 1)

            # Behavioral proof that FK enforcement is active on the in-memory connection
            conn.execute("CREATE TABLE parent (id TEXT PRIMARY KEY)")
            conn.execute(
                "CREATE TABLE child (id TEXT PRIMARY KEY, parent_id TEXT NOT NULL REFERENCES parent(id))"
            )
            with self.assertRaises(sqlite3.IntegrityError):
                conn.execute("INSERT INTO child VALUES ('c1', 'missing_parent')")

    def test_connect_workspace_file_readwrite_and_reopen_enforce_foreign_keys(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_dir:
            tmp_db = Path(tmp_dir) / "fk_reopen.sqlite"
            initialize_empty_workspace(tmp_db)

            # First connection on already-initialized workspace DB
            with closing(connect_workspace(tmp_db, read_only=False)) as conn1:
                self.assertIs(conn1.row_factory, sqlite3.Row)
                self.assertEqual(conn1.execute("PRAGMA foreign_keys;").fetchone()[0], 1)
                with self.assertRaises(sqlite3.IntegrityError):
                    conn1.execute(
                        "INSERT INTO ads (ad_id, campaign_id, ad_source) VALUES (?, ?, ?)",
                        ("orphan_ad_1", "nonexistent_campaign", "campaign"),
                    )

            # Brand new connection re-opening the already-created DB
            with closing(connect_workspace(tmp_db, read_only=False)) as conn2:
                self.assertIs(conn2.row_factory, sqlite3.Row)
                self.assertEqual(conn2.execute("PRAGMA foreign_keys;").fetchone()[0], 1)
                with self.assertRaises(sqlite3.IntegrityError):
                    conn2.execute(
                        "INSERT INTO ads (ad_id, campaign_id, ad_source) VALUES (?, ?, ?)",
                        ("orphan_ad_2", "nonexistent_campaign", "campaign"),
                    )

    def test_connect_workspace_file_readonly_enforces_foreign_keys(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_dir:
            tmp_db = Path(tmp_dir) / "fk_readonly.sqlite"
            initialize_empty_workspace(tmp_db)

            with closing(connect_workspace(tmp_db, read_only=True)) as conn:
                self.assertIs(conn.row_factory, sqlite3.Row)
                self.assertEqual(conn.execute("PRAGMA foreign_keys;").fetchone()[0], 1)
                with self.assertRaises(sqlite3.OperationalError):
                    conn.execute("CREATE TABLE readonly_violation (x INTEGER)")

    def test_dataset_reader_open_readonly_sqlite_enforces_foreign_keys_per_connection(self) -> None:
        reader = DatasetReader(DATASET_DIR)

        # Open ads.sqlite twice on two fresh connections
        with closing(reader._open_readonly_sqlite("ads.sqlite")) as conn1:
            self.assertIs(conn1.row_factory, sqlite3.Row)
            self.assertEqual(conn1.execute("PRAGMA foreign_keys;").fetchone()[0], 1)
            with self.assertRaises(sqlite3.OperationalError):
                conn1.execute("CREATE TABLE forbidden_write (x INTEGER)")

            with closing(reader._open_readonly_sqlite("ads.sqlite")) as conn2:
                self.assertIsNot(conn1, conn2)
                self.assertIs(conn2.row_factory, sqlite3.Row)
                self.assertEqual(conn2.execute("PRAGMA foreign_keys;").fetchone()[0], 1)

        # Open fresh connections across all source SQLite databases (including delivery_report.sqlite, etc.)
        for _, db_filename in SOURCE_SQLITE_DATABASES:
            with self.subTest(source_db=db_filename):
                with closing(reader._open_readonly_sqlite(db_filename)) as conn:
                    self.assertIs(conn.row_factory, sqlite3.Row)
                    self.assertEqual(conn.execute("PRAGMA foreign_keys;").fetchone()[0], 1)


class TestForeignKeysFailurePaths(unittest.TestCase):
    """Verify both connection helpers close connections and raise domain errors if FK PRAGMA fails."""

    def test_connect_workspace_closes_and_raises_on_unverified_fk_pragma(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_dir:
            tmp_db = Path(tmp_dir) / "existing.sqlite"
            tmp_db.touch()

            target_modes: tuple[tuple[Path | str, bool], ...] = (
                (":memory:", False),
                (tmp_db, False),
                (tmp_db, True),
            )
            bad_rows: tuple[tuple[int] | None, ...] = ((0,), None)

            for db_target, read_only in target_modes:
                for bad_row in bad_rows:
                    with self.subTest(db_target=str(db_target), read_only=read_only, fk_row=bad_row):
                        fake_conn = _FakeConnection(pragma_check_row=bad_row)
                        with patch(
                            "campaign_prep.workspace_schema.sqlite3.connect",
                            return_value=fake_conn,
                        ):
                            with self.assertRaises(WorkspaceSchemaError):
                                connect_workspace(db_target, read_only=read_only)

                        self.assertTrue(fake_conn.closed)
                        self.assertEqual(fake_conn.close_count, 1)
                        self.assertEqual(
                            fake_conn.executed_sql,
                            ["PRAGMA foreign_keys = ON;", "PRAGMA foreign_keys;"],
                        )

    def test_connect_workspace_closes_and_raises_on_fk_pragma_operational_error(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_dir:
            tmp_db = Path(tmp_dir) / "existing.sqlite"
            tmp_db.touch()

            target_modes: tuple[tuple[Path | str, bool], ...] = (
                (":memory:", False),
                (tmp_db, False),
                (tmp_db, True),
            )
            failure_modes: tuple[tuple[str, Exception | None, Exception | None], ...] = (
                ("enable_pragma_error", sqlite3.OperationalError("cannot set foreign_keys"), None),
                ("verify_pragma_error", None, sqlite3.OperationalError("cannot query foreign_keys")),
            )

            for db_target, read_only in target_modes:
                for label, enable_err, check_err in failure_modes:
                    with self.subTest(db_target=str(db_target), read_only=read_only, mode=label):
                        fake_conn = _FakeConnection(
                            enable_error=enable_err,
                            check_error=check_err,
                        )
                        with patch(
                            "campaign_prep.workspace_schema.sqlite3.connect",
                            return_value=fake_conn,
                        ):
                            with self.assertRaises(WorkspaceSchemaError):
                                connect_workspace(db_target, read_only=read_only)

                        self.assertTrue(fake_conn.closed)
                        self.assertEqual(fake_conn.close_count, 1)

    def test_dataset_reader_closes_and_raises_on_unverified_fk_pragma(self) -> None:
        reader = DatasetReader(DATASET_DIR)
        for bad_row in ((0,), None):
            with self.subTest(fk_row=bad_row):
                fake_conn = _FakeConnection(pragma_check_row=bad_row)
                with patch(
                    "campaign_prep.dataset_reader.sqlite3.connect",
                    return_value=fake_conn,
                ):
                    with self.assertRaises(DatasetIntegrityError):
                        reader._open_readonly_sqlite("ads.sqlite")

                self.assertTrue(fake_conn.closed)
                self.assertEqual(fake_conn.close_count, 1)
                self.assertEqual(
                    fake_conn.executed_sql,
                    ["PRAGMA foreign_keys = ON;", "PRAGMA foreign_keys;"],
                )

    def test_dataset_reader_closes_and_raises_on_fk_pragma_operational_error(self) -> None:
        reader = DatasetReader(DATASET_DIR)
        failure_modes: tuple[tuple[str, Exception | None, Exception | None], ...] = (
            ("enable_pragma_error", sqlite3.OperationalError("cannot set foreign_keys"), None),
            ("verify_pragma_error", None, sqlite3.OperationalError("cannot query foreign_keys")),
        )
        for label, enable_err, check_err in failure_modes:
            with self.subTest(mode=label):
                fake_conn = _FakeConnection(
                    enable_error=enable_err,
                    check_error=check_err,
                )
                with patch(
                    "campaign_prep.dataset_reader.sqlite3.connect",
                    return_value=fake_conn,
                ):
                    with self.assertRaises(DatasetIntegrityError):
                        reader._open_readonly_sqlite("ads.sqlite")

                self.assertTrue(fake_conn.closed)
                self.assertEqual(fake_conn.close_count, 1)


class TestSqliteConnectStaticAudit(unittest.TestCase):
    """AST static audit confirming zero unguarded sqlite3.connect calls in production code."""

    def test_all_production_sqlite_connect_calls_live_inside_guarded_helpers(self) -> None:
        production_files = sorted((CODE_DIR / "campaign_prep").rglob("*.py"))
        production_files.append(MAIN_SCRIPT)
        self.assertGreaterEqual(len(production_files), 5)

        discovered_sites: set[tuple[str, str]] = set()
        unexpected_calls: list[str] = []

        for py_file in production_files:
            rel_path = py_file.relative_to(REPO_ROOT).as_posix()
            tree = ast.parse(py_file.read_text(encoding="utf-8"), filename=str(py_file))
            finder = _SqliteConnectCallFinder()
            finder.visit(tree)

            for enclosing_scope, lineno in finder.call_sites:
                site = (rel_path, enclosing_scope)
                discovered_sites.add(site)
                if site not in ALLOWED_SQLITE_CONNECT_SITES:
                    unexpected_calls.append(f"{rel_path}:{lineno} in {enclosing_scope}")

        self.assertEqual(
            unexpected_calls,
            [],
            msg=(
                "Found unguarded sqlite3.connect/Connection call(s) outside "
                f"connect_workspace/_open_readonly_sqlite: {unexpected_calls}"
            ),
        )
        self.assertEqual(
            discovered_sites,
            ALLOWED_SQLITE_CONNECT_SITES,
            msg=(
                "AST audit expected to locate sqlite3.connect in both guarded helpers; "
                f"found {discovered_sites!r}"
            ),
        )


if __name__ == "__main__":
    unittest.main()
