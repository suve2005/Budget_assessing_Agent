"""Verification tests for CLI behavior, stdlib-only purity, no-LLM/no-DML scope, and immutability."""

from __future__ import annotations

import ast
import hashlib
import json
from pathlib import Path
import re
import subprocess
import sys
import tempfile
import unittest

REPO_ROOT = Path(__file__).resolve().parents[2]
CODE_DIR = REPO_ROOT / "code"
MAIN_SCRIPT = CODE_DIR / "main.py"
DATASET_DIR = REPO_ROOT / "dataset"
LIVE_WORKSPACE_DB = REPO_ROOT / "workspace" / "current_campaign.sqlite"

if str(CODE_DIR) not in sys.path:
    sys.path.insert(0, str(CODE_DIR))

from campaign_prep import (  # noqa: E402
    EXPECTED_WORKSPACE_INDEXES,
    WORKSPACE_TABLE_ORDER,
    inspect_workspace_schema,
)

DISALLOWED_DML_PATTERN = re.compile(
    r"\b(?:INSERT\s+INTO|UPDATE\s+\w+\s+SET|DELETE\s+FROM)\b",
    re.IGNORECASE,
)
DISALLOWED_NETWORK_OR_LLM_MODULES = frozenset(
    {
        "openai",
        "anthropic",
        "google",
        "genai",
        "litellm",
        "langchain",
        "llama_index",
        "requests",
        "httpx",
        "aiohttp",
        "urllib",
        "http",
        "socket",
    }
)


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _production_python_files() -> list[Path]:
    files = sorted((CODE_DIR / "campaign_prep").glob("*.py"))
    files.append(MAIN_SCRIPT)
    return files


class TestStep1ScopeAndPurity(unittest.TestCase):
    """Criterion 6: Verify no LLM calls, no third-party imports, and no SQL DML in production code."""

    def test_production_modules_use_stdlib_only_and_no_network_or_llm_imports(self) -> None:
        prod_files = _production_python_files()
        self.assertGreaterEqual(len(prod_files), 5)

        stdlib_names = set(sys.stdlib_module_names)
        allowed_local = {"campaign_prep"}

        for py_file in prod_files:
            with self.subTest(file=py_file.relative_to(REPO_ROOT).as_posix()):
                tree = ast.parse(py_file.read_text(encoding="utf-8"), filename=str(py_file))
                for node in ast.walk(tree):
                    if isinstance(node, ast.Import):
                        for alias in node.names:
                            top = alias.name.split(".")[0]
                            self.assertNotIn(
                                top,
                                DISALLOWED_NETWORK_OR_LLM_MODULES,
                                f"Disallowed LLM/network module '{top}' imported in {py_file.name}",
                            )
                            self.assertIn(
                                top,
                                stdlib_names | allowed_local,
                                f"Non-stdlib import '{top}' found in {py_file.name}",
                            )
                    elif isinstance(node, ast.ImportFrom):
                        if node.level > 0:
                            continue  # relative import within campaign_prep
                        if node.module is None:
                            continue
                        top = node.module.split(".")[0]
                        self.assertNotIn(
                            top,
                            DISALLOWED_NETWORK_OR_LLM_MODULES,
                            f"Disallowed LLM/network module '{top}' imported in {py_file.name}",
                        )
                        self.assertIn(
                            top,
                            stdlib_names | allowed_local,
                            f"Non-stdlib import '{top}' found in {py_file.name}",
                        )

    def test_production_modules_contain_no_sql_dml_statements(self) -> None:
        for py_file in _production_python_files():
            source = py_file.read_text(encoding="utf-8")
            with self.subTest(file=py_file.relative_to(REPO_ROOT).as_posix()):
                match = DISALLOWED_DML_PATTERN.search(source)
                self.assertIsNone(
                    match,
                    f"Unexpected SQL DML '{match.group(0) if match else ''}' found in {py_file.name}",
                )


class TestCLISubprocessExecution(unittest.TestCase):
    """Criterion 6: End-to-end CLI verification without mutating live workspace DB or dataset/."""

    def _run_cli(self, *args: str) -> subprocess.CompletedProcess[str]:
        return subprocess.run(
            [sys.executable, str(MAIN_SCRIPT), *args],
            cwd=str(REPO_ROOT),
            capture_output=True,
            text=True,
            check=False,
        )

    def test_cli_init_workspace_on_disposable_temp_path(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_dir:
            tmp_db = Path(tmp_dir) / "cli_workspace.sqlite"
            proc = self._run_cli("init-workspace", "--workspace-db", str(tmp_db))
            self.assertEqual(proc.returncode, 0, msg=proc.stderr)
            payload = json.loads(proc.stdout)

            self.assertEqual(payload["schema_version"], 1)
            self.assertTrue(payload["foreign_keys_enabled"])
            self.assertEqual(payload["foreign_key_violations"], [])
            self.assertTrue(payload["matches_expected_tables"])
            self.assertTrue(payload["is_empty"])
            self.assertEqual(payload["tables"], sorted(WORKSPACE_TABLE_ORDER))
            self.assertEqual(payload["indexes"], sorted(EXPECTED_WORKSPACE_INDEXES))
            self.assertEqual(
                payload["row_counts"],
                {table: 0 for table in sorted(WORKSPACE_TABLE_ORDER)},
            )

            # Verify --recreate works cleanly as well
            proc_recreate = self._run_cli(
                "init-workspace", "--workspace-db", str(tmp_db), "--recreate"
            )
            self.assertEqual(proc_recreate.returncode, 0, msg=proc_recreate.stderr)
            payload_recreate = json.loads(proc_recreate.stdout)
            self.assertTrue(payload_recreate["is_empty"])

    def test_cli_list_campaigns_for_scored_and_sample_csvs(self) -> None:
        expected = [f"campaign_{i:02d}" for i in range(1, 31)]
        for filename in ("marketing_requests.csv", "sample_marketing_requests.csv"):
            with self.subTest(requests_file=filename):
                proc = self._run_cli(
                    "list-campaigns",
                    "--dataset-dir",
                    str(DATASET_DIR),
                    "--requests-file",
                    filename,
                )
                self.assertEqual(proc.returncode, 0, msg=proc.stderr)
                payload = json.loads(proc.stdout)
                self.assertEqual(payload["requests_file"], filename)
                self.assertEqual(payload["campaign_count"], 30)
                self.assertEqual(payload["campaigns"], expected)

    def test_cli_inspect_campaign_valid_and_unknown_campaign(self) -> None:
        proc_07 = self._run_cli("inspect-campaign", "--campaign-id", "campaign_07")
        self.assertEqual(proc_07.returncode, 0, msg=proc_07.stderr)
        payload_07 = json.loads(proc_07.stdout)
        self.assertEqual(payload_07["campaign_id"], "campaign_07")
        self.assertEqual(payload_07["brief"]["brand_slug"], "dailyobjects")
        self.assertEqual(payload_07["counts"]["ad_media_assets"], 27)

        proc_13 = self._run_cli("inspect-campaign", "--campaign-id", "campaign_13")
        self.assertEqual(proc_13.returncode, 0, msg=proc_13.stderr)
        payload_13 = json.loads(proc_13.stdout)
        self.assertEqual(payload_13["campaign_id"], "campaign_13")
        self.assertEqual(payload_13["brief"]["brand_slug"], "fanout")
        self.assertEqual(payload_13["counts"]["ad_media_assets"], 0)

        proc_bad = self._run_cli("inspect-campaign", "--campaign-id", "campaign_999")
        self.assertEqual(proc_bad.returncode, 1)
        self.assertIn("Error:", proc_bad.stderr)
        self.assertEqual(proc_bad.stdout.strip(), "")

    def test_live_workspace_db_remains_untouched_and_empty_after_cli_reads(self) -> None:
        self.assertTrue(LIVE_WORKSPACE_DB.is_file())
        before_hash = _sha256(LIVE_WORKSPACE_DB)

        proc_list = self._run_cli("list-campaigns")
        self.assertEqual(proc_list.returncode, 0, msg=proc_list.stderr)
        proc_inspect = self._run_cli("inspect-campaign", "--campaign-id", "campaign_01")
        self.assertEqual(proc_inspect.returncode, 0, msg=proc_inspect.stderr)

        after_hash = _sha256(LIVE_WORKSPACE_DB)
        self.assertEqual(
            before_hash,
            after_hash,
            "Read-only CLI operations must never alter workspace/current_campaign.sqlite.",
        )

        report = inspect_workspace_schema(LIVE_WORKSPACE_DB)
        self.assertEqual(report.schema_version, 1)
        self.assertTrue(report.foreign_keys_enabled)
        self.assertEqual(report.foreign_key_violations, ())
        self.assertTrue(report.matches_expected_tables)
        self.assertEqual(report.indexes, tuple(sorted(EXPECTED_WORKSPACE_INDEXES)))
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
                {table: 0 for table in sorted(WORKSPACE_TABLE_ORDER)},
            )
        else:
            self.assertFalse(report.is_empty)
            self.assertGreaterEqual(report.row_counts["cases"], 1)
            self.assertGreaterEqual(report.row_counts["supporting_data_sources"], 1)


if __name__ == "__main__":
    unittest.main()
