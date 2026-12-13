"""Opt-in manual live Gemini integration verification script for Stage 1.

This script is intentionally named `manual_*.py` (not `test_*.py`) so that
`python3 -m unittest discover -s code/tests -v` executes zero skipped tests
and makes zero live network/API calls during automated offline regression runs.

Usage (requires a valid Gemini API key and `pip install -r code/requirements.txt`):
    GEMINI_API_KEY="your-key" python3 code/tests/manual_gemini_integration.py
    GEMINI_API_KEY="your-key" python3 code/tests/manual_gemini_integration.py --model gemini-3.8-flash

Safety guarantees:
- Reads exclusively from `dataset/sample_marketing_requests.csv` (`campaign_01` / `case_02`).
- Uses a disposable `tempfile.TemporaryDirectory()` for both the SQLite workspace DB
  and the generated Markdown context file — live `workspace/current_campaign.sqlite`
  and live `workspace/contexts/` are never touched.
"""

from __future__ import annotations

import argparse
import os
from pathlib import Path
import sys
import tempfile

REPO_ROOT = Path(__file__).resolve().parents[2]
CODE_DIR = REPO_ROOT / "code"
DATASET_DIR = REPO_ROOT / "dataset"

if str(CODE_DIR) not in sys.path:
    sys.path.insert(0, str(CODE_DIR))

from campaign_prep import initialize_empty_workspace  # noqa: E402
from stage1_context import (  # noqa: E402
    DEFAULT_GEMINI_MODEL,
    ContextValidator,
    EvidenceRetriever,
    GeminiLLMService,
    Stage1ContextError,
    Stage1ContextPipeline,
)


def _check_prerequisites() -> str | None:
    api_key = (os.environ.get("GEMINI_API_KEY") or os.environ.get("GOOGLE_API_KEY") or "").strip()
    if not api_key:
        return (
            "GEMINI_API_KEY (or GOOGLE_API_KEY) is not set. Export your key and rerun:\n"
            "  GEMINI_API_KEY=... python3 code/tests/manual_gemini_integration.py"
        )
    try:
        import google.genai  # noqa: F401
    except ImportError:
        return (
            "The 'google-genai' package is not installed. Install it first:\n"
            "  pip install -r code/requirements.txt"
        )
    return None


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Opt-in live Gemini integration smoke check for Stage 1 (disposable temp workspace)."
    )
    parser.add_argument(
        "--model",
        default=os.environ.get("GEMINI_MODEL", DEFAULT_GEMINI_MODEL),
        help=f"Gemini model identifier (default: {DEFAULT_GEMINI_MODEL}).",
    )
    parser.add_argument(
        "--timeout-seconds",
        type=float,
        default=60.0,
        help="HTTP timeout in seconds for Gemini API request (default: 60.0).",
    )
    args = parser.parse_args(argv)

    prereq_error = _check_prerequisites()
    if prereq_error is not None:
        print(f"Prerequisite check failed:\n{prereq_error}", file=sys.stderr)
        return 2

    with tempfile.TemporaryDirectory(prefix="stage1_manual_gemini_") as tmp_dir:
        tmp_root = Path(tmp_dir)
        tmp_db = tmp_root / "current_campaign.sqlite"
        tmp_contexts = tmp_root / "contexts"
        initialize_empty_workspace(tmp_db)

        llm_service = GeminiLLMService(
            model_name=args.model,
            timeout_seconds=args.timeout_seconds,
        )
        pipeline = Stage1ContextPipeline(
            dataset_dir=DATASET_DIR,
            workspace_db_path=tmp_db,
            contexts_dir=tmp_contexts,
            llm_provider=llm_service,
        )

        try:
            result = pipeline.run()
        except Stage1ContextError as exc:
            print(f"Stage 1 live Gemini run failed ({type(exc).__name__}): {exc}", file=sys.stderr)
            return 1

        content = result.context_write.output_path.read_text(encoding="utf-8")
        evidence = EvidenceRetriever(tmp_db).retrieve_case_evidence(result.case_id)
        validation = ContextValidator().validate(content, evidence)

        print("LIVE GEMINI STAGE 1 INTEGRATION CHECK: PASS")
        print(f"  Campaign ID      : {result.campaign_id}")
        print(f"  Case ID          : {result.case_id}")
        print(f"  As-Of Cutoff     : {result.as_of}")
        print(f"  Model            : {result.model_name}")
        print(
            f"  Tokens           : input={result.input_tokens}, "
            f"output={result.output_tokens}, total={result.total_tokens}"
        )
        print(f"  Sections Found   : {len(validation.sections_found)}")
        print(f"  Cited Source IDs : {len(validation.cited_source_ids)}")
        print("\n--- Generated Markdown Preview (first 30 lines) ---")
        for line in content.splitlines()[:30]:
            print(line)

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
