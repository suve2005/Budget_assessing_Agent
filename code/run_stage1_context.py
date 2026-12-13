"""Thin CLI entry point for Stage 1: LLM-Based Case Context Preparation."""

from __future__ import annotations

import argparse
from collections.abc import Sequence
import json
from pathlib import Path
import sys

_CODE_DIR = Path(__file__).resolve().parent
if str(_CODE_DIR) not in sys.path:
    sys.path.insert(0, str(_CODE_DIR))

from campaign_prep import DEFAULT_WORKSPACE_DB_PATH, CampaignPrepError  # noqa: E402
from stage1_context import (  # noqa: E402
    DEFAULT_CONTEXTS_DIR,
    DEFAULT_GEMINI_MODEL,
    CaseSelector,
    GeminiLLMService,
    Stage1ContextError,
    Stage1ContextPipeline,
)


def build_parser() -> argparse.ArgumentParser:
    """Build the command-line argument parser for Stage 1 operations."""
    parser = argparse.ArgumentParser(
        prog="stage1-context",
        description=(
            "Stage 1: LLM-Based Case Context Preparation CLI "
            "(sample_marketing_requests.csv only; non-decision analytical context)."
        ),
    )
    subparsers = parser.add_subparsers(dest="command", required=True)

    populate_parser = subparsers.add_parser(
        "populate-sample",
        help=(
            "Select the first sample campaign (campaign_01) from sample_marketing_requests.csv "
            "and populate the Current Campaign Workspace SQLite database."
        ),
    )
    populate_parser.add_argument(
        "--dataset-dir",
        default="dataset",
        help="Path to the dataset directory (default: dataset).",
    )
    populate_parser.add_argument(
        "--workspace-db",
        default=str(DEFAULT_WORKSPACE_DB_PATH),
        help=f"Target SQLite workspace path (default: {DEFAULT_WORKSPACE_DB_PATH.as_posix()}).",
    )
    populate_parser.add_argument(
        "--contexts-dir",
        default=str(DEFAULT_CONTEXTS_DIR),
        help=(
            "Directory for permanent foundation (GOAL.md, POLICIES.md) and case context "
            f"Markdown files (default: {DEFAULT_CONTEXTS_DIR.as_posix()})."
        ),
    )

    prepare_parser = subparsers.add_parser(
        "prepare-case",
        help=(
            "Run Stage 1 end-to-end for the first sample campaign and first case using "
            "GeminiLLMService (requires GEMINI_API_KEY and google-genai)."
        ),
    )
    prepare_parser.add_argument(
        "--dataset-dir",
        default="dataset",
        help="Path to the dataset directory (default: dataset).",
    )
    prepare_parser.add_argument(
        "--workspace-db",
        default=str(DEFAULT_WORKSPACE_DB_PATH),
        help=f"Target SQLite workspace path (default: {DEFAULT_WORKSPACE_DB_PATH.as_posix()}).",
    )
    prepare_parser.add_argument(
        "--contexts-dir",
        default=str(DEFAULT_CONTEXTS_DIR),
        help=f"Directory for generated case context Markdown files (default: {DEFAULT_CONTEXTS_DIR.as_posix()}).",
    )
    prepare_parser.add_argument(
        "--model",
        default=None,
        help=(
            "Gemini model identifier (default: GEMINI_MODEL from environment/.env, "
            f"else {DEFAULT_GEMINI_MODEL})."
        ),
    )
    prepare_parser.add_argument(
        "--timeout-seconds",
        type=float,
        default=60.0,
        help="HTTP timeout in seconds for Gemini requests (default: 60.0).",
    )
    prepare_parser.add_argument(
        "--regenerate",
        action="store_true",
        help="Allow overwriting an existing non-empty context Markdown file.",
    )

    return parser


def _cmd_populate_sample(args: argparse.Namespace) -> dict[str, object]:
    pipeline = Stage1ContextPipeline(
        dataset_dir=args.dataset_dir,
        workspace_db_path=args.workspace_db,
        contexts_dir=args.contexts_dir,
    )
    foundation = pipeline.initialize_foundation()
    load_result = pipeline.populate_only()
    first_case = CaseSelector(args.workspace_db).select_first_case(
        campaign_id=load_result.campaign_id
    )
    return {
        "campaign_id": load_result.campaign_id,
        "request_dataset": load_result.request_dataset,
        "already_populated": load_result.already_populated,
        "loaded_at": load_result.loaded_at,
        "first_case_id": first_case.case_id,
        "first_case_as_of": first_case.as_of,
        "goal_path": str(foundation.goal_path),
        "policies_path": str(foundation.policies_path),
        "goal_created": foundation.goal_created,
        "policies_created": foundation.policies_created,
        "row_counts": load_result.row_counts,
    }


def _cmd_prepare_case(args: argparse.Namespace) -> dict[str, object]:
    llm_service = GeminiLLMService(
        model_name=args.model,
        timeout_seconds=args.timeout_seconds,
    )
    pipeline = Stage1ContextPipeline(
        dataset_dir=args.dataset_dir,
        workspace_db_path=args.workspace_db,
        contexts_dir=args.contexts_dir,
        llm_provider=llm_service,
    )
    run_result = pipeline.run(regenerate=args.regenerate)
    foundation = run_result.foundation
    return {
        "campaign_id": run_result.campaign_id,
        "case_id": run_result.case_id,
        "as_of": run_result.as_of,
        "already_populated": run_result.workspace_load.already_populated,
        "output_path": str(run_result.context_write.output_path),
        "overwrote_existing": run_result.context_write.overwrote_existing,
        "generated_at": run_result.context_write.generated_at,
        "goal_path": (
            str(foundation.goal_path)
            if foundation is not None
            else (
                str(run_result.context_write.goal_path)
                if run_result.context_write.goal_path is not None
                else None
            )
        ),
        "policies_path": (
            str(foundation.policies_path)
            if foundation is not None
            else (
                str(run_result.context_write.policies_path)
                if run_result.context_write.policies_path is not None
                else None
            )
        ),
        "goal_created": foundation.goal_created if foundation is not None else False,
        "policies_created": (
            foundation.policies_created if foundation is not None else False
        ),
        "cited_source_ids_count": len(run_result.context_write.cited_source_ids),
        "provider_name": run_result.provider_name,
        "model_name": run_result.model_name,
        "input_tokens": run_result.input_tokens,
        "output_tokens": run_result.output_tokens,
        "total_tokens": run_result.total_tokens,
        "row_counts": run_result.workspace_load.row_counts,
    }


def main(argv: Sequence[str] | None = None) -> int:
    """Execute the Stage 1 CLI command and emit JSON output to stdout."""
    parser = build_parser()
    args = parser.parse_args(argv)

    try:
        if args.command == "populate-sample":
            payload = _cmd_populate_sample(args)
        elif args.command == "prepare-case":
            payload = _cmd_prepare_case(args)
        else:
            parser.error(f"Unsupported command: {args.command}")
            return 2
    except (Stage1ContextError, CampaignPrepError) as exc:
        print(f"{type(exc).__name__}: {exc}", file=sys.stderr)
        return 1

    print(json.dumps(payload, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
