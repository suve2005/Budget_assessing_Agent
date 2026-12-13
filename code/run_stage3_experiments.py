"""Thin CLI entry point for Stage 3 Experiment Analysis and Progressive Pipeline V3."""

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
    GeminiLLMService,
    Stage1ContextError,
)
from stage2_ads import (  # noqa: E402
    DEFAULT_MAX_TOOL_ROUNDS,
    DEFAULT_MAX_TOTAL_TOOL_CALLS,
    GeminiStage2ToolLoopService,
    Stage2AdsError,
)
from stage3_experiments import (  # noqa: E402
    DEFAULT_MAX_OUTPUT_TOKENS,
    GeminiStage3Service,
    ProgressiveContextPipelineV3,
    ProgressiveRunResultV3,
    Stage3ExperimentsError,
    Stage3ExperimentsPipeline,
    Stage3RunResult,
    sanitize_secret_text,
)


def _add_common_args(parser: argparse.ArgumentParser) -> None:
    parser.add_argument(
        "--dataset-dir",
        default="dataset",
        help="Path to the dataset directory containing sample_marketing_requests.csv and media/ (default: dataset).",
    )
    parser.add_argument(
        "--requests-csv",
        default=None,
        help="Optional explicit path to a requests CSV file (default: sample_marketing_requests.csv in --dataset-dir).",
    )
    parser.add_argument(
        "--workspace-db",
        default=str(DEFAULT_WORKSPACE_DB_PATH),
        help=f"Target SQLite workspace path (default: {DEFAULT_WORKSPACE_DB_PATH.as_posix()}).",
    )
    parser.add_argument(
        "--contexts-dir",
        default=str(DEFAULT_CONTEXTS_DIR),
        help=(
            "Directory for permanent foundation (GOAL.md, POLICIES.md) and case context "
            f"Markdown files (default: {DEFAULT_CONTEXTS_DIR.as_posix()})."
        ),
    )
    parser.add_argument(
        "--campaign-id",
        default=None,
        help="Optional sample campaign_id from sample_marketing_requests.csv (default: first sample campaign).",
    )
    parser.add_argument(
        "--case-id",
        default=None,
        help="Optional case_id within the active campaign (default: first case in natural order).",
    )
    parser.add_argument(
        "--model",
        default=None,
        help=(
            "Gemini model identifier (default: GEMINI_MODEL from environment/.env, "
            f"else {DEFAULT_GEMINI_MODEL})."
        ),
    )
    parser.add_argument(
        "--timeout-seconds",
        type=float,
        default=120.0,
        help="HTTP timeout in seconds for Gemini requests (default: 120.0).",
    )
    parser.add_argument(
        "--max-output-tokens",
        type=int,
        default=None,
        help=(
            "Optional max output token budget for Stage 3 "
            f"(default: STAGE3_MAX_OUTPUT_TOKENS env var or {DEFAULT_MAX_OUTPUT_TOKENS})."
        ),
    )
    parser.add_argument(
        "--regenerate-stage3",
        action="store_true",
        help=(
            "Re-run Stage 3 and replace any existing Stage 3 section while preserving "
            "Stage 1 and Stage 2 byte-for-byte."
        ),
    )
    parser.add_argument(
        "--json",
        action="store_true",
        help="Emit structured JSON output to stdout (enabled by default).",
    )


def build_parser() -> argparse.ArgumentParser:
    """Build the command-line argument parser for Stage 3 and progressive pipeline operations."""
    parser = argparse.ArgumentParser(
        prog="stage3-experiments",
        description=(
            "Stage 3: Experiment Analysis CLI "
            "(sample_marketing_requests.csv only; non-decision analytical context)."
        ),
    )
    subparsers = parser.add_subparsers(dest="command", required=True)

    analyze_parser = subparsers.add_parser(
        "analyze-case",
        help=(
            "Run Stage 3 experiment analysis ONLY on an existing Stage 1 + Stage 2 case "
            "context file and atomically append the Stage 3 section."
        ),
    )
    _add_common_args(analyze_parser)

    progressive_parser = subparsers.add_parser(
        "run-progressive",
        help=(
            "Run the resume-safe progressive pipeline (Stage 0 foundation -> Stage 1 -> "
            "Stage 2 -> Stage 3) for a sample campaign case."
        ),
    )
    _add_common_args(progressive_parser)
    progressive_parser.add_argument(
        "--stage1-model",
        default=None,
        help="Optional Gemini model override for Stage 1 (defaults to --model / GEMINI_MODEL).",
    )
    progressive_parser.add_argument(
        "--stage2-model",
        default=None,
        help="Optional Gemini model override for Stage 2 (defaults to --model / GEMINI_MODEL).",
    )
    progressive_parser.add_argument(
        "--stage3-model",
        default=None,
        help="Optional Gemini model override for Stage 3 (defaults to --model / GEMINI_MODEL).",
    )
    progressive_parser.add_argument(
        "--max-tool-rounds",
        type=int,
        default=DEFAULT_MAX_TOOL_ROUNDS,
        help=f"Maximum tool-calling rounds for Stage 2 (default: {DEFAULT_MAX_TOOL_ROUNDS}).",
    )
    progressive_parser.add_argument(
        "--max-total-tool-calls",
        type=int,
        default=DEFAULT_MAX_TOTAL_TOOL_CALLS,
        help=f"Maximum total tool calls across Stage 2 rounds (default: {DEFAULT_MAX_TOTAL_TOOL_CALLS}).",
    )
    progressive_parser.add_argument(
        "--regenerate-stage1",
        action="store_true",
        help="Re-run Stage 1 and overwrite an existing Stage 1 context file before Stage 2.",
    )
    progressive_parser.add_argument(
        "--regenerate-stage2",
        action="store_true",
        help="Re-run Stage 2 and replace any existing Stage 2 section while preserving Stage 1 byte-for-byte.",
    )
    progressive_parser.add_argument(
        "--populate-only",
        action="store_true",
        help="Initialize foundation and populate the workspace SQLite DB without making any LLM calls.",
    )

    return parser


def _serialize_stage3_run(result: Stage3RunResult) -> dict[str, object]:
    append = result.context_append
    return {
        "campaign_id": result.campaign_id,
        "case_id": result.case_id,
        "as_of": result.as_of,
        "output_path": str(append.output_path),
        "already_present": append.already_present,
        "replaced_existing_stage3": append.replaced_existing_stage3,
        "skipped_llm": result.skipped_llm,
        "generated_at": append.generated_at,
        "stage1_sha256_before": append.stage1_sha256_before,
        "stage1_sha256_after": append.stage1_sha256_after,
        "stage2_sha256_before": append.stage2_sha256_before,
        "stage2_sha256_after": append.stage2_sha256_after,
        "prefix_sha256_before": append.prefix_sha256_before,
        "prefix_sha256_after": append.prefix_sha256_after,
        "cited_source_ids_count": len(append.cited_source_ids),
        "provider_name": result.provider_name,
        "model_name": result.model_name,
        "input_tokens": result.input_tokens,
        "output_tokens": result.output_tokens,
        "thoughts_tokens": result.thoughts_tokens,
        "tool_use_prompt_tokens": result.tool_use_prompt_tokens,
        "total_tokens": result.total_tokens,
    }


def _serialize_progressive_result(result: ProgressiveRunResultV3) -> dict[str, object]:
    return {
        "campaign_id": result.campaign_id,
        "case_id": result.case_id,
        "as_of": result.as_of,
        "goal_path": str(result.foundation.goal_path),
        "policies_path": str(result.foundation.policies_path),
        "already_populated": (
            result.workspace_load.already_populated
            if result.workspace_load is not None
            else None
        ),
        "stage1_skipped": result.stage1_skipped,
        "stage1": (
            {
                "output_path": str(result.stage1_result.context_write.output_path),
                "overwrote_existing": result.stage1_result.context_write.overwrote_existing,
                "provider_name": result.stage1_result.provider_name,
                "model_name": result.stage1_result.model_name,
                "input_tokens": result.stage1_result.input_tokens,
                "output_tokens": result.stage1_result.output_tokens,
                "total_tokens": result.stage1_result.total_tokens,
            }
            if result.stage1_result is not None
            else None
        ),
        "stage2_skipped": result.stage2_skipped,
        "stage2": (
            {
                "skipped_llm": result.stage2_result.skipped_llm,
                "already_present": result.stage2_result.context_append.already_present,
                "replaced_existing_stage2": result.stage2_result.context_append.replaced_existing_stage2,
                "cited_source_ids_count": len(
                    result.stage2_result.context_append.cited_source_ids
                ),
                "provider_name": result.stage2_result.provider_name,
                "model_name": result.stage2_result.model_name,
                "rounds_completed": result.stage2_result.rounds_completed,
                "tool_calls_count": len(result.stage2_result.tool_call_trace),
                "input_tokens": result.stage2_result.input_tokens,
                "output_tokens": result.stage2_result.output_tokens,
                "total_tokens": result.stage2_result.total_tokens,
            }
            if result.stage2_result is not None
            else None
        ),
        "stage3": _serialize_stage3_run(result.stage3_result),
    }


def _cmd_analyze_case(args: argparse.Namespace) -> dict[str, object]:
    """Run Stage 3 analyze-case ONLY (never reruns Stage 1 or Stage 2)."""
    stage3_service = GeminiStage3Service(
        model_name=args.model,
        timeout_seconds=args.timeout_seconds,
    )
    pipeline = Stage3ExperimentsPipeline(
        workspace_db_path=args.workspace_db,
        contexts_dir=args.contexts_dir,
        llm_provider=stage3_service,
        dataset_dir=args.dataset_dir,
        requests_csv_path=args.requests_csv,
        max_validation_retries=1,
    )
    result = pipeline.run(
        case_id=args.case_id,
        campaign_id=args.campaign_id,
        regenerate_stage3=args.regenerate_stage3,
        max_output_tokens=args.max_output_tokens,
    )
    return _serialize_stage3_run(result)


def _cmd_run_progressive(args: argparse.Namespace) -> dict[str, object]:
    """Run Stage 0 -> Stage 1 -> Stage 2 -> Stage 3 progressive pipeline."""
    if args.populate_only:
        pipeline = ProgressiveContextPipelineV3(
            dataset_dir=args.dataset_dir,
            workspace_db_path=args.workspace_db,
            contexts_dir=args.contexts_dir,
            requests_csv_path=args.requests_csv,
        )
        load_result = pipeline.populate_only(campaign_id=args.campaign_id)
        return {
            "populate_only": True,
            "campaign_id": load_result.campaign_id,
            "request_dataset": load_result.request_dataset,
            "already_populated": load_result.already_populated,
            "loaded_at": load_result.loaded_at,
            "row_counts": load_result.row_counts,
        }

    stage1_service = GeminiLLMService(
        model_name=args.stage1_model or args.model,
        timeout_seconds=args.timeout_seconds,
    )
    stage2_service = GeminiStage2ToolLoopService(
        model_name=args.stage2_model or args.model,
        timeout_seconds=args.timeout_seconds,
    )
    stage3_service = GeminiStage3Service(
        model_name=args.stage3_model or args.model,
        timeout_seconds=args.timeout_seconds,
    )
    pipeline = ProgressiveContextPipelineV3(
        dataset_dir=args.dataset_dir,
        workspace_db_path=args.workspace_db,
        contexts_dir=args.contexts_dir,
        stage1_llm_provider=stage1_service,
        stage2_tool_calling_provider=stage2_service,
        stage3_llm_provider=stage3_service,
        requests_csv_path=args.requests_csv,
        stage3_max_validation_retries=1,
    )
    result = pipeline.run(
        campaign_id=args.campaign_id,
        case_id=args.case_id,
        regenerate_stage1=args.regenerate_stage1,
        regenerate_stage2=args.regenerate_stage2,
        regenerate_stage3=args.regenerate_stage3,
        max_tool_rounds=args.max_tool_rounds,
        max_total_tool_calls=args.max_total_tool_calls,
        stage3_max_output_tokens=args.max_output_tokens,
    )
    return _serialize_progressive_result(result)


def main(argv: Sequence[str] | None = None) -> int:
    """Execute the Stage 3 CLI command and emit JSON output to stdout."""
    parser = build_parser()
    args = parser.parse_args(argv)

    try:
        if args.command == "analyze-case":
            payload = _cmd_analyze_case(args)
        elif args.command == "run-progressive":
            payload = _cmd_run_progressive(args)
        else:
            parser.error(f"Unsupported command: {args.command}")
            return 2
    except (
        Stage3ExperimentsError,
        Stage2AdsError,
        Stage1ContextError,
        CampaignPrepError,
    ) as exc:
        safe_msg = sanitize_secret_text(str(exc))
        print(f"{type(exc).__name__}: {safe_msg}", file=sys.stderr)
        return 1
    except Exception as exc:
        safe_msg = sanitize_secret_text(str(exc))
        print(f"{type(exc).__name__}: {safe_msg}", file=sys.stderr)
        return 1

    print(json.dumps(payload, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
