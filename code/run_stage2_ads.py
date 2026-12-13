"""Thin CLI entry point for Stage 2 Advertisement & Performance Analysis and Progressive Pipeline."""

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
    ProgressiveContextPipeline,
    Stage2AdsError,
    Stage2AdsPipeline,
    Stage2PromptBuilder,
    Stage2RunResult,
)


def _add_common_args(parser: argparse.ArgumentParser) -> None:
    parser.add_argument(
        "--dataset-dir",
        default="dataset",
        help="Path to the dataset directory containing sample_marketing_requests.csv and media/ (default: dataset).",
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
        default=180.0,
        help="HTTP timeout in seconds for Gemini requests (default: 180.0).",
    )
    parser.add_argument(
        "--max-output-tokens",
        type=int,
        default=24576,
        help="Max output token budget for Stage 2 generation (default: 24576).",
    )
    parser.add_argument(
        "--max-tool-rounds",
        type=int,
        default=DEFAULT_MAX_TOOL_ROUNDS,
        help=f"Maximum tool-calling rounds for Stage 2 (default: {DEFAULT_MAX_TOOL_ROUNDS}).",
    )
    parser.add_argument(
        "--max-total-tool-calls",
        type=int,
        default=DEFAULT_MAX_TOTAL_TOOL_CALLS,
        help=f"Maximum total tool calls across Stage 2 rounds (default: {DEFAULT_MAX_TOTAL_TOOL_CALLS}).",
    )
    parser.add_argument(
        "--regenerate-stage2",
        action="store_true",
        help="Re-run Stage 2 and replace any existing Stage 2 section while preserving Stage 1 byte-for-byte.",
    )


def build_parser() -> argparse.ArgumentParser:
    """Build the command-line argument parser for Stage 2 and progressive pipeline operations."""
    parser = argparse.ArgumentParser(
        prog="stage2-ads",
        description=(
            "Stage 2: Advertisement and Performance Analysis CLI "
            "(sample_marketing_requests.csv only; read-only tools; non-decision analytical context)."
        ),
    )
    subparsers = parser.add_subparsers(dest="command", required=True)

    analyze_parser = subparsers.add_parser(
        "analyze-case",
        help=(
            "Run Stage 2 advertisement & performance analysis on an existing Stage 1 case "
            "context file and atomically append the Stage 2 section."
        ),
    )
    _add_common_args(analyze_parser)

    progressive_parser = subparsers.add_parser(
        "run-progressive",
        help=(
            "Run the resume-safe progressive pipeline (Stage 0 foundation -> Stage 1 -> Stage 2) "
            "for a sample campaign case from sample_marketing_requests.csv."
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
        "--regenerate-stage1",
        action="store_true",
        help="Re-run Stage 1 and overwrite an existing Stage 1 context file before Stage 2.",
    )

    return parser


def _serialize_stage2_result(result: Stage2RunResult) -> dict[str, object]:
    append = result.context_append
    return {
        "campaign_id": result.campaign_id,
        "case_id": result.case_id,
        "as_of": result.as_of,
        "output_path": str(append.output_path),
        "already_present": append.already_present,
        "replaced_existing_stage2": append.replaced_existing_stage2,
        "skipped_llm": result.skipped_llm,
        "generated_at": append.generated_at,
        "stage1_sha256_before": append.stage1_sha256_before,
        "stage1_sha256_after": append.stage1_sha256_after,
        "cited_source_ids_count": len(append.cited_source_ids),
        "provider_name": result.provider_name,
        "model_name": result.model_name,
        "rounds_completed": result.rounds_completed,
        "tool_calls_count": len(result.tool_call_trace),
        "assets_inspected": list(result.assets_inspected),
        "assets_metadata_inspected": list(result.assets_metadata_inspected),
        "assets_visually_inspected": list(result.assets_visually_inspected),
        "input_tokens": result.input_tokens,
        "output_tokens": result.output_tokens,
        "thoughts_tokens": result.thoughts_tokens,
        "tool_use_prompt_tokens": result.tool_use_prompt_tokens,
        "total_tokens": result.total_tokens,
    }


def _cmd_analyze_case(args: argparse.Namespace) -> dict[str, object]:
    tool_service = GeminiStage2ToolLoopService(
        model_name=args.model,
        timeout_seconds=args.timeout_seconds,
    )
    pipeline = Stage2AdsPipeline(
        dataset_dir=args.dataset_dir,
        workspace_db_path=args.workspace_db,
        contexts_dir=args.contexts_dir,
        tool_calling_provider=tool_service,
        prompt_builder=Stage2PromptBuilder(max_output_tokens=args.max_output_tokens),
    )
    result = pipeline.run(
        case_id=args.case_id,
        campaign_id=args.campaign_id,
        regenerate_stage2=args.regenerate_stage2,
        max_tool_rounds=args.max_tool_rounds,
        max_total_tool_calls=args.max_total_tool_calls,
    )
    return _serialize_stage2_result(result)


def _cmd_run_progressive(args: argparse.Namespace) -> dict[str, object]:
    stage1_service = GeminiLLMService(
        model_name=args.stage1_model or args.model,
        timeout_seconds=args.timeout_seconds,
    )
    stage2_service = GeminiStage2ToolLoopService(
        model_name=args.stage2_model or args.model,
        timeout_seconds=args.timeout_seconds,
    )
    stage2_pipeline = Stage2AdsPipeline(
        dataset_dir=args.dataset_dir,
        workspace_db_path=args.workspace_db,
        contexts_dir=args.contexts_dir,
        tool_calling_provider=stage2_service,
        prompt_builder=Stage2PromptBuilder(max_output_tokens=args.max_output_tokens),
    )
    pipeline = ProgressiveContextPipeline(
        dataset_dir=args.dataset_dir,
        workspace_db_path=args.workspace_db,
        contexts_dir=args.contexts_dir,
        stage1_llm_provider=stage1_service,
        stage2_pipeline=stage2_pipeline,
    )
    result = pipeline.run(
        campaign_id=args.campaign_id,
        case_id=args.case_id,
        regenerate_stage1=args.regenerate_stage1,
        regenerate_stage2=args.regenerate_stage2,
        max_tool_rounds=args.max_tool_rounds,
        max_total_tool_calls=args.max_total_tool_calls,
    )
    return {
        "campaign_id": result.campaign_id,
        "case_id": result.case_id,
        "as_of": result.as_of,
        "already_populated": result.workspace_load.already_populated,
        "goal_path": str(result.foundation.goal_path),
        "policies_path": str(result.foundation.policies_path),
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
        "stage2": _serialize_stage2_result(result.stage2_result),
    }


def main(argv: Sequence[str] | None = None) -> int:
    """Execute the Stage 2 CLI command and emit JSON output to stdout."""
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
    except (Stage2AdsError, Stage1ContextError, CampaignPrepError) as exc:
        print(f"{type(exc).__name__}: {exc}", file=sys.stderr)
        return 1

    print(json.dumps(payload, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
