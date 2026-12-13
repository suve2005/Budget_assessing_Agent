"""CLI entry point for Stage 4 Final Investment Decision, Progressive V4, and Batch Evaluation."""

from __future__ import annotations

import argparse
from collections.abc import Sequence
import json
from pathlib import Path
import sys
from typing import Any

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
    GeminiStage3Service,
    Stage3ExperimentsError,
)
from stage4_decision import (  # noqa: E402
    DEFAULT_MAX_OUTPUT_TOKENS,
    BatchEvaluationRunner,
    GeminiStage4Service,
    ProgressiveContextPipelineV4,
    Stage4DecisionError,
    Stage4DecisionPipeline,
    sanitize_secret_text,
)


def _add_shared_llm_args(parser: argparse.ArgumentParser) -> None:
    parser.add_argument(
        "--model",
        default=None,
        help=(
            "Gemini model identifier (default: GEMINI_MODEL from environment/.env, "
            f"else {DEFAULT_GEMINI_MODEL})."
        ),
    )
    parser.add_argument(
        "--max-retries",
        type=int,
        default=4,
        help="Maximum transient retry attempts for 429/5xx errors (default: 4).",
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
            "Optional max output token budget for Stage 4 "
            f"(default: STAGE4_MAX_OUTPUT_TOKENS env var or {DEFAULT_MAX_OUTPUT_TOKENS})."
        ),
    )
    parser.add_argument(
        "--json",
        action="store_true",
        help="Emit structured JSON output to stdout.",
    )


def build_parser() -> argparse.ArgumentParser:
    """Build the command-line argument parser for Stage 4 decision and batch evaluation."""
    parser = argparse.ArgumentParser(
        prog="stage4-decision",
        description="Stage 4: Final Investment Decision, Progressive V4, and Batch Evaluation CLI.",
    )
    subparsers = parser.add_subparsers(dest="command", required=True)

    # 1. decide-case
    p_decide = subparsers.add_parser(
        "decide-case",
        help="Run Stage 4 Final Investment Decision for a single case in the workspace DB.",
    )
    p_decide.add_argument(
        "--workspace-db",
        default=str(DEFAULT_WORKSPACE_DB_PATH),
        help=f"Target SQLite workspace path (default: {DEFAULT_WORKSPACE_DB_PATH.as_posix()}).",
    )
    p_decide.add_argument(
        "--contexts-dir",
        default=str(DEFAULT_CONTEXTS_DIR),
        help=f"Directory for foundation and case contexts (default: {DEFAULT_CONTEXTS_DIR.as_posix()}).",
    )
    p_decide.add_argument("--campaign-id", default=None, help="Optional campaign_id filter.")
    p_decide.add_argument("--case-id", default=None, help="Optional case_id (default: first case).")
    p_decide.add_argument(
        "--require-prior-stages",
        action="store_true",
        help="Require validated Stage 1+2+3 context on disk before appending Stage 4.",
    )
    p_decide.add_argument(
        "--regenerate-stage4",
        action="store_true",
        help="Replace an existing Stage 4 section if present.",
    )
    p_decide.add_argument(
        "--no-write-context",
        action="store_true",
        help="Do not write/append Stage 4 Markdown to workspace/contexts/{case_id}.md.",
    )
    _add_shared_llm_args(p_decide)

    # 2. run-progressive
    p_prog = subparsers.add_parser(
        "run-progressive",
        help="Run full Stage 0 -> 1 -> 2 -> 3 -> 4 progressive pipeline for a single case.",
    )
    p_prog.add_argument(
        "--dataset-dir",
        default="dataset",
        help="Path to the dataset directory (default: dataset).",
    )
    p_prog.add_argument(
        "--requests-csv",
        default=None,
        help="Optional explicit path to a requests CSV file.",
    )
    p_prog.add_argument(
        "--workspace-db",
        default=str(DEFAULT_WORKSPACE_DB_PATH),
        help=f"Target SQLite workspace path (default: {DEFAULT_WORKSPACE_DB_PATH.as_posix()}).",
    )
    p_prog.add_argument(
        "--contexts-dir",
        default=str(DEFAULT_CONTEXTS_DIR),
        help=f"Directory for foundation and case contexts (default: {DEFAULT_CONTEXTS_DIR.as_posix()}).",
    )
    p_prog.add_argument("--campaign-id", default=None, help="Optional campaign_id.")
    p_prog.add_argument("--case-id", default=None, help="Optional case_id.")
    p_prog.add_argument("--regenerate-stage1", action="store_true", help="Regenerate Stage 1 (cascades to 2, 3, 4).")
    p_prog.add_argument("--regenerate-stage2", action="store_true", help="Regenerate Stage 2 (cascades to 3, 4).")
    p_prog.add_argument("--regenerate-stage3", action="store_true", help="Regenerate Stage 3 (cascades to 4).")
    p_prog.add_argument("--regenerate-stage4", action="store_true", help="Regenerate Stage 4 only.")
    p_prog.add_argument(
        "--max-tool-rounds",
        type=int,
        default=DEFAULT_MAX_TOOL_ROUNDS,
        help=f"Max Stage 2 tool rounds (default: {DEFAULT_MAX_TOOL_ROUNDS}).",
    )
    p_prog.add_argument(
        "--max-total-tool-calls",
        type=int,
        default=DEFAULT_MAX_TOTAL_TOOL_CALLS,
        help=f"Max Stage 2 total tool calls (default: {DEFAULT_MAX_TOTAL_TOOL_CALLS}).",
    )
    _add_shared_llm_args(p_prog)

    # 3. evaluate
    p_eval = subparsers.add_parser(
        "evaluate",
        help="Run batch evaluation across a requests CSV, generating output.csv, evaluation.md, and usage_report.md.",
    )
    p_eval.add_argument(
        "--dataset-dir",
        default="dataset",
        help="Path to the dataset directory (default: dataset).",
    )
    p_eval.add_argument(
        "--requests-csv",
        default="dataset/marketing_requests.csv",
        help="Path to input marketing requests CSV (default: dataset/marketing_requests.csv).",
    )
    p_eval.add_argument(
        "--output-csv",
        default="output.csv",
        help="Path to write scored output CSV (default: output.csv).",
    )
    p_eval.add_argument(
        "--evaluation-md",
        default="evaluation/evaluation.md",
        help="Path to write per-case evaluation verdicts (default: evaluation/evaluation.md).",
    )
    p_eval.add_argument(
        "--usage-report-md",
        default="evaluation/usage_report.md",
        help="Path to write full-run token & cost report (default: evaluation/usage_report.md).",
    )
    p_eval.add_argument(
        "--contexts-dir",
        default=str(DEFAULT_CONTEXTS_DIR),
        help=f"Directory for foundation and case contexts (default: {DEFAULT_CONTEXTS_DIR.as_posix()}).",
    )
    p_eval.add_argument(
        "--mode",
        choices=("fast_stage4", "progressive"),
        default="fast_stage4",
        help="Execution mode: fast_stage4 (1 LLM call/case) or progressive (full 4 stages).",
    )
    p_eval.add_argument(
        "--max-workers",
        type=int,
        default=4,
        help="Maximum concurrent worker threads (default: 4).",
    )
    p_eval.add_argument(
        "--resume",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Resume from JSONL checkpoints if present (default: --resume).",
    )
    p_eval.add_argument(
        "--ground-truth",
        default=None,
        help="Optional ground-truth CSV (e.g. dataset/sample_output.csv) for accuracy reporting.",
    )
    _add_shared_llm_args(p_eval)

    return parser


def _emit(payload: dict[str, Any], *, as_json: bool) -> None:
    if as_json:
        print(json.dumps(payload, indent=2, ensure_ascii=False))
    else:
        for k, v in payload.items():
            print(f"{k}: {v}")


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)

    try:
        if args.command == "decide-case":
            llm = GeminiStage4Service(
                model_name=args.model,
                max_retries=args.max_retries,
                timeout_seconds=args.timeout_seconds,
            )
            pipe = Stage4DecisionPipeline(
                workspace_db_path=args.workspace_db,
                contexts_dir=args.contexts_dir,
                llm_provider=llm,
            )
            res = pipe.run(
                case_id=args.case_id,
                campaign_id=args.campaign_id,
                regenerate_stage4=args.regenerate_stage4,
                require_prior_stages=args.require_prior_stages,
                write_context=not args.no_write_context,
                max_output_tokens=args.max_output_tokens,
            )
            _emit(
                {
                    "status": "ok",
                    "case_id": res.case_id,
                    "campaign_id": res.campaign_id,
                    "verdict": res.verdict.verdict,
                    "allocations": [a.to_output_dict() for a in res.record.allocations],
                    "unallocated_budget_usd": res.record.unallocated_budget_usd,
                    "context_path": str(res.context_append.output_path) if res.context_append else None,
                    "model_name": res.model_name,
                    "total_tokens": res.total_tokens,
                },
                as_json=args.json or True,
            )
            return 0

        if args.command == "run-progressive":
            s1_llm = GeminiLLMService(model_name=args.model, timeout_seconds=args.timeout_seconds)
            s2_llm = GeminiStage2ToolLoopService(model_name=args.model, timeout_seconds=args.timeout_seconds)
            s3_llm = GeminiStage3Service(
                model_name=args.model,
                max_retries=args.max_retries,
                timeout_seconds=args.timeout_seconds,
            )
            s4_llm = GeminiStage4Service(
                model_name=args.model,
                max_retries=args.max_retries,
                timeout_seconds=args.timeout_seconds,
            )
            prog = ProgressiveContextPipelineV4(
                dataset_dir=args.dataset_dir,
                workspace_db_path=args.workspace_db,
                contexts_dir=args.contexts_dir,
                stage1_llm_provider=s1_llm,
                stage2_tool_calling_provider=s2_llm,
                stage3_llm_provider=s3_llm,
                stage4_llm_provider=s4_llm,
                requests_csv_path=args.requests_csv,
            )
            res = prog.run(
                campaign_id=args.campaign_id,
                case_id=args.case_id,
                regenerate_stage1=args.regenerate_stage1,
                regenerate_stage2=args.regenerate_stage2,
                regenerate_stage3=args.regenerate_stage3,
                regenerate_stage4=args.regenerate_stage4,
                max_tool_rounds=args.max_tool_rounds,
                max_total_tool_calls=args.max_total_tool_calls,
                stage4_max_output_tokens=args.max_output_tokens,
            )
            s4 = res.stage4_result
            _emit(
                {
                    "status": "ok",
                    "case_id": res.case_id,
                    "campaign_id": res.campaign_id,
                    "stage1_skipped": res.stage1_skipped,
                    "stage2_skipped": res.stage2_skipped,
                    "stage3_skipped": res.stage3_skipped,
                    "verdict": s4.verdict.verdict,
                    "allocations": [a.to_output_dict() for a in s4.record.allocations],
                    "unallocated_budget_usd": s4.record.unallocated_budget_usd,
                    "context_path": str(s4.context_append.output_path) if s4.context_append else None,
                },
                as_json=args.json or True,
            )
            return 0

        if args.command == "evaluate":
            runner = BatchEvaluationRunner(
                dataset_dir=args.dataset_dir,
                requests_csv=args.requests_csv,
                output_csv=args.output_csv,
                evaluation_md=args.evaluation_md,
                usage_report_md=args.usage_report_md,
                contexts_dir=args.contexts_dir,
                mode=args.mode,
                max_workers=args.max_workers,
                resume=args.resume,
                ground_truth_csv=args.ground_truth,
                model_name=args.model,
                max_retries=args.max_retries,
                timeout_seconds=args.timeout_seconds,
            )
            summary = runner.run()
            _emit(
                {
                    "status": "ok",
                    "mode": summary.mode,
                    "total_cases": summary.total_cases,
                    "completed_cases": summary.completed_cases,
                    "passed_cases": summary.passed_cases,
                    "failed_cases": summary.failed_cases,
                    "resumed_cases": summary.resumed_cases,
                    "total_llm_calls": summary.total_llm_calls,
                    "total_tokens": summary.total_tokens,
                    "estimated_cost_usd": summary.estimated_cost_usd,
                    "output_csv": str(summary.output_csv),
                    "evaluation_md": str(summary.evaluation_md),
                    "usage_report_md": str(summary.usage_report_md),
                },
                as_json=args.json or True,
            )
            return 0 if summary.failed_cases == 0 else 1

        parser.error(f"Unknown command: {args.command}")
        return 2

    except (
        CampaignPrepError,
        Stage1ContextError,
        Stage2AdsError,
        Stage3ExperimentsError,
        Stage4DecisionError,
    ) as exc:
        safe_err = sanitize_secret_text(str(exc))
        print(json.dumps({"status": "error", "error": safe_err}, ensure_ascii=False), file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
