"""Stage 4 Final Investment Decision & Final Evaluation package."""

from __future__ import annotations

from stage4_decision.context_writer import (
    Stage4ContextAppender,
    split_stage4,
    split_stages_1234,
    validate_stage3_context_block,
)
from stage4_decision.decision_engine import Stage4DecisionEngine
from stage4_decision.llm_service import (
    GeminiStage4Service,
    Stage4LLMProvider,
    sanitize_secret_text,
)
from stage4_decision.models import (
    DEFAULT_MAX_OUTPUT_TOKENS,
    DEFAULT_STAGE4_MAX_OUTPUT_TOKENS_ENV_VAR,
    OUTPUT_CSV_COLUMNS,
    REQUIRED_STAGE4_SUBSECTIONS,
    STAGE4_HEADING,
    VALID_METRIC_STATUSES,
    AllocationItem,
    AnalyzedComparisonSeed,
    BatchEvalSummary,
    CaseEvaluationVerdict,
    DecisionMetricItem,
    DeterministicDecisionPlan,
    EvaluationMode,
    ExcludedCandidateRecord,
    PendingEvidenceItem,
    ProgressiveRunResultV4,
    Stage3ContextInvalidError,
    Stage3ContextMissingError,
    Stage4AppendResult,
    Stage4ContextWriteError,
    Stage4DecisionError,
    Stage4DecisionRecord,
    Stage4LLMRequest,
    Stage4LLMResponse,
    Stage4RunResult,
    Stage4ValidationError,
    Stage4ValidationResult,
    VideoSegmentSummary,
    format_csv_number,
    format_usd_number,
)
from stage4_decision.pipeline import (
    BatchEvaluationRunner,
    ProgressiveContextPipelineV4,
    Stage4DecisionPipeline,
)
from stage4_decision.prompt_builder import (
    Stage4PromptBuilder,
    parse_llm_json_payload,
    render_stage4_markdown,
)
from stage4_decision.validator import (
    Stage4DecisionValidator,
    evaluate_case_record,
)

__all__ = [
    # Constants & formatters
    "STAGE4_HEADING",
    "OUTPUT_CSV_COLUMNS",
    "REQUIRED_STAGE4_SUBSECTIONS",
    "VALID_METRIC_STATUSES",
    "DEFAULT_MAX_OUTPUT_TOKENS",
    "DEFAULT_STAGE4_MAX_OUTPUT_TOKENS_ENV_VAR",
    "EvaluationMode",
    "format_usd_number",
    "format_csv_number",
    # Exceptions
    "Stage4DecisionError",
    "Stage4ValidationError",
    "Stage4ContextWriteError",
    "Stage3ContextMissingError",
    "Stage3ContextInvalidError",
    # Domain models
    "AllocationItem",
    "DecisionMetricItem",
    "ExcludedCandidateRecord",
    "PendingEvidenceItem",
    "VideoSegmentSummary",
    "AnalyzedComparisonSeed",
    "DeterministicDecisionPlan",
    "Stage4LLMRequest",
    "Stage4LLMResponse",
    "Stage4DecisionRecord",
    "Stage4ValidationResult",
    "Stage4AppendResult",
    "Stage4RunResult",
    "ProgressiveRunResultV4",
    "CaseEvaluationVerdict",
    "BatchEvalSummary",
    # Decision engine
    "Stage4DecisionEngine",
    # Prompt & renderer
    "Stage4PromptBuilder",
    "parse_llm_json_payload",
    "render_stage4_markdown",
    # LLM service
    "Stage4LLMProvider",
    "GeminiStage4Service",
    "sanitize_secret_text",
    # Validator & evaluator
    "Stage4DecisionValidator",
    "evaluate_case_record",
    # Context writer
    "split_stage4",
    "split_stages_1234",
    "validate_stage3_context_block",
    "Stage4ContextAppender",
    # Pipelines & batch runner
    "Stage4DecisionPipeline",
    "ProgressiveContextPipelineV4",
    "BatchEvaluationRunner",
]
