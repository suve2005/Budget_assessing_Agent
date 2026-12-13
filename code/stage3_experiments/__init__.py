"""Stage 3 Experiment Analysis package.

Public API for Stage 3: deterministic experiment retrieval, 6-part prompt building,
Gemini LLM service, context validation & atomic append, and progressive pipeline orchestration.
"""

from stage3_experiments.context_writer import (
    Stage3ContextAppender,
    Stage3ContextValidator,
    split_stage1_stage2_stage3,
    split_stage3,
    validate_stage2_context_block,
)
from stage3_experiments.evidence_retriever import (
    Stage3ExperimentRetriever,
    retrieve_experiment_evidence_for_case,
)
from stage3_experiments.llm_service import (
    GeminiStage3Service,
    Stage3LLMProvider,
    sanitize_secret_text,
)
from stage3_experiments.models import (
    DEFAULT_MAX_OUTPUT_TOKENS,
    DEFAULT_STAGE3_MAX_OUTPUT_TOKENS_ENV_VAR,
    REQUIRED_STAGE3_SUBSECTIONS,
    STAGE3_HEADING,
    ComparisonStatus,
    ExperimentArmView,
    ExperimentGroupView,
    ExperimentMetricComparison,
    ExperimentStatus,
    OutcomeStatus,
    ProgressiveRunResultV3,
    Stage2ContextInvalidError,
    Stage2ContextMissingError,
    Stage3AppendResult,
    Stage3ContextWriteError,
    Stage3EvidenceBundle,
    Stage3ExperimentsError,
    Stage3LLMRequest,
    Stage3LLMResponse,
    Stage3RunResult,
    Stage3ValidationError,
    Stage3ValidationResult,
)
from stage3_experiments.pipeline import (
    ProgressiveContextPipelineV3,
    Stage3ExperimentsPipeline,
)
from stage3_experiments.prompt_builder import Stage3PromptBuilder

__all__ = [
    # Constants
    "STAGE3_HEADING",
    "REQUIRED_STAGE3_SUBSECTIONS",
    "DEFAULT_MAX_OUTPUT_TOKENS",
    "DEFAULT_STAGE3_MAX_OUTPUT_TOKENS_ENV_VAR",
    # Type aliases
    "OutcomeStatus",
    "ComparisonStatus",
    "ExperimentStatus",
    # Exceptions
    "Stage3ExperimentsError",
    "Stage2ContextMissingError",
    "Stage2ContextInvalidError",
    "Stage3ValidationError",
    "Stage3ContextWriteError",
    # Domain models
    "ExperimentArmView",
    "ExperimentMetricComparison",
    "ExperimentGroupView",
    "Stage3EvidenceBundle",
    "Stage3ValidationResult",
    "Stage3AppendResult",
    "Stage3RunResult",
    "Stage3LLMRequest",
    "Stage3LLMResponse",
    "ProgressiveRunResultV3",
    # Retrieval
    "Stage3ExperimentRetriever",
    "retrieve_experiment_evidence_for_case",
    # Prompt
    "Stage3PromptBuilder",
    # LLM
    "Stage3LLMProvider",
    "GeminiStage3Service",
    "sanitize_secret_text",
    # Validation & Append
    "split_stage3",
    "split_stage1_stage2_stage3",
    "validate_stage2_context_block",
    "Stage3ContextValidator",
    "Stage3ContextAppender",
    # Pipeline
    "Stage3ExperimentsPipeline",
    "ProgressiveContextPipelineV3",
]
