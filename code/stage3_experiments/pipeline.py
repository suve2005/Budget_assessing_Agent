"""Stage 3 Experiment Analysis pipeline and resume-safe Stage 0 -> 1 -> 2 -> 3 orchestrator."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from campaign_prep import DEFAULT_WORKSPACE_DB_PATH, initialize_empty_workspace
from stage1_context.agent_initializer import AgentInitializer
from stage1_context.case_selector import CaseSelector
from stage1_context.llm_service import LLMProvider, ensure_complete_finish
from stage1_context.models import (
    DEFAULT_CONTEXTS_DIR,
    AgentFoundation,
    CaseNotFoundError,
    Stage1RunResult,
    WorkspaceLoadResult,
)
from stage1_context.pipeline import Stage1ContextPipeline
from stage2_ads.context_writer import validate_stage1_context_file
from stage2_ads.models import (
    DEFAULT_MAX_CONSECUTIVE_ERROR_ROUNDS,
    DEFAULT_MAX_TOOL_ROUNDS,
    DEFAULT_MAX_TOTAL_TOOL_CALLS,
    Stage2RunResult,
)
from stage2_ads.pipeline import Stage2AdsPipeline
from stage2_ads.tool_loop import Stage2ToolCallingProvider
from stage3_experiments.context_writer import (
    Stage3ContextAppender,
    split_stage1_stage2_stage3,
    split_stage3,
    validate_stage2_context_block,
)
from stage3_experiments.evidence_retriever import Stage3ExperimentRetriever
from stage3_experiments.llm_service import GeminiStage3Service, Stage3LLMProvider
from stage3_experiments.models import (
    ProgressiveRunResultV3,
    Stage3LLMRequest,
    Stage3RunResult,
    Stage3ValidationError,
)
from stage3_experiments.prompt_builder import Stage3PromptBuilder


class Stage3ExperimentsPipeline:
    """Orchestrates Stage 3: Experiment Analysis for a case with prepared Stage 1 + Stage 2 context."""

    def __init__(
        self,
        *,
        workspace_db_path: Path | str = DEFAULT_WORKSPACE_DB_PATH,
        contexts_dir: Path | str = DEFAULT_CONTEXTS_DIR,
        llm_provider: Stage3LLMProvider | Any | None = None,
        dataset_dir: Path | str = Path("dataset"),
        requests_csv_path: Path | str | None = None,
        prompt_builder: Stage3PromptBuilder | None = None,
        context_appender: Stage3ContextAppender | None = None,
        initializer: AgentInitializer | None = None,
        case_selector: CaseSelector | None = None,
        experiment_retriever: Stage3ExperimentRetriever | None = None,
        max_validation_retries: int = 0,
    ) -> None:
        if max_validation_retries < 0:
            raise ValueError("max_validation_retries must be >= 0.")
        self.workspace_db_path: Path = Path(workspace_db_path)
        self.contexts_dir: Path = Path(contexts_dir)
        self.dataset_dir: Path = Path(dataset_dir)
        self.requests_csv_path: Path | None = (
            Path(requests_csv_path) if requests_csv_path is not None else None
        )
        self.max_validation_retries: int = int(max_validation_retries)

        self.initializer: AgentInitializer = initializer or AgentInitializer(
            self.contexts_dir
        )
        self.case_selector: CaseSelector = case_selector or CaseSelector(
            self.workspace_db_path
        )
        self.experiment_retriever: Stage3ExperimentRetriever = (
            experiment_retriever or Stage3ExperimentRetriever(self.workspace_db_path)
        )
        self.prompt_builder: Stage3PromptBuilder = (
            prompt_builder or Stage3PromptBuilder()
        )
        self.context_appender: Stage3ContextAppender = (
            context_appender or Stage3ContextAppender(self.contexts_dir)
        )
        self._llm_provider: Stage3LLMProvider | Any | None = llm_provider

    def initialize_foundation(self) -> AgentFoundation:
        """Initialize GOAL.md and POLICIES.md if missing (never overwriting), then validate and load."""
        init_state = self.initializer.initialize()
        validated = self.initializer.validate_and_load()
        return AgentFoundation(
            goal_path=validated.goal_path,
            policies_path=validated.policies_path,
            goal_markdown=validated.goal_markdown,
            policies_markdown=validated.policies_markdown,
            goal_created=init_state.goal_created,
            policies_created=init_state.policies_created,
        )

    def run(
        self,
        *,
        case_id: str | None = None,
        campaign_id: str | None = None,
        regenerate_stage3: bool = False,
        generated_at: str | None = None,
        max_output_tokens: int | None = None,
    ) -> Stage3RunResult:
        """Run Stage 3 experiment analysis and append atomically to the case context file."""
        # 1. Validate Stage 0 foundation (GOAL.md & POLICIES.md)
        foundation = self.initialize_foundation()

        # 2. Select active case deterministically from workspace DB
        if case_id is None:
            selected_case = self.case_selector.select_first_case(
                campaign_id=campaign_id
            )
        else:
            selected_case = self.case_selector.select_case(case_id)
            if campaign_id is not None and selected_case.campaign_id != campaign_id:
                raise CaseNotFoundError(
                    f"Case '{case_id}' belongs to campaign '{selected_case.campaign_id}', "
                    f"not requested campaign '{campaign_id}'."
                )

        # 3. Retrieve deterministic Stage 3 experiment evidence (as_of-filtered, active-case isolated)
        stage3_evidence = self.experiment_retriever.retrieve_for_case(
            selected_case.case_id
        )
        case_evidence = stage3_evidence.case_evidence

        # 4. Validate Stage 1 and Stage 2 prerequisites on disk
        target_path = self.context_appender.target_path(selected_case.case_id)
        validate_stage1_context_file(
            target_path,
            expected_case_id=stage3_evidence.case_id,
            expected_as_of=stage3_evidence.as_of,
            valid_source_ids=case_evidence.valid_source_ids,
        )
        full_content = target_path.read_text(encoding="utf-8")
        prefix_only, existing_stage3 = split_stage3(full_content)
        _, stage2_block, _ = split_stage1_stage2_stage3(full_content)
        validate_stage2_context_block(
            stage2_block,
            expected_case_id=stage3_evidence.case_id,
            expected_as_of=stage3_evidence.as_of,
        )

        # 5. Idempotent resume: skip LLM if Stage 3 already present and not regenerating
        if existing_stage3 is not None and not regenerate_stage3:
            existing_append = self.context_appender.inspect_existing_stage3(
                stage3_evidence
            )
            assert existing_append is not None
            return Stage3RunResult(
                campaign_id=stage3_evidence.campaign_id,
                case_id=stage3_evidence.case_id,
                as_of=stage3_evidence.as_of,
                context_append=existing_append,
                skipped_llm=True,
                model_name=None,
                provider_name=None,
                input_tokens=None,
                output_tokens=None,
                thoughts_tokens=None,
                tool_use_prompt_tokens=None,
                total_tokens=None,
                foundation=foundation,
            )

        # 6. Build 6-part Stage 3 prompt (using Stage 1 + Stage 2 prefix cleanly stripped of Stage 3)
        llm_request = self.prompt_builder.build(
            foundation=foundation,
            accumulated_context_markdown=prefix_only,
            stage3_evidence=stage3_evidence,
            max_output_tokens=max_output_tokens,
        )

        # 7-9. Invoke LLM provider, verify finish_reason, validate & atomically append
        # (with optional bounded validation-repair retry when max_validation_retries > 0).
        provider = (
            self._llm_provider
            if self._llm_provider is not None
            else GeminiStage3Service()
        )
        current_request = llm_request
        for validation_attempt in range(self.max_validation_retries + 1):
            llm_response = provider.generate(current_request)

            # 8. Defensive finish_reason completeness guard
            ensure_complete_finish(
                llm_response.finish_reason,
                model_name=llm_response.model_name,
                input_tokens=llm_response.input_tokens,
                output_tokens=llm_response.output_tokens,
                thoughts_tokens=llm_response.thoughts_tokens,
                total_tokens=llm_response.total_tokens,
                max_output_tokens=current_request.max_output_tokens,
            )

            # 9. Validate Stage 3 Markdown and atomically append while preserving Stage 1+2 byte-for-byte
            try:
                append_result = self.context_appender.append_stage3(
                    stage3_evidence,
                    llm_response,
                    regenerate_stage3=regenerate_stage3,
                    generated_at=generated_at,
                )
                break
            except Stage3ValidationError as exc:
                if validation_attempt >= self.max_validation_retries:
                    raise
                reasons_bullets = "\n".join(
                    f"- {reason}" for reason in (exc.reasons or (str(exc),))
                )
                repair_suffix = (
                    "\n\n## VALIDATION REPAIR INSTRUCTIONS (MANDATORY)\n"
                    "Your previous Stage 3 draft failed automated validation for the following "
                    "exact reason(s):\n"
                    f"{reasons_bullets}\n\n"
                    "Regenerate the complete 9-subsection Stage 3 Markdown from scratch, "
                    "fixing every listed violation strictly. Do NOT echo causal verbs when "
                    "challenging Stage 2 hypotheses, do NOT use prescriptive unallocated-budget "
                    "phrasing (`must/should/will remain unallocated`), and preserve all 9 exact "
                    "`###` headings in order."
                )
                current_request = Stage3LLMRequest(
                    system_instruction=llm_request.system_instruction,
                    user_prompt=llm_request.user_prompt + repair_suffix,
                    temperature=llm_request.temperature,
                    max_output_tokens=llm_request.max_output_tokens,
                    timeout_seconds=llm_request.timeout_seconds,
                )

        return Stage3RunResult(
            campaign_id=stage3_evidence.campaign_id,
            case_id=stage3_evidence.case_id,
            as_of=stage3_evidence.as_of,
            context_append=append_result,
            skipped_llm=False,
            model_name=llm_response.model_name,
            provider_name=llm_response.provider_name,
            input_tokens=llm_response.input_tokens,
            output_tokens=llm_response.output_tokens,
            thoughts_tokens=llm_response.thoughts_tokens,
            tool_use_prompt_tokens=None,
            total_tokens=llm_response.total_tokens,
            foundation=foundation,
        )


class ProgressiveContextPipelineV3:
    """Resume-safe progressive orchestrator: Stage 0 (Foundation) -> Stage 1 -> Stage 2 -> Stage 3."""

    def __init__(
        self,
        *,
        dataset_dir: Path | str = Path("dataset"),
        workspace_db_path: Path | str = DEFAULT_WORKSPACE_DB_PATH,
        contexts_dir: Path | str = DEFAULT_CONTEXTS_DIR,
        stage1_llm_provider: LLMProvider | Any | None = None,
        stage2_tool_calling_provider: Stage2ToolCallingProvider | Any | None = None,
        stage3_llm_provider: Stage3LLMProvider | Any | None = None,
        stage1_pipeline: Stage1ContextPipeline | None = None,
        stage2_pipeline: Stage2AdsPipeline | None = None,
        stage3_pipeline: Stage3ExperimentsPipeline | None = None,
        requests_csv_path: Path | str | None = None,
        stage3_max_validation_retries: int = 0,
    ) -> None:
        self.dataset_dir: Path = Path(dataset_dir)
        self.workspace_db_path: Path = Path(workspace_db_path)
        self.contexts_dir: Path = Path(contexts_dir)
        self.requests_csv_path: Path | None = (
            Path(requests_csv_path) if requests_csv_path is not None else None
        )

        self.stage1_pipeline: Stage1ContextPipeline = (
            stage1_pipeline
            or Stage1ContextPipeline(
                dataset_dir=self.dataset_dir,
                workspace_db_path=self.workspace_db_path,
                contexts_dir=self.contexts_dir,
                llm_provider=stage1_llm_provider,
            )
        )
        self.stage2_pipeline: Stage2AdsPipeline = (
            stage2_pipeline
            or Stage2AdsPipeline(
                dataset_dir=self.dataset_dir,
                workspace_db_path=self.workspace_db_path,
                contexts_dir=self.contexts_dir,
                tool_calling_provider=stage2_tool_calling_provider,
            )
        )
        self.stage3_pipeline: Stage3ExperimentsPipeline = (
            stage3_pipeline
            or Stage3ExperimentsPipeline(
                dataset_dir=self.dataset_dir,
                workspace_db_path=self.workspace_db_path,
                contexts_dir=self.contexts_dir,
                llm_provider=stage3_llm_provider,
                requests_csv_path=self.requests_csv_path,
                max_validation_retries=stage3_max_validation_retries,
            )
        )

    def populate_only(
        self,
        *,
        campaign_id: str | None = None,
        loaded_at: str | None = None,
    ) -> WorkspaceLoadResult:
        """Initialize foundation and populate the workspace SQLite DB without any LLM calls."""
        if not self.workspace_db_path.exists():
            initialize_empty_workspace(self.workspace_db_path)
        self.stage1_pipeline.initialize_foundation()
        return self.stage1_pipeline.populate_only(
            campaign_id=campaign_id,
            loaded_at=loaded_at,
        )

    def run(
        self,
        *,
        campaign_id: str | None = None,
        case_id: str | None = None,
        regenerate_stage1: bool = False,
        regenerate_stage2: bool = False,
        regenerate_stage3: bool = False,
        loaded_at: str | None = None,
        stage1_generated_at: str | None = None,
        stage2_generated_at: str | None = None,
        stage3_generated_at: str | None = None,
        max_tool_rounds: int = DEFAULT_MAX_TOOL_ROUNDS,
        max_total_tool_calls: int = DEFAULT_MAX_TOTAL_TOOL_CALLS,
        max_consecutive_error_rounds: int = DEFAULT_MAX_CONSECUTIVE_ERROR_ROUNDS,
        stage3_max_output_tokens: int | None = None,
    ) -> ProgressiveRunResultV3:
        """Execute Stage 0 -> Stage 1 -> Stage 2 -> Stage 3 with strict resume-safe skipping."""
        # Stage 0: Permanent foundation initialization & validation
        foundation = self.stage1_pipeline.initialize_foundation()

        # Populate single-campaign workspace (idempotent)
        workspace_load = self.stage1_pipeline.populate_only(
            campaign_id=campaign_id,
            loaded_at=loaded_at,
        )

        # Select target case deterministically within active campaign
        if case_id is None:
            selected_case = self.stage1_pipeline.case_selector.select_first_case(
                campaign_id=workspace_load.campaign_id
            )
        else:
            selected_case = self.stage1_pipeline.case_selector.select_case(case_id)
            if selected_case.campaign_id != workspace_load.campaign_id:
                raise CaseNotFoundError(
                    f"Case '{case_id}' belongs to campaign '{selected_case.campaign_id}', "
                    f"not active campaign '{workspace_load.campaign_id}'."
                )

        target_path = self.stage3_pipeline.context_appender.target_path(
            selected_case.case_id
        )

        # Stage 1 (resume-safe): never call Stage 1 when already valid and not regenerate_stage1
        stage1_result: Stage1RunResult | None = None
        if (
            target_path.is_file()
            and target_path.stat().st_size > 0
            and not regenerate_stage1
        ):
            validate_stage1_context_file(
                target_path,
                expected_case_id=selected_case.case_id,
                expected_as_of=selected_case.as_of,
            )
            stage1_skipped = True
        else:
            stage1_result = self.stage1_pipeline.run(
                campaign_id=workspace_load.campaign_id,
                case_id=selected_case.case_id,
                regenerate=regenerate_stage1,
                loaded_at=loaded_at,
                generated_at=stage1_generated_at,
            )
            stage1_skipped = False

        # Stage 2 (resume-safe): never call Stage 2 when already valid and not regenerate_stage2
        stage2_result: Stage2RunResult | None = None
        stage2_already_valid = False
        if not regenerate_stage1 and not regenerate_stage2 and target_path.is_file():
            content = target_path.read_text(encoding="utf-8")
            _, existing_stage2, _ = split_stage1_stage2_stage3(content)
            if existing_stage2 is not None:
                validate_stage2_context_block(
                    existing_stage2,
                    expected_case_id=selected_case.case_id,
                    expected_as_of=selected_case.as_of,
                )
                stage2_already_valid = True

        if stage2_already_valid:
            stage2_skipped = True
        else:
            stage2_result = self.stage2_pipeline.run(
                case_id=selected_case.case_id,
                campaign_id=workspace_load.campaign_id,
                regenerate_stage2=regenerate_stage2,
                generated_at=stage2_generated_at,
                max_tool_rounds=max_tool_rounds,
                max_total_tool_calls=max_total_tool_calls,
                max_consecutive_error_rounds=max_consecutive_error_rounds,
            )
            stage2_skipped = stage2_result.skipped_llm

        # Stage 3 (resume-safe): append Stage 3 if missing or regenerate_stage3=True
        stage3_result = self.stage3_pipeline.run(
            case_id=selected_case.case_id,
            campaign_id=workspace_load.campaign_id,
            regenerate_stage3=regenerate_stage3,
            generated_at=stage3_generated_at,
            max_output_tokens=stage3_max_output_tokens,
        )

        return ProgressiveRunResultV3(
            campaign_id=workspace_load.campaign_id,
            case_id=selected_case.case_id,
            as_of=selected_case.as_of,
            foundation=foundation,
            stage1_skipped=stage1_skipped,
            stage1_result=stage1_result if not stage1_skipped else None,
            stage2_skipped=stage2_skipped,
            stage2_result=stage2_result if not stage2_skipped else None,
            stage3_result=stage3_result,
            workspace_load=workspace_load,
        )


__all__ = [
    "Stage3ExperimentsPipeline",
    "ProgressiveContextPipelineV3",
]
