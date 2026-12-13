"""Stage 2 pipeline and resume-safe Stage 0 -> Stage 1 -> Stage 2 progressive orchestrator."""

from __future__ import annotations

from pathlib import Path

from campaign_prep import DEFAULT_WORKSPACE_DB_PATH
from stage1_context.agent_initializer import AgentInitializer
from stage1_context.brief_processor import CampaignBriefProcessor
from stage1_context.case_selector import CaseSelector
from stage1_context.evidence_retriever import EvidenceRetriever
from stage1_context.llm_service import LLMProvider, ensure_complete_finish
from stage1_context.models import (
    DEFAULT_CONTEXTS_DIR,
    AgentFoundation,
    CaseNotFoundError,
    Stage1RunResult,
    natural_sort_key,
)
from stage1_context.pipeline import Stage1ContextPipeline

from .context_writer import (
    Stage2ContextAppender,
    summarize_asset_inspections,
    validate_stage1_context_file,
)
from .models import (
    DEFAULT_MAX_CONSECUTIVE_ERROR_ROUNDS,
    DEFAULT_MAX_TOOL_ROUNDS,
    DEFAULT_MAX_TOTAL_TOOL_CALLS,
    ProgressiveRunResult,
    Stage2RunResult,
)
from .prompt_builder import Stage2PromptBuilder
from .tool_loop import GeminiStage2ToolLoopService, Stage2ToolCallingProvider
from .tools import Stage2ToolContext, Stage2ToolRegistry


class Stage2AdsPipeline:
    """Orchestrates Stage 2: Advertisement and Performance Analysis for a prepared case."""

    def __init__(
        self,
        *,
        dataset_dir: Path | str = Path("dataset"),
        workspace_db_path: Path | str = DEFAULT_WORKSPACE_DB_PATH,
        contexts_dir: Path | str = DEFAULT_CONTEXTS_DIR,
        tool_calling_provider: Stage2ToolCallingProvider | None = None,
        agent_initializer: AgentInitializer | None = None,
        case_selector: CaseSelector | None = None,
        evidence_retriever: EvidenceRetriever | None = None,
        brief_processor: CampaignBriefProcessor | None = None,
        prompt_builder: Stage2PromptBuilder | None = None,
        context_appender: Stage2ContextAppender | None = None,
    ) -> None:
        self.dataset_dir: Path = Path(dataset_dir)
        self.workspace_db_path: Path = Path(workspace_db_path)
        self.contexts_dir: Path = Path(contexts_dir)

        self.agent_initializer: AgentInitializer = (
            agent_initializer or AgentInitializer(self.contexts_dir)
        )
        self.case_selector: CaseSelector = case_selector or CaseSelector(
            self.workspace_db_path
        )
        self.evidence_retriever: EvidenceRetriever = (
            evidence_retriever or EvidenceRetriever(self.workspace_db_path)
        )
        self.brief_processor: CampaignBriefProcessor = (
            brief_processor or CampaignBriefProcessor(self.workspace_db_path)
        )
        self.prompt_builder: Stage2PromptBuilder = prompt_builder or Stage2PromptBuilder()
        self.context_appender: Stage2ContextAppender = (
            context_appender
            or Stage2ContextAppender(self.contexts_dir, dataset_dir=self.dataset_dir)
        )
        self._tool_calling_provider: Stage2ToolCallingProvider | None = (
            tool_calling_provider
        )

    def initialize_foundation(self) -> AgentFoundation:
        """Initialize GOAL.md and POLICIES.md if missing (never overwriting), then validate and load."""
        init_state = self.agent_initializer.initialize()
        validated = self.agent_initializer.validate_and_load()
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
        regenerate_stage2: bool = False,
        generated_at: str | None = None,
        max_tool_rounds: int = DEFAULT_MAX_TOOL_ROUNDS,
        max_total_tool_calls: int = DEFAULT_MAX_TOTAL_TOOL_CALLS,
        max_consecutive_error_rounds: int = DEFAULT_MAX_CONSECUTIVE_ERROR_ROUNDS,
    ) -> Stage2RunResult:
        """Run Stage 2 advertisement & performance analysis and append atomically to case context."""
        # 1. Permanent foundation (GOAL.md & POLICIES.md)
        foundation = self.initialize_foundation()

        # 2. Select active case from workspace DB
        if case_id is None:
            selected_case = self.case_selector.select_first_case(campaign_id=campaign_id)
        else:
            selected_case = self.case_selector.select_case(case_id)
            if campaign_id is not None and selected_case.campaign_id != campaign_id:
                raise CaseNotFoundError(
                    f"Case '{case_id}' belongs to campaign '{selected_case.campaign_id}', "
                    f"not requested campaign '{campaign_id}'."
                )

        # 3. Retrieve as_of-filtered evidence and relevant campaign brief excerpts
        evidence = self.evidence_retriever.retrieve_case_evidence(selected_case.case_id)
        brief_context = self.brief_processor.extract_for_evidence(evidence)

        # 4. Validate required Stage 1 context file and check resume-safe Stage 2 idempotency
        target_path = self.context_appender.target_path(selected_case.case_id)
        stage1_prefix, existing_stage2 = validate_stage1_context_file(
            target_path,
            expected_case_id=evidence.case.case_id,
            expected_as_of=evidence.case.as_of,
            valid_source_ids=evidence.valid_source_ids,
        )

        if existing_stage2 is not None and not regenerate_stage2:
            existing_append = self.context_appender.inspect_existing_stage2(evidence)
            assert existing_append is not None
            return Stage2RunResult(
                campaign_id=evidence.campaign_id,
                case_id=selected_case.case_id,
                as_of=selected_case.as_of,
                context_append=existing_append,
                skipped_llm=True,
                model_name=None,
                provider_name=None,
                rounds_completed=0,
                tool_call_trace=(),
                assets_inspected=(),
                input_tokens=None,
                output_tokens=None,
                thoughts_tokens=None,
                tool_use_prompt_tokens=None,
                total_tokens=None,
                foundation=foundation,
                assets_metadata_inspected=(),
                assets_visually_inspected=(),
            )

        # 5. Build read-only active-case tool context & registry
        tool_context = Stage2ToolContext(
            evidence=evidence,
            brief_context=brief_context,
            stage1_context_markdown=stage1_prefix,
            dataset_dir=self.dataset_dir,
        )
        tool_registry = Stage2ToolRegistry(tool_context)

        # 6. Build grounded Stage 2 prompt + tool declarations
        llm_request = self.prompt_builder.build(
            foundation=foundation,
            stage1_context_markdown=stage1_prefix,
            evidence=evidence,
            tool_specs=tool_registry.tool_specs(),
            max_tool_rounds=max_tool_rounds,
            max_total_tool_calls=max_total_tool_calls,
            max_consecutive_error_rounds=max_consecutive_error_rounds,
            dataset_dir=self.dataset_dir,
        )

        # 7. Invoke structured tool-calling LLM provider
        provider = (
            self._tool_calling_provider
            if self._tool_calling_provider is not None
            else GeminiStage2ToolLoopService()
        )
        llm_response = provider.run_with_tools(llm_request, tool_registry.execute)

        # 8. Defensive completeness guard before validation/persistence
        ensure_complete_finish(
            llm_response.finish_reason,
            model_name=llm_response.model_name,
            input_tokens=llm_response.input_tokens,
            output_tokens=llm_response.output_tokens,
            thoughts_tokens=llm_response.thoughts_tokens,
            total_tokens=llm_response.total_tokens,
            max_output_tokens=llm_request.max_output_tokens,
        )

        # 9. Aggregate inspected creative assets from trace (metadata vs pixels attached)
        assets_metadata_inspected, assets_visually_inspected = (
            summarize_asset_inspections(llm_response.tool_call_trace)
        )
        inspected_set: set[str] = set(assets_metadata_inspected) | set(
            assets_visually_inspected
        )
        for entry in llm_response.tool_call_trace:
            inspected_set.update(entry.assets_inspected)
        assets_inspected = tuple(sorted(inspected_set, key=natural_sort_key))

        # 10. Validate Stage 2 Markdown and atomically append while preserving Stage 1 byte-for-byte
        append_result = self.context_appender.append_stage2(
            evidence,
            llm_response,
            regenerate_stage2=regenerate_stage2,
            generated_at=generated_at,
            assets_inspected=assets_inspected,
            assets_metadata_inspected=assets_metadata_inspected,
            assets_visually_inspected=assets_visually_inspected,
            dataset_dir=self.dataset_dir,
        )

        return Stage2RunResult(
            campaign_id=evidence.campaign_id,
            case_id=selected_case.case_id,
            as_of=selected_case.as_of,
            context_append=append_result,
            skipped_llm=False,
            model_name=llm_response.model_name,
            provider_name=llm_response.provider_name,
            rounds_completed=llm_response.rounds_completed,
            tool_call_trace=llm_response.tool_call_trace,
            assets_inspected=assets_inspected,
            input_tokens=llm_response.input_tokens,
            output_tokens=llm_response.output_tokens,
            thoughts_tokens=llm_response.thoughts_tokens,
            tool_use_prompt_tokens=llm_response.tool_use_prompt_tokens,
            total_tokens=llm_response.total_tokens,
            foundation=foundation,
            assets_metadata_inspected=assets_metadata_inspected,
            assets_visually_inspected=assets_visually_inspected,
        )


class ProgressiveContextPipeline:
    """Resume-safe progressive orchestrator: Stage 0 (Foundation) -> Stage 1 -> Stage 2."""

    def __init__(
        self,
        *,
        dataset_dir: Path | str = Path("dataset"),
        workspace_db_path: Path | str = DEFAULT_WORKSPACE_DB_PATH,
        contexts_dir: Path | str = DEFAULT_CONTEXTS_DIR,
        stage1_llm_provider: LLMProvider | None = None,
        stage2_tool_calling_provider: Stage2ToolCallingProvider | None = None,
        stage1_pipeline: Stage1ContextPipeline | None = None,
        stage2_pipeline: Stage2AdsPipeline | None = None,
    ) -> None:
        self.dataset_dir: Path = Path(dataset_dir)
        self.workspace_db_path: Path = Path(workspace_db_path)
        self.contexts_dir: Path = Path(contexts_dir)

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

    def run(
        self,
        *,
        campaign_id: str | None = None,
        case_id: str | None = None,
        regenerate_stage1: bool = False,
        regenerate_stage2: bool = False,
        loaded_at: str | None = None,
        stage1_generated_at: str | None = None,
        stage2_generated_at: str | None = None,
        max_tool_rounds: int = DEFAULT_MAX_TOOL_ROUNDS,
        max_total_tool_calls: int = DEFAULT_MAX_TOTAL_TOOL_CALLS,
        max_consecutive_error_rounds: int = DEFAULT_MAX_CONSECUTIVE_ERROR_ROUNDS,
    ) -> ProgressiveRunResult:
        """Execute Stage 0 -> Stage 1 (resume-safe) -> Stage 2 (resume-safe) for one sample case."""
        # Stage 0: Permanent foundation initialization & validation
        foundation = self.stage1_pipeline.initialize_foundation()

        # Populate single-campaign workspace (sample_marketing_requests.csv only; idempotent)
        workspace_load = self.stage1_pipeline.populate_only(
            campaign_id=campaign_id,
            loaded_at=loaded_at,
        )

        # Select target case within active campaign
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

        # Stage 1 (resume-safe): reuse valid existing Stage 1 context unless regenerate_stage1=True
        target_path = self.stage2_pipeline.context_appender.target_path(
            selected_case.case_id
        )
        stage1_result: Stage1RunResult | None = None
        if (
            target_path.exists()
            and target_path.is_file()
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

        # Stage 2 (resume-safe): append Stage 2 if missing or regenerate_stage2=True
        stage2_result = self.stage2_pipeline.run(
            case_id=selected_case.case_id,
            campaign_id=workspace_load.campaign_id,
            regenerate_stage2=regenerate_stage2,
            generated_at=stage2_generated_at,
            max_tool_rounds=max_tool_rounds,
            max_total_tool_calls=max_total_tool_calls,
            max_consecutive_error_rounds=max_consecutive_error_rounds,
        )

        return ProgressiveRunResult(
            campaign_id=workspace_load.campaign_id,
            case_id=selected_case.case_id,
            as_of=selected_case.as_of,
            foundation=foundation,
            workspace_load=workspace_load,
            stage1_skipped=stage1_skipped,
            stage1_result=stage1_result,
            stage2_result=stage2_result,
        )


__all__ = [
    "Stage2AdsPipeline",
    "ProgressiveContextPipeline",
]
