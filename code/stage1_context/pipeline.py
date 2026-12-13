"""End-to-end Stage 1 Case Context Preparation pipeline orchestrator."""

from __future__ import annotations

from pathlib import Path

from campaign_prep import DEFAULT_WORKSPACE_DB_PATH

from .agent_initializer import AgentInitializer
from .brief_processor import CampaignBriefProcessor
from .campaign_loader import SampleCampaignPreparer
from .case_selector import CaseSelector
from .context_writer import ContextWriter
from .evidence_retriever import EvidenceRetriever
from .llm_service import (
    GeminiLLMService,
    LLMProvider,
    Stage1PromptBuilder,
    ensure_complete_finish,
)
from .models import (
    DEFAULT_CONTEXTS_DIR,
    AgentFoundation,
    CaseNotFoundError,
    Stage1RunResult,
    WorkspaceLoadResult,
)
from .workspace_manager import WorkspaceManager


class Stage1ContextPipeline:
    """Orchestrates Steps 1-9 of Stage 1: LLM-Based Case Context Preparation."""

    def __init__(
        self,
        *,
        dataset_dir: Path | str = Path("dataset"),
        workspace_db_path: Path | str = DEFAULT_WORKSPACE_DB_PATH,
        contexts_dir: Path | str = DEFAULT_CONTEXTS_DIR,
        llm_provider: LLMProvider | None = None,
        campaign_preparer: SampleCampaignPreparer | None = None,
        workspace_manager: WorkspaceManager | None = None,
        case_selector: CaseSelector | None = None,
        evidence_retriever: EvidenceRetriever | None = None,
        brief_processor: CampaignBriefProcessor | None = None,
        prompt_builder: Stage1PromptBuilder | None = None,
        context_writer: ContextWriter | None = None,
        agent_initializer: AgentInitializer | None = None,
    ) -> None:
        self.dataset_dir: Path = Path(dataset_dir)
        self.workspace_db_path: Path = Path(workspace_db_path)
        self.contexts_dir: Path = Path(contexts_dir)

        self.agent_initializer: AgentInitializer = (
            agent_initializer or AgentInitializer(self.contexts_dir)
        )
        self.campaign_preparer: SampleCampaignPreparer = (
            campaign_preparer or SampleCampaignPreparer(self.dataset_dir)
        )
        self.workspace_manager: WorkspaceManager = (
            workspace_manager or WorkspaceManager(self.workspace_db_path)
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
        self.prompt_builder: Stage1PromptBuilder = prompt_builder or Stage1PromptBuilder()
        self.context_writer: ContextWriter = context_writer or ContextWriter(
            self.contexts_dir
        )
        self._llm_provider: LLMProvider | None = llm_provider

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

    def populate_only(
        self,
        *,
        campaign_id: str | None = None,
        loaded_at: str | None = None,
    ) -> WorkspaceLoadResult:
        """Select a sample campaign and populate the workspace SQLite DB without LLM calls."""
        bundle = (
            self.campaign_preparer.prepare_first_campaign()
            if campaign_id is None
            else self.campaign_preparer.prepare_campaign(campaign_id)
        )
        return self.workspace_manager.populate_campaign(
            bundle,
            loaded_at=loaded_at,
            require_sample_dataset=True,
        )

    def run(
        self,
        *,
        campaign_id: str | None = None,
        case_id: str | None = None,
        regenerate: bool = False,
        loaded_at: str | None = None,
        generated_at: str | None = None,
    ) -> Stage1RunResult:
        """Execute Stage 1 end-to-end for one sample campaign and one selected case.

        Steps:
        1-2. Initialize (create-only-if-missing) and validate permanent GOAL.md and POLICIES.md.
        3. Prepare the first (or requested) sample campaign and populate workspace SQLite atomically.
        4. Select the first (or requested) case from the workspace.
        5. Fail-fast overwrite check on target context file, retrieve as_of-filtered evidence, and extract brief context.
        6. Build grounded 6-part ordered Stage 1 LLM prompt (GOAL -> POLICIES -> CAMPAIGN -> CASE -> EVIDENCE -> INSTRUCTIONS).
        7. Call the configured LLMProvider (defaults to GeminiLLMService).
        8. Validate LLM response structure, grounded citations, zero post-as_of leakage, and anti-allocation rules.
        9. Atomically persist workspace/contexts/{case_id}.md with foundation provenance metadata.
        """
        # Steps 1-2: Ensure permanent GOAL.md and POLICIES.md exist and pass validation
        foundation = self.initialize_foundation()

        # Step 3: Prepare sample campaign and populate workspace
        workspace_load = self.populate_only(
            campaign_id=campaign_id,
            loaded_at=loaded_at,
        )

        # Step 4: Select target case from workspace
        if case_id is None:
            selected_case = self.case_selector.select_first_case(
                campaign_id=workspace_load.campaign_id
            )
        else:
            selected_case = self.case_selector.select_case(case_id)
            if selected_case.campaign_id != workspace_load.campaign_id:
                raise CaseNotFoundError(
                    f"Case '{case_id}' belongs to campaign '{selected_case.campaign_id}', "
                    f"not active campaign '{workspace_load.campaign_id}'."
                )

        # Step 5: Fail-fast overwrite guard + retrieve as_of-filtered evidence + extract brief context
        self.context_writer.check_can_write(
            selected_case.case_id,
            regenerate=regenerate,
        )
        evidence = self.evidence_retriever.retrieve_case_evidence(selected_case.case_id)
        brief_context = self.brief_processor.extract_for_evidence(evidence)

        # Step 6: Build grounded 6-part ordered non-decision Stage 1 prompt
        llm_request = self.prompt_builder.build(
            evidence,
            brief_context,
            foundation=foundation,
        )

        # Step 7: Invoke LLM provider
        provider = self._llm_provider if self._llm_provider is not None else GeminiLLMService()
        llm_response = provider.generate(llm_request)

        # Defensive guard for any provider: never validate/write incomplete output.
        ensure_complete_finish(
            llm_response.finish_reason,
            model_name=llm_response.model_name,
            input_tokens=llm_response.input_tokens,
            output_tokens=llm_response.output_tokens,
            thoughts_tokens=llm_response.thoughts_tokens,
            total_tokens=llm_response.total_tokens,
            max_output_tokens=llm_request.max_output_tokens,
        )

        # Step 8: Validate generated Markdown response
        self.context_writer.validator.validate(llm_response.text, evidence)

        # Step 9: Atomically write Markdown context file with foundation provenance metadata
        context_write = self.context_writer.write_context(
            evidence,
            llm_response,
            regenerate=regenerate,
            generated_at=generated_at,
            foundation=foundation,
        )

        return Stage1RunResult(
            campaign_id=workspace_load.campaign_id,
            case_id=selected_case.case_id,
            as_of=selected_case.as_of,
            workspace_load=workspace_load,
            context_write=context_write,
            model_name=llm_response.model_name,
            provider_name=llm_response.provider_name,
            input_tokens=llm_response.input_tokens,
            output_tokens=llm_response.output_tokens,
            total_tokens=llm_response.total_tokens,
            foundation=foundation,
        )


__all__ = ["Stage1ContextPipeline"]
