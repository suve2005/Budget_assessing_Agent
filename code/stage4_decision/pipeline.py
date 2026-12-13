"""Stage 4 Final Investment Decision pipeline, Progressive V4 orchestrator, and Batch Evaluation Runner."""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor, as_completed
import csv
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import sqlite3
import tempfile
import threading
from typing import Any

from campaign_prep import (
    DEFAULT_WORKSPACE_DB_PATH,
    DatasetReader,
    initialize_empty_workspace,
)
from stage1_context.agent_initializer import AgentInitializer
from stage1_context.case_selector import CaseSelector
from stage1_context.evidence_retriever import EvidenceRetriever
from stage1_context.llm_service import LLMProvider
from stage1_context.models import (
    DEFAULT_CONTEXTS_DIR,
    AgentFoundation,
    CaseNotFoundError,
    Stage1RunResult,
    WorkspaceLoadResult,
)
from stage1_context.pipeline import Stage1ContextPipeline
from stage1_context.workspace_manager import WorkspaceManager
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
    split_stage1_stage2_stage3,
    validate_stage2_context_block,
)
from stage3_experiments.evidence_retriever import Stage3ExperimentRetriever
from stage3_experiments.llm_service import Stage3LLMProvider
from stage3_experiments.models import Stage3RunResult
from stage3_experiments.pipeline import Stage3ExperimentsPipeline
from stage4_decision.context_writer import (
    Stage4ContextAppender,
    split_stage4,
    split_stages_1234,
    validate_stage3_context_block,
)
from stage4_decision.decision_engine import Stage4DecisionEngine
from stage4_decision.llm_service import GeminiStage4Service, Stage4LLMProvider
from stage4_decision.models import (
    OUTPUT_CSV_COLUMNS,
    BatchEvalSummary,
    CaseEvaluationVerdict,
    DeterministicDecisionPlan,
    EvaluationMode,
    ProgressiveRunResultV4,
    Stage4DecisionError,
    Stage4DecisionRecord,
    Stage4RunResult,
    Stage4ValidationError,
    format_usd_number,
)
from stage4_decision.prompt_builder import (
    Stage4PromptBuilder,
    parse_llm_json_payload,
    render_stage4_markdown,
)
from stage4_decision.validator import Stage4DecisionValidator, evaluate_case_record

# Documented Gemini Flash list pricing estimate (USD per 1M tokens) for usage reporting
_ESTIMATED_INPUT_USD_PER_1M: float = 0.15
_ESTIMATED_OUTPUT_USD_PER_1M: float = 0.60


def _utc_now_iso() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def _atomic_write_file(target_path: Path, content: str) -> None:
    target_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path: Path | None = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="w",
            encoding="utf-8",
            newline="\n",
            dir=str(target_path.parent),
            prefix=f".{target_path.stem}.",
            suffix=".tmp",
            delete=False,
        ) as fh:
            tmp_path = Path(fh.name)
            fh.write(content)
            fh.flush()
            os.fsync(fh.fileno())
        os.replace(tmp_path, target_path)
        tmp_path = None
    finally:
        if tmp_path is not None and tmp_path.exists():
            try:
                tmp_path.unlink()
            except OSError:
                pass


def _read_campaign_brief_snippet(workspace_db_path: Path, campaign_id: str) -> str | None:
    if not workspace_db_path.is_file():
        return None
    try:
        conn = sqlite3.connect(f"{workspace_db_path.resolve().as_uri()}?mode=ro", uri=True)
        try:
            row = conn.execute(
                "SELECT brief_markdown FROM campaigns WHERE campaign_id = ?",
                (campaign_id,),
            ).fetchone()
            if row and isinstance(row[0], str):
                return row[0]
        finally:
            conn.close()
    except sqlite3.Error:
        return None
    return None


def _build_record_from_llm_payload(
    plan: DeterministicDecisionPlan,
    payload: dict[str, Any],
) -> Stage4DecisionRecord:
    """Merge locked deterministic allocations/metrics with LLM creative/comparison/rationale JSON."""
    raw_creative = payload.get("creative_recommendations")
    creative_recs: list[dict[str, Any]] = (
        [item for item in raw_creative if isinstance(item, dict)]
        if isinstance(raw_creative, list)
        else []
    )

    raw_comparisons = payload.get("comparisons")
    comparisons: list[dict[str, Any]] = (
        [item for item in raw_comparisons if isinstance(item, dict)]
        if isinstance(raw_comparisons, list)
        else []
    )

    # Merge baseline deterministic evidence_refs with LLM additional_evidence_refs
    merged_refs: list[dict[str, str]] = list(plan.baseline_evidence_refs)
    seen_ids = {r["source_id"] for r in merged_refs}
    raw_extra_refs = payload.get("additional_evidence_refs")
    if isinstance(raw_extra_refs, list):
        for ref in raw_extra_refs:
            if not isinstance(ref, dict):
                continue
            sid = str(ref.get("source_id") or "").strip()
            detail = str(ref.get("detail") or "").strip()
            if not sid or not detail:
                continue
            if sid in seen_ids:
                continue
            seen_ids.add(sid)
            merged_refs.append({"source_id": sid, "detail": detail})

    rationale = str(payload.get("rationale") or "").strip()
    raw_qa = payload.get("stakeholder_answers")
    stakeholder_answers: list[dict[str, Any]] = (
        [item for item in raw_qa if isinstance(item, dict)]
        if isinstance(raw_qa, list)
        else []
    )
    decision_conclusion = str(payload.get("decision_conclusion") or "").strip()

    return Stage4DecisionRecord(
        case_id=plan.case_id,
        allocations=plan.allocations,
        unallocated_budget_usd=plan.unallocated_budget_usd,
        decision_metrics=plan.decision_metrics,
        creative_recommendations=tuple(creative_recs),
        comparisons=tuple(comparisons),
        evidence_refs=tuple(merged_refs),
        rationale=rationale,
        stakeholder_answers=tuple(stakeholder_answers),
        decision_conclusion=decision_conclusion,
    )


class Stage4DecisionPipeline:
    """Single-case Stage 4 Final Investment Decision orchestrator."""

    def __init__(
        self,
        *,
        workspace_db_path: Path | str = DEFAULT_WORKSPACE_DB_PATH,
        contexts_dir: Path | str = DEFAULT_CONTEXTS_DIR,
        llm_provider: Stage4LLMProvider | Any | None = None,
        prompt_builder: Stage4PromptBuilder | None = None,
        context_appender: Stage4ContextAppender | None = None,
        initializer: AgentInitializer | None = None,
        case_selector: CaseSelector | None = None,
        evidence_retriever: EvidenceRetriever | None = None,
        experiment_retriever: Stage3ExperimentRetriever | None = None,
    ) -> None:
        self.workspace_db_path: Path = Path(workspace_db_path)
        self.contexts_dir: Path = Path(contexts_dir)
        self._llm_provider: Stage4LLMProvider | Any | None = llm_provider
        self.prompt_builder: Stage4PromptBuilder = prompt_builder or Stage4PromptBuilder()
        self.context_appender: Stage4ContextAppender = (
            context_appender or Stage4ContextAppender(self.contexts_dir)
        )
        self.initializer: AgentInitializer = initializer or AgentInitializer(self.contexts_dir)
        self.case_selector: CaseSelector = case_selector or CaseSelector(self.workspace_db_path)
        self.evidence_retriever: EvidenceRetriever = (
            evidence_retriever or EvidenceRetriever(self.workspace_db_path)
        )
        self.experiment_retriever: Stage3ExperimentRetriever = (
            experiment_retriever or Stage3ExperimentRetriever(self.workspace_db_path)
        )

    def initialize_foundation(self) -> AgentFoundation:
        """Initialize GOAL.md and POLICIES.md if missing, then validate and load."""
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
        regenerate_stage4: bool = False,
        require_prior_stages: bool = False,
        write_context: bool = True,
        generated_at: str | None = None,
        max_output_tokens: int | None = None,
        ground_truth_row: dict[str, str] | None = None,
    ) -> Stage4RunResult:
        """Execute Stage 4 decision computation, LLM synthesis (with 1 repair retry), validation, and persist."""
        foundation = self.initialize_foundation()

        if case_id is None:
            selected_case = self.case_selector.select_first_case(campaign_id=campaign_id)
        else:
            selected_case = self.case_selector.select_case(case_id)
            if campaign_id is not None and selected_case.campaign_id != campaign_id:
                raise CaseNotFoundError(
                    f"Case '{case_id}' belongs to campaign '{selected_case.campaign_id}', "
                    f"not '{campaign_id}'."
                )

        case_evidence = self.evidence_retriever.retrieve_case_evidence(selected_case.case_id)
        stage3_evidence = self.experiment_retriever.retrieve_for_case(
            selected_case.case_id
        )
        plan = Stage4DecisionEngine.compute(case_evidence, stage3_evidence)
        brief_snippet = _read_campaign_brief_snippet(
            self.workspace_db_path, selected_case.campaign_id
        )

        # Load prior Stages 1-3 markdown if progressive mode / file exists
        accumulated_context: str | None = None
        ctx_path = self.context_appender.context_path(selected_case.case_id)
        if ctx_path.is_file():
            existing_text = ctx_path.read_text(encoding="utf-8")
            prefix_123, _ = split_stage4(existing_text)
            if require_prior_stages:
                _, s2, s3, _ = split_stages_1234(existing_text)
                validate_stage1_context_file(
                    ctx_path,
                    expected_case_id=selected_case.case_id,
                    expected_as_of=selected_case.as_of,
                )
                validate_stage2_context_block(
                    s2,
                    expected_case_id=selected_case.case_id,
                    expected_as_of=selected_case.as_of,
                )
                validate_stage3_context_block(
                    s3,
                    expected_case_id=selected_case.case_id,
                    expected_as_of=selected_case.as_of,
                )
                accumulated_context = prefix_123
        elif require_prior_stages:
            validate_stage3_context_block(
                None,
                expected_case_id=selected_case.case_id,
                expected_as_of=selected_case.as_of,
            )

        ts = generated_at or _utc_now_iso()

        # Resume-safe skip when a valid Stage 4 section already exists on disk
        if not regenerate_stage4:
            has_existing_s4, existing_s4_block = self.context_appender.inspect_existing_stage4(
                case_id=selected_case.case_id,
                expected_as_of=selected_case.as_of,
            )
            if has_existing_s4 and existing_s4_block is not None:
                resumed_record = Stage4DecisionRecord(
                    case_id=plan.case_id,
                    allocations=plan.allocations,
                    unallocated_budget_usd=plan.unallocated_budget_usd,
                    decision_metrics=plan.decision_metrics,
                    creative_recommendations=(),
                    comparisons=(),
                    evidence_refs=plan.baseline_evidence_refs,
                    rationale=(
                        f"Resumed existing Stage 4 decision for {plan.case_id}: "
                        f"allocated ${format_usd_number(plan.total_allocated_usd)}, "
                        f"unallocated ${format_usd_number(plan.unallocated_budget_usd)}."
                    ),
                    decision_conclusion=(
                        f"Resumed existing Stage 4 decision for {plan.case_id}."
                    ),
                )
                resumed_validation = Stage4DecisionValidator.validate(
                    resumed_record,
                    plan,
                    case_evidence,
                    existing_s4_block,
                    raise_on_error=False,
                )
                resumed_verdict = evaluate_case_record(
                    resumed_record,
                    plan,
                    case_evidence,
                    existing_s4_block,
                    ground_truth_row=ground_truth_row,
                )
                resumed_append = self.context_appender.append_stage4(
                    case_id=selected_case.case_id,
                    campaign_id=selected_case.campaign_id,
                    expected_as_of=selected_case.as_of,
                    stage4_markdown=existing_s4_block,
                    cited_source_ids=resumed_validation.cited_source_ids,
                    regenerate=False,
                    require_prior_stages=require_prior_stages,
                    generated_at=ts,
                )
                return Stage4RunResult(
                    campaign_id=selected_case.campaign_id,
                    case_id=selected_case.case_id,
                    as_of=selected_case.as_of,
                    record=resumed_record,
                    plan=plan,
                    validation=resumed_validation,
                    verdict=resumed_verdict,
                    context_append=resumed_append,
                    skipped_llm=True,
                    model_name=None,
                    provider_name=None,
                    input_tokens=0,
                    output_tokens=0,
                    thoughts_tokens=0,
                    total_tokens=0,
                    llm_calls=0,
                    foundation=foundation,
                )

        provider = self._llm_provider or GeminiStage4Service()

        # Up to 2 attempts: initial generation + 1 bounded repair retry on JSON/validation failure
        total_in = 0
        total_out = 0
        total_thoughts = 0
        total_tok = 0
        llm_calls = 0
        repair_feedback: tuple[str, ...] = ()
        last_error: Exception | None = None
        record: Stage4DecisionRecord | None = None
        stage4_markdown: str | None = None
        validation = None
        final_model_name = provider.model_name
        final_provider_name = provider.provider_name

        for attempt in range(2):
            llm_req = self.prompt_builder.build_request(
                goal_markdown=foundation.goal_markdown,
                policies_markdown=foundation.policies_markdown,
                case_evidence=case_evidence,
                plan=plan,
                stage3_evidence=stage3_evidence,
                accumulated_context_markdown=accumulated_context,
                brief_snippet=brief_snippet,
                repair_feedback=repair_feedback,
                max_output_tokens=max_output_tokens,
            )
            llm_resp = provider.generate(llm_req)
            llm_calls += 1
            final_model_name = llm_resp.model_name
            final_provider_name = llm_resp.provider_name
            if llm_resp.input_tokens is not None:
                total_in += llm_resp.input_tokens
            if llm_resp.output_tokens is not None:
                total_out += llm_resp.output_tokens
            if llm_resp.thoughts_tokens is not None:
                total_thoughts += llm_resp.thoughts_tokens
            if llm_resp.total_tokens is not None:
                total_tok += llm_resp.total_tokens

            try:
                payload = parse_llm_json_payload(llm_resp.text)
            except ValueError as exc:
                last_error = exc
                repair_feedback = (str(exc),)
                continue

            candidate_record = _build_record_from_llm_payload(plan, payload)
            candidate_md = render_stage4_markdown(
                plan,
                payload,
                candidate_record,
                generated_at=ts,
                model_name=final_model_name,
                token_usage={
                    "input_tokens": total_in,
                    "output_tokens": total_out,
                    "thoughts_tokens": total_thoughts,
                    "total_tokens": total_tok,
                },
            )
            val_res = Stage4DecisionValidator.validate(
                candidate_record,
                plan,
                case_evidence,
                candidate_md,
                raise_on_error=False,
            )
            if val_res.is_valid:
                record = candidate_record
                stage4_markdown = candidate_md
                validation = val_res
                break
            else:
                last_error = Stage4ValidationError(
                    f"Stage 4 validation failed on attempt {attempt + 1}: "
                    + "; ".join(val_res.reasons[:5]),
                    reasons=val_res.reasons,
                )
                repair_feedback = val_res.reasons
                record = candidate_record
                stage4_markdown = candidate_md
                validation = val_res

        if record is None or stage4_markdown is None or validation is None:
            raise Stage4DecisionError(
                f"Stage 4 LLM synthesis failed for '{selected_case.case_id}': {last_error}"
            )

        if not validation.is_valid:
            raise Stage4ValidationError(
                f"Stage 4 validation failed for '{selected_case.case_id}' after repair retry: "
                + "; ".join(validation.reasons[:5]),
                reasons=validation.reasons,
            )

        verdict = evaluate_case_record(
            record,
            plan,
            case_evidence,
            stage4_markdown,
            ground_truth_row=ground_truth_row,
        )

        append_res = None
        if write_context:
            append_res = self.context_appender.append_stage4(
                case_id=selected_case.case_id,
                campaign_id=selected_case.campaign_id,
                expected_as_of=selected_case.as_of,
                stage4_markdown=stage4_markdown,
                cited_source_ids=validation.cited_source_ids,
                regenerate=regenerate_stage4 or not require_prior_stages,
                require_prior_stages=require_prior_stages,
                generated_at=ts,
            )

        return Stage4RunResult(
            campaign_id=selected_case.campaign_id,
            case_id=selected_case.case_id,
            as_of=selected_case.as_of,
            record=record,
            plan=plan,
            validation=validation,
            verdict=verdict,
            context_append=append_res,
            skipped_llm=False,
            model_name=final_model_name,
            provider_name=final_provider_name,
            input_tokens=total_in,
            output_tokens=total_out,
            thoughts_tokens=total_thoughts,
            total_tokens=total_tok,
            llm_calls=llm_calls,
            foundation=foundation,
        )


class ProgressiveContextPipelineV4:
    """Resume-safe progressive orchestrator (Stage 0 -> 1 -> 2 -> 3 -> 4) with cascading invalidation."""

    def __init__(
        self,
        *,
        dataset_dir: Path | str = Path("dataset"),
        workspace_db_path: Path | str = DEFAULT_WORKSPACE_DB_PATH,
        contexts_dir: Path | str = DEFAULT_CONTEXTS_DIR,
        stage1_llm_provider: LLMProvider | Any | None = None,
        stage2_tool_calling_provider: Stage2ToolCallingProvider | Any | None = None,
        stage3_llm_provider: Stage3LLMProvider | Any | None = None,
        stage4_llm_provider: Stage4LLMProvider | Any | None = None,
        stage1_pipeline: Stage1ContextPipeline | None = None,
        stage2_pipeline: Stage2AdsPipeline | None = None,
        stage3_pipeline: Stage3ExperimentsPipeline | None = None,
        stage4_pipeline: Stage4DecisionPipeline | None = None,
        requests_csv_path: Path | str | None = None,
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
            )
        )
        self.stage4_pipeline: Stage4DecisionPipeline = (
            stage4_pipeline
            or Stage4DecisionPipeline(
                workspace_db_path=self.workspace_db_path,
                contexts_dir=self.contexts_dir,
                llm_provider=stage4_llm_provider,
            )
        )

    def run(
        self,
        *,
        campaign_id: str | None = None,
        case_id: str | None = None,
        regenerate_stage1: bool = False,
        regenerate_stage2: bool = False,
        regenerate_stage3: bool = False,
        regenerate_stage4: bool = False,
        loaded_at: str | None = None,
        max_tool_rounds: int = DEFAULT_MAX_TOOL_ROUNDS,
        max_total_tool_calls: int = DEFAULT_MAX_TOTAL_TOOL_CALLS,
        max_consecutive_error_rounds: int = DEFAULT_MAX_CONSECUTIVE_ERROR_ROUNDS,
        stage3_max_output_tokens: int | None = None,
        stage4_max_output_tokens: int | None = None,
        ground_truth_row: dict[str, str] | None = None,
    ) -> ProgressiveRunResultV4:
        """Execute Stage 0 -> 1 -> 2 -> 3 -> 4 with cascading dependent-stage invalidation."""
        # Dependent-stage invalidation cascade
        eff_regen_1 = regenerate_stage1
        eff_regen_2 = regenerate_stage2 or eff_regen_1
        eff_regen_3 = regenerate_stage3 or eff_regen_2
        eff_regen_4 = regenerate_stage4 or eff_regen_3

        foundation = self.stage1_pipeline.initialize_foundation()
        if not self.workspace_db_path.exists():
            initialize_empty_workspace(self.workspace_db_path)
        workspace_load: WorkspaceLoadResult = self.stage1_pipeline.populate_only(
            campaign_id=campaign_id,
            loaded_at=loaded_at,
        )

        if case_id is None:
            selected_case = self.stage1_pipeline.case_selector.select_first_case(
                campaign_id=workspace_load.campaign_id
            )
        else:
            selected_case = self.stage1_pipeline.case_selector.select_case(case_id)
            if selected_case.campaign_id != workspace_load.campaign_id:
                raise CaseNotFoundError(
                    f"Case '{case_id}' belongs to campaign '{selected_case.campaign_id}', "
                    f"not '{workspace_load.campaign_id}'."
                )

        ctx_path = self.stage4_pipeline.context_appender.context_path(selected_case.case_id)

        # Stage 1
        stage1_skipped = False
        stage1_result: Stage1RunResult | None = None
        if not eff_regen_1 and ctx_path.is_file():
            try:
                validate_stage1_context_file(
                    ctx_path,
                    expected_case_id=selected_case.case_id,
                    expected_as_of=selected_case.as_of,
                )
                stage1_skipped = True
            except Exception:
                stage1_skipped = False

        if not stage1_skipped:
            stage1_result = self.stage1_pipeline.run(
                campaign_id=selected_case.campaign_id,
                case_id=selected_case.case_id,
                regenerate=True,
                loaded_at=loaded_at,
            )

        # Stage 2
        stage2_skipped = False
        stage2_result: Stage2RunResult | None = None
        if not eff_regen_2 and ctx_path.is_file():
            content_now = ctx_path.read_text(encoding="utf-8")
            _, s2_block, _, _ = split_stages_1234(content_now)
            if s2_block is not None:
                try:
                    validate_stage2_context_block(
                        s2_block,
                        expected_case_id=selected_case.case_id,
                        expected_as_of=selected_case.as_of,
                    )
                    stage2_skipped = True
                except Exception:
                    stage2_skipped = False

        if not stage2_skipped:
            stage2_result = self.stage2_pipeline.run(
                campaign_id=selected_case.campaign_id,
                case_id=selected_case.case_id,
                regenerate_stage2=True,
                max_tool_rounds=max_tool_rounds,
                max_total_tool_calls=max_total_tool_calls,
                max_consecutive_error_rounds=max_consecutive_error_rounds,
            )

        # Stage 3
        stage3_skipped = False
        stage3_result: Stage3RunResult | None = None
        if not eff_regen_3 and ctx_path.is_file():
            content_now = ctx_path.read_text(encoding="utf-8")
            _, _, s3_block, _ = split_stages_1234(content_now)
            if s3_block is not None:
                try:
                    validate_stage3_context_block(
                        s3_block,
                        expected_case_id=selected_case.case_id,
                        expected_as_of=selected_case.as_of,
                    )
                    stage3_skipped = True
                except Exception:
                    stage3_skipped = False

        if not stage3_skipped:
            stage3_result = self.stage3_pipeline.run(
                campaign_id=selected_case.campaign_id,
                case_id=selected_case.case_id,
                regenerate_stage3=True,
                max_output_tokens=stage3_max_output_tokens,
            )

        # Stage 4
        stage4_result = self.stage4_pipeline.run(
            campaign_id=selected_case.campaign_id,
            case_id=selected_case.case_id,
            regenerate_stage4=eff_regen_4,
            require_prior_stages=True,
            write_context=True,
            max_output_tokens=stage4_max_output_tokens,
            ground_truth_row=ground_truth_row,
        )

        return ProgressiveRunResultV4(
            campaign_id=selected_case.campaign_id,
            case_id=selected_case.case_id,
            as_of=selected_case.as_of,
            foundation=foundation,
            stage1_skipped=stage1_skipped,
            stage1_result=stage1_result,
            stage2_skipped=stage2_skipped,
            stage2_result=stage2_result,
            stage3_skipped=stage3_skipped,
            stage3_result=stage3_result,
            stage4_result=stage4_result,
            workspace_load=workspace_load,
        )


class BatchEvaluationRunner:
    """Concurrent, checkpoint-resumable batch evaluator generating output.csv and evaluation reports."""

    def __init__(
        self,
        *,
        dataset_dir: Path | str = Path("dataset"),
        requests_csv: Path | str | None = None,
        output_csv: Path | str = Path("output.csv"),
        evaluation_md: Path | str = Path("evaluation") / "evaluation.md",
        usage_report_md: Path | str = Path("evaluation") / "usage_report.md",
        contexts_dir: Path | str = DEFAULT_CONTEXTS_DIR,
        campaigns_cache_dir: Path | str = Path("workspace") / "campaigns",
        checkpoints_dir: Path | str = Path("workspace") / "eval_checkpoints",
        mode: EvaluationMode = "fast_stage4",
        max_workers: int = 4,
        resume: bool = True,
        ground_truth_csv: Path | str | None = None,
        model_name: str | None = None,
        max_retries: int = 4,
        timeout_seconds: float = 120.0,
        llm_provider: Stage4LLMProvider | Any | None = None,
    ) -> None:
        self.dataset_dir: Path = Path(dataset_dir)
        self.requests_csv: Path = (
            Path(requests_csv)
            if requests_csv is not None
            else self.dataset_dir / "marketing_requests.csv"
        )
        self.output_csv: Path = Path(output_csv)
        self.evaluation_md: Path = Path(evaluation_md)
        self.usage_report_md: Path = Path(usage_report_md)
        self.contexts_dir: Path = Path(contexts_dir)
        self.campaigns_cache_dir: Path = Path(campaigns_cache_dir)
        self.checkpoints_dir: Path = Path(checkpoints_dir)
        self.mode: EvaluationMode = mode
        self.max_workers: int = max(1, int(max_workers))
        self.resume: bool = resume
        self.ground_truth_csv: Path | None = (
            Path(ground_truth_csv) if ground_truth_csv is not None else None
        )
        self.model_name: str | None = model_name
        self.max_retries: int = max_retries
        self.timeout_seconds: float = timeout_seconds
        self._llm_provider: Stage4LLMProvider | Any | None = llm_provider
        self._checkpoint_lock = threading.Lock()

    def _prepare_campaign_db(self, reader: DatasetReader, campaign_id: str) -> Path:
        self.campaigns_cache_dir.mkdir(parents=True, exist_ok=True)
        db_path = self.campaigns_cache_dir / f"{campaign_id}.sqlite"
        if db_path.is_file():
            # Verify it is already populated for this campaign
            try:
                conn = sqlite3.connect(f"{db_path.resolve().as_uri()}?mode=ro", uri=True)
                try:
                    row = conn.execute(
                        "SELECT campaign_id FROM campaigns WHERE campaign_id = ?",
                        (campaign_id,),
                    ).fetchone()
                    if row is not None:
                        return db_path
                finally:
                    conn.close()
            except sqlite3.Error:
                pass
            db_path.unlink(missing_ok=True)

        initialize_empty_workspace(db_path)
        bundle = reader.prepare_campaign(campaign_id)
        WorkspaceManager(db_path).populate_campaign(
            bundle, require_sample_dataset=False
        )
        return db_path

    def _load_checkpoints(self, checkpoint_path: Path) -> dict[str, dict[str, Any]]:
        if not self.resume or not checkpoint_path.is_file():
            return {}
        loaded: dict[str, dict[str, Any]] = {}
        for line in checkpoint_path.read_text(encoding="utf-8").splitlines():
            line = line.strip()
            if not line:
                continue
            try:
                entry = json.loads(line)
                cid = entry.get("case_id")
                if isinstance(cid, str) and "csv_row" in entry:
                    loaded[cid] = entry
            except json.JSONDecodeError:
                continue
        return loaded

    def _append_checkpoint(self, checkpoint_path: Path, entry: dict[str, Any]) -> None:
        checkpoint_path.parent.mkdir(parents=True, exist_ok=True)
        serialized = json.dumps(entry, ensure_ascii=False, separators=(",", ":")) + "\n"
        with self._checkpoint_lock:
            with checkpoint_path.open("a", encoding="utf-8") as fh:
                fh.write(serialized)
                fh.flush()

    def _make_stage4_provider(self) -> Stage4LLMProvider | Any:
        if self._llm_provider is not None:
            return self._llm_provider
        return GeminiStage4Service(
            model_name=self.model_name,
            max_retries=self.max_retries,
            timeout_seconds=self.timeout_seconds,
        )

    def run(self, *, run_id: str | None = None) -> BatchEvalSummary:
        """Execute full batch evaluation across all rows in requests_csv."""
        if not self.requests_csv.is_file():
            raise Stage4DecisionError(f"Requests CSV not found: {self.requests_csv}")

        with self.requests_csv.open("r", newline="", encoding="utf-8") as fh:
            request_rows = list(csv.DictReader(fh))
        if not request_rows:
            raise Stage4DecisionError(f"Requests CSV is empty: {self.requests_csv}")

        ground_truth_by_case: dict[str, dict[str, str]] = {}
        if self.ground_truth_csv is not None and self.ground_truth_csv.is_file():
            with self.ground_truth_csv.open("r", newline="", encoding="utf-8") as fh:
                for row in csv.DictReader(fh):
                    ground_truth_by_case[row["case_id"]] = row

        # Ensure foundation exists before launching threads
        AgentInitializer(self.contexts_dir).initialize()

        # Pre-populate campaign SQLite caches once per campaign (thread-safe read-only after this)
        reader = DatasetReader(
            self.dataset_dir,
            requests_filename=self.requests_csv.name,
        )
        campaign_ids = sorted({r["campaign_id"] for r in request_rows})
        campaign_db_map: dict[str, Path] = {}
        for cid in campaign_ids:
            campaign_db_map[cid] = self._prepare_campaign_db(reader, cid)

        eff_run_id = run_id or f"{self.requests_csv.stem}_{self.mode}"
        checkpoint_path = self.checkpoints_dir / f"{eff_run_id}.jsonl"
        completed_map = self._load_checkpoints(checkpoint_path)
        resumed_count = sum(1 for r in request_rows if r["case_id"] in completed_map)

        pending_rows = [r for r in request_rows if r["case_id"] not in completed_map]

        def _process_one(row: dict[str, str]) -> dict[str, Any]:
            case_id = row["case_id"]
            campaign_id = row["campaign_id"]
            db_path = campaign_db_map[campaign_id]
            gt_row = ground_truth_by_case.get(case_id)

            if self.mode == "progressive":
                prog = ProgressiveContextPipelineV4(
                    dataset_dir=self.dataset_dir,
                    workspace_db_path=db_path,
                    contexts_dir=self.contexts_dir,
                    stage4_llm_provider=self._make_stage4_provider(),
                    requests_csv_path=self.requests_csv,
                )
                prog_res = prog.run(
                    campaign_id=campaign_id,
                    case_id=case_id,
                    ground_truth_row=gt_row,
                )
                s4 = prog_res.stage4_result
            else:
                pipe = Stage4DecisionPipeline(
                    workspace_db_path=db_path,
                    contexts_dir=self.contexts_dir,
                    llm_provider=self._make_stage4_provider(),
                )
                s4 = pipe.run(
                    campaign_id=campaign_id,
                    case_id=case_id,
                    regenerate_stage4=True,
                    require_prior_stages=False,
                    write_context=True,
                    ground_truth_row=gt_row,
                )

            v = s4.verdict
            entry: dict[str, Any] = {
                "case_id": case_id,
                "campaign_id": campaign_id,
                "csv_row": s4.record.to_csv_row(),
                "verdict": {
                    "case_id": v.case_id,
                    "campaign_id": v.campaign_id,
                    "verdict": v.verdict,
                    "evidence_passed": v.evidence_passed,
                    "reasoning_passed": v.reasoning_passed,
                    "decision_passed": v.decision_passed,
                    "findings": list(v.findings),
                    "ground_truth_allocations_match": v.ground_truth_allocations_match,
                    "ground_truth_unallocated_match": v.ground_truth_unallocated_match,
                    "ground_truth_metrics_match": v.ground_truth_metrics_match,
                },
                "usage": {
                    "model_name": s4.model_name,
                    "llm_calls": s4.llm_calls,
                    "input_tokens": s4.input_tokens or 0,
                    "output_tokens": s4.output_tokens or 0,
                    "thoughts_tokens": s4.thoughts_tokens or 0,
                    "total_tokens": s4.total_tokens or 0,
                },
            }
            self._append_checkpoint(checkpoint_path, entry)
            return entry

        if pending_rows:
            if self.max_workers == 1:
                for row in pending_rows:
                    entry = _process_one(row)
                    completed_map[entry["case_id"]] = entry
            else:
                with ThreadPoolExecutor(max_workers=self.max_workers) as pool:
                    futures = {pool.submit(_process_one, row): row["case_id"] for row in pending_rows}
                    for fut in as_completed(futures):
                        entry = fut.result()
                        completed_map[entry["case_id"]] = entry

        # Assemble outputs in exact input CSV row order
        ordered_entries = [completed_map[r["case_id"]] for r in request_rows]

        # 1. Write output.csv atomically
        csv_lines_buf: list[str] = []
        import io

        buf = io.StringIO()
        writer = csv.DictWriter(buf, fieldnames=list(OUTPUT_CSV_COLUMNS), lineterminator="\n")
        writer.writeheader()
        for entry in ordered_entries:
            writer.writerow(entry["csv_row"])
        _atomic_write_file(self.output_csv, buf.getvalue())

        # 2. Build verdicts & usage totals
        verdicts: list[CaseEvaluationVerdict] = []
        total_calls = 0
        total_in = 0
        total_out = 0
        total_thoughts = 0
        total_tok = 0
        models_used: set[str] = set()

        for entry in ordered_entries:
            vd = entry["verdict"]
            verdicts.append(
                CaseEvaluationVerdict(
                    case_id=vd["case_id"],
                    campaign_id=vd["campaign_id"],
                    verdict=vd["verdict"],
                    evidence_passed=vd["evidence_passed"],
                    reasoning_passed=vd["reasoning_passed"],
                    decision_passed=vd["decision_passed"],
                    findings=tuple(vd.get("findings", ())),
                    ground_truth_allocations_match=vd.get("ground_truth_allocations_match"),
                    ground_truth_unallocated_match=vd.get("ground_truth_unallocated_match"),
                    ground_truth_metrics_match=vd.get("ground_truth_metrics_match"),
                )
            )
            u = entry.get("usage", {})
            if u.get("model_name"):
                models_used.add(str(u["model_name"]))
            total_calls += int(u.get("llm_calls", 0))
            total_in += int(u.get("input_tokens", 0))
            total_out += int(u.get("output_tokens", 0))
            total_thoughts += int(u.get("thoughts_tokens", 0))
            total_tok += int(u.get("total_tokens", 0))

        passed = sum(1 for v in verdicts if v.verdict == "PASS")
        failed = len(verdicts) - passed
        est_cost = (
            (total_in / 1_000_000.0) * _ESTIMATED_INPUT_USD_PER_1M
            + ((total_out + total_thoughts) / 1_000_000.0) * _ESTIMATED_OUTPUT_USD_PER_1M
        )

        # 3. Write evaluation/evaluation.md
        eval_lines = [
            "# Evaluation Report",
            "",
            f"- **Generated (UTC):** `{_utc_now_iso()}`",
            f"- **Requests CSV:** `{self.requests_csv}`",
            f"- **Output CSV:** `{self.output_csv}`",
            f"- **Execution Mode:** `{self.mode}`",
            f"- **Total Cases:** `{len(verdicts)}`",
            f"- **Passed:** `{passed}` | **Failed:** `{failed}`",
        ]
        if ground_truth_by_case:
            gt_alloc = sum(1 for v in verdicts if v.ground_truth_allocations_match is True)
            gt_unalloc = sum(1 for v in verdicts if v.ground_truth_unallocated_match is True)
            gt_metrics = sum(1 for v in verdicts if v.ground_truth_metrics_match is True)
            eval_lines.append(
                f"- **Ground-Truth Comparison:** Allocations `{gt_alloc}/{len(verdicts)}` | "
                f"Unallocated `{gt_unalloc}/{len(verdicts)}` | Metrics `{gt_metrics}/{len(verdicts)}`"
            )
        eval_lines.extend(
            [
                "",
                "## Per-Case Verdicts",
                "",
                "| Case ID | Campaign ID | Verdict | Evidence | Reasoning | Decision | Findings |",
                "| --- | --- | --- | --- | --- | --- | --- |",
            ]
        )
        for v in verdicts:
            f_str = "; ".join(v.findings) if v.findings else "All 15 deterministic policy checks passed."
            eval_lines.append(
                f"| `{v.case_id}` | `{v.campaign_id}` | **{v.verdict}** | "
                f"{'PASS' if v.evidence_passed else 'FAIL'} | "
                f"{'PASS' if v.reasoning_passed else 'FAIL'} | "
                f"{'PASS' if v.decision_passed else 'FAIL'} | {f_str} |"
            )
        eval_lines.append("")
        _atomic_write_file(self.evaluation_md, "\n".join(eval_lines))

        # 4. Write evaluation/usage_report.md
        n_cases = max(1, len(verdicts))
        usage_lines = [
            "# Token Usage and Cost Report",
            "",
            f"- **Generated (UTC):** `{_utc_now_iso()}`",
            f"- **Requests CSV:** `{self.requests_csv}`",
            f"- **Execution Mode:** `{self.mode}`",
            f"- **Models Used:** `{', '.join(sorted(models_used)) or 'N/A'}`",
            f"- **Total Scored Requests:** `{len(verdicts)}` (resumed from checkpoint: `{resumed_count}`)",
            f"- **Total Model Calls:** `{total_calls}` (avg `{total_calls / n_cases:.2f}` / request)",
            "",
            "## Token Totals and Averages",
            "",
            "| Metric | Total | Average per Request |",
            "| --- | ---: | ---: |",
            f"| Input Tokens | {total_in:,} | {total_in / n_cases:,.1f} |",
            f"| Output Tokens | {total_out:,} | {total_out / n_cases:,.1f} |",
            f"| Thoughts Tokens | {total_thoughts:,} | {total_thoughts / n_cases:,.1f} |",
            f"| Total Tokens | {total_tok:,} | {total_tok / n_cases:,.1f} |",
            "",
            "## Estimated Cost",
            "",
            f"- **Estimated Total Cost (USD):** `${est_cost:.4f}` "
            f"(`$ {_ESTIMATED_INPUT_USD_PER_1M:.2f}/1M` input tokens, "
            f"`${_ESTIMATED_OUTPUT_USD_PER_1M:.2f}/1M` output+thoughts tokens — documented Gemini Flash estimate).",
            f"- **Estimated Cost per Request (USD):** `${est_cost / n_cases:.5f}`",
            "",
        ]
        _atomic_write_file(self.usage_report_md, "\n".join(usage_lines))

        return BatchEvalSummary(
            requests_csv=self.requests_csv,
            output_csv=self.output_csv,
            evaluation_md=self.evaluation_md,
            usage_report_md=self.usage_report_md,
            mode=self.mode,
            total_cases=len(verdicts),
            completed_cases=len(ordered_entries),
            passed_cases=passed,
            failed_cases=failed,
            resumed_cases=resumed_count,
            total_llm_calls=total_calls,
            total_input_tokens=total_in,
            total_output_tokens=total_out,
            total_thoughts_tokens=total_thoughts,
            total_tokens=total_tok,
            estimated_cost_usd=round(est_cost, 6),
            verdicts=tuple(verdicts),
        )


__all__ = [
    "Stage4DecisionPipeline",
    "ProgressiveContextPipelineV4",
    "BatchEvaluationRunner",
]
