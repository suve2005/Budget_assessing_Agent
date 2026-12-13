"""Comprehensive offline verification suite for Stage 4 Final Investment Decision.

Covers all required Stage 4 test areas from Part 6:
1. Primary objective ranking (cost_per_outcome, max_confirmed_outcomes, net_value)
   + full 37/37 exact regression match against dataset/sample_output.csv
2. Secondary metric pending behavior (Policy 1) & counterfactuals (case_04, case_13, case_19)
3. Scope eligibility & $0-cap eligible scopes (case_02, case_03, case_15)
4. Advertisement caps & scope caps (case_01, case_16, case_26, case_35)
5. Runner-up funding & strict priority ordering (Policy 2; no proportional splitting)
6. Unallocated budget & proposed experiment separation (Policy 3; case_636, case_637)
7. Confounded experiments (case_32)
8. Stakeholder question coverage & evidence reference grounding
9. Allocation arithmetic & invalid rejection (all 15 validator rules)
10. Future (post-as_of) evidence rejection (including -/_ ID variants)
11. Atomic context writing & byte-for-byte Stage 1+2+3 prefix preservation
12. Pipeline resume, Stage 4-only regeneration & cascading invalidation (ProgressiveContextPipelineV4)
13. CSV output formatting, missing/duplicate case protection, checkpoint resume & reports (BatchEvaluationRunner)
14. LLM service hardening (GeminiStage4Service retries, finish reasons, .env allowlist, redaction, __cause__)

Constraints enforced:
- 100% offline: ZERO live Gemini API calls (injected fake clients / mock providers only).
- Uses dataset/sample_marketing_requests.csv & dataset/sample_output.csv ONLY.
- Uses tempfile.TemporaryDirectory() for all mutable workspace/context/dotenv/output files.
- Never modifies dataset/, workspace/, GOAL.md, POLICIES.md, or .env.
"""

from __future__ import annotations

from collections.abc import Callable
import csv
from dataclasses import replace
import hashlib
import json
import os
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace
from typing import Any
import unittest
from unittest.mock import patch

REPO_ROOT = Path(__file__).resolve().parents[2]
CODE_DIR = REPO_ROOT / "code"
DATASET_DIR = REPO_ROOT / "dataset"
SAMPLE_REQUESTS_CSV = DATASET_DIR / "sample_marketing_requests.csv"
SAMPLE_OUTPUT_CSV = DATASET_DIR / "sample_output.csv"
LIVE_WORKSPACE_DB = REPO_ROOT / "workspace" / "current_campaign.sqlite"
LIVE_CONTEXTS_DIR = REPO_ROOT / "workspace" / "contexts"

if str(CODE_DIR) not in sys.path:
    sys.path.insert(0, str(CODE_DIR))

from campaign_prep import (  # noqa: E402
    DatasetReader,
    initialize_empty_workspace,
)
from stage1_context import (  # noqa: E402
    REQUIRED_CONTEXT_SECTIONS,
    EvidenceRetriever,
    GeminiLLMService,
    LLMAPIError,
    LLMConfigurationError,
    LLMOutputTruncatedError,
    LLMRateLimitError,
    LLMRequest,
    LLMResponse,
    LLMResponseFormatError,
    LLMSafetyBlockedError,
    LLMTimeoutError,
    LLMUnexpectedFinishError,
    Stage1ContextPipeline,
    WorkspaceManager,
)
from stage1_context.models import CaseEvidenceBundle  # noqa: E402
from stage2_ads import (  # noqa: E402
    REQUIRED_STAGE2_SUBSECTIONS,
    STAGE2_HEADING,
    GeminiStage2ToolLoopService,
    Stage2LLMRequest,
    Stage2LLMResponse,
    ToolExecutionResult,
)
from stage3_experiments import (  # noqa: E402
    REQUIRED_STAGE3_SUBSECTIONS,
    STAGE3_HEADING,
    GeminiStage3Service,
    Stage3EvidenceBundle,
    Stage3ExperimentRetriever,
    Stage3LLMRequest,
    Stage3LLMResponse,
)
from stage4_decision import (  # noqa: E402
    OUTPUT_CSV_COLUMNS,
    REQUIRED_STAGE4_SUBSECTIONS,
    STAGE4_HEADING,
    AllocationItem,
    BatchEvaluationRunner,
    DeterministicDecisionPlan,
    GeminiStage4Service,
    ProgressiveContextPipelineV4,
    Stage3ContextInvalidError,
    Stage3ContextMissingError,
    Stage4ContextAppender,
    Stage4ContextWriteError,
    Stage4DecisionEngine,
    Stage4DecisionPipeline,
    Stage4DecisionRecord,
    Stage4DecisionValidator,
    Stage4LLMRequest,
    Stage4LLMResponse,
    Stage4PromptBuilder,
    Stage4ValidationError,
    evaluate_case_record,
    parse_llm_json_payload,
    render_stage4_markdown,
    sanitize_secret_text,
    split_stage4,
    split_stages_1234,
    validate_stage3_context_block,
)

_MODULE_TMP_DIR: tempfile.TemporaryDirectory[str] | None = None
_PATCHERS: list[Any] = []
_LIVE_SNAPSHOT_BEFORE: dict[str, str] = {}
_SAMPLE_CAMPAIGN_DBS: dict[str, Path] = {}
_SAMPLE_REQUESTS_BY_CASE: dict[str, dict[str, str]] = {}
_SAMPLE_OUTPUT_BY_CASE: dict[str, dict[str, str]] = {}


def _sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def _snapshot_live_files() -> dict[str, str]:
    snapshot: dict[str, str] = {}
    for p in (
        LIVE_WORKSPACE_DB,
        LIVE_CONTEXTS_DIR / "GOAL.md",
        LIVE_CONTEXTS_DIR / "POLICIES.md",
        SAMPLE_REQUESTS_CSV,
        SAMPLE_OUTPUT_CSV,
    ):
        if p.is_file():
            snapshot[p.relative_to(REPO_ROOT).as_posix()] = _sha256_file(p)
    if LIVE_CONTEXTS_DIR.is_dir():
        snapshot["__live_contexts_entries__"] = ",".join(
            sorted(entry.name for entry in LIVE_CONTEXTS_DIR.iterdir())
        )
    return snapshot


def setUpModule() -> None:
    """Isolate unit tests from developer-local .env and load read-only sample metadata."""
    global _MODULE_TMP_DIR, _LIVE_SNAPSHOT_BEFORE
    _LIVE_SNAPSHOT_BEFORE = _snapshot_live_files()
    _MODULE_TMP_DIR = tempfile.TemporaryDirectory()
    nonexistent_dotenv = Path(_MODULE_TMP_DIR.name) / "nonexistent.env"
    for cls in (
        GeminiLLMService,
        GeminiStage2ToolLoopService,
        GeminiStage3Service,
        GeminiStage4Service,
    ):
        patcher = patch.object(cls, "_DEFAULT_DOTENV_PATH", nonexistent_dotenv)
        patcher.start()
        _PATCHERS.append(patcher)

    with SAMPLE_REQUESTS_CSV.open("r", newline="", encoding="utf-8") as fh:
        for row in csv.DictReader(fh):
            _SAMPLE_REQUESTS_BY_CASE[row["case_id"]] = row
    with SAMPLE_OUTPUT_CSV.open("r", newline="", encoding="utf-8") as fh:
        for row in csv.DictReader(fh):
            _SAMPLE_OUTPUT_BY_CASE[row["case_id"]] = row


def tearDownModule() -> None:
    """Restore patched dotenv paths, clean up temp dir, and assert live files untouched."""
    global _MODULE_TMP_DIR
    while _PATCHERS:
        _PATCHERS.pop().stop()
    _SAMPLE_CAMPAIGN_DBS.clear()
    if _MODULE_TMP_DIR is not None:
        _MODULE_TMP_DIR.cleanup()
        _MODULE_TMP_DIR = None
    snapshot_after = _snapshot_live_files()
    if snapshot_after != _LIVE_SNAPSHOT_BEFORE:
        raise AssertionError(
            "Protected live workspace or dataset files changed during Stage 4 tests!"
        )


# ---------------------------------------------------------------------------
# Cached read-only sample SQLite DB helpers & deterministic fixtures
# ---------------------------------------------------------------------------


def _get_sample_campaign_db(campaign_id: str) -> Path:
    """Return a cached read-only temp SQLite DB populated for a sample campaign."""
    assert _MODULE_TMP_DIR is not None
    if campaign_id not in _SAMPLE_CAMPAIGN_DBS:
        db_path = Path(_MODULE_TMP_DIR.name) / "cached_dbs" / f"{campaign_id}.sqlite"
        initialize_empty_workspace(db_path)
        reader = DatasetReader(
            DATASET_DIR,
            requests_filename="sample_marketing_requests.csv",
        )
        bundle = reader.prepare_campaign(campaign_id)
        WorkspaceManager(db_path).populate_campaign(bundle, require_sample_dataset=True)
        _SAMPLE_CAMPAIGN_DBS[campaign_id] = db_path
    return _SAMPLE_CAMPAIGN_DBS[campaign_id]


def _load_sample_case_plan(
    case_id: str,
) -> tuple[CaseEvidenceBundle, Stage3EvidenceBundle, DeterministicDecisionPlan]:
    """Load CaseEvidenceBundle, Stage3EvidenceBundle, and DeterministicDecisionPlan for a sample case."""
    campaign_id = _SAMPLE_REQUESTS_BY_CASE[case_id]["campaign_id"]
    db_path = _get_sample_campaign_db(campaign_id)
    case_ev = EvidenceRetriever(db_path).retrieve_case_evidence(case_id)
    stage3_ev = Stage3ExperimentRetriever(db_path).retrieve_for_case(case_id)
    plan = Stage4DecisionEngine.compute(case_ev, stage3_ev)
    return case_ev, stage3_ev, plan


def _pick_record_citation(evidence: CaseEvidenceBundle) -> str:
    for grp in evidence.direct_ab_tests:
        return grp.comparison_id
    for dv in evidence.direct_deliveries:
        return dv.delivery.delivery_id
    for ad in evidence.campaign_ads:
        return ad.ad_id
    for sc in evidence.eligible_scopes:
        return sc.scope_id
    return evidence.case.case_id


def _build_valid_stage1_markdown(evidence: CaseEvidenceBundle) -> str:
    case = evidence.case
    rec_id = (
        evidence.direct_deliveries[0].delivery.delivery_id
        if evidence.direct_deliveries
        else _pick_record_citation(evidence)
    )
    blocks: list[str] = []
    for section in REQUIRED_CONTEXT_SECTIONS:
        if section == "Evidence References":
            body = (
                f"- Active case `{case.case_id}` in `{case.campaign_id}` grounded in "
                f"visible source record `{rec_id}` on or before cutoff `{case.as_of}`."
            )
        else:
            body = (
                f"Analytical summary for `{case.case_id}` (`{case.campaign_id}`) under "
                f"objective `{case.objective}` as of `{case.as_of}`, referencing `{rec_id}` "
                "strictly for descriptive context without budget allocation."
            )
        blocks.append(f"## {section}\n\n{body}")
    return "\n\n".join(blocks)


def _build_valid_stage2_markdown(evidence: CaseEvidenceBundle) -> str:
    case = evidence.case
    rec_id = _pick_record_citation(evidence)
    blocks: list[str] = []
    for sub in REQUIRED_STAGE2_SUBSECTIONS:
        body = (
            f"Stage 2 observational analysis for `{case.case_id}` (`{case.campaign_id}`) "
            f"as of `{case.as_of}` referencing `{rec_id}`. Summarizes creative and "
            "historical delivery patterns descriptively without causal overclaiming."
        )
        blocks.append(f"### {sub}\n\n{body}")
    return "\n\n".join(blocks)


def _build_valid_stage3_markdown(stage3_evidence: Stage3EvidenceBundle) -> str:
    case = stage3_evidence.case_evidence.case
    rec_id = _pick_record_citation(stage3_evidence.case_evidence)
    blocks: list[str] = []
    for sub in REQUIRED_STAGE3_SUBSECTIONS:
        body = (
            f"Stage 3 experiment analysis for `{case.case_id}` (`{case.campaign_id}`) "
            f"as of `{case.as_of}` referencing `{rec_id}`. Evaluates controlled A/B test "
            "design and validity descriptively without making budget allocations."
        )
        blocks.append(f"### {sub}\n\n{body}")
    return "\n\n".join(blocks)


def _write_stage123_context_file(
    *,
    contexts_dir: Path,
    case_ev: CaseEvidenceBundle,
    stage3_ev: Stage3EvidenceBundle,
) -> Path:
    """Write a canonical valid Stage 1 + Stage 2 + Stage 3 context file."""
    contexts_dir.mkdir(parents=True, exist_ok=True)
    case = case_ev.case
    s1_header = "\n".join(
        [
            f"# Case Context: `{case.case_id}`",
            "",
            "## Metadata",
            "",
            f"- **Campaign ID:** `{case.campaign_id}`",
            f"- **Case ID:** `{case.case_id}`",
            f"- **As-Of Cutoff:** `{case.as_of}`",
            "- **Generated At (UTC):** `2026-06-05T10:00:00Z`",
            "- **LLM Provider:** `fake`",
            "- **LLM Model:** `fake-stage1`",
        ]
    )
    s1 = s1_header + "\n\n" + _build_valid_stage1_markdown(case_ev) + "\n"

    s2_header = "\n".join(
        [
            f"## {STAGE2_HEADING}",
            "",
            "- **Stage:** Stage 2 — Advertisement and Performance Analysis",
            "- **Analysis Timestamp (UTC):** `2026-06-05T10:05:00Z`",
            f"- **Case ID:** `{case.case_id}`",
            f"- **Campaign ID:** `{case.campaign_id}`",
            f"- **As-Of Cutoff:** `{case.as_of}`",
            "- **LLM Provider:** `fake`",
            "- **LLM Model:** `fake-stage2`",
        ]
    )
    s2 = s2_header + "\n\n" + _build_valid_stage2_markdown(case_ev) + "\n"

    s3_header = "\n".join(
        [
            f"## {STAGE3_HEADING}",
            "",
            "- **Stage:** Stage 3 — Experiment Analysis",
            "- **Analysis Timestamp (UTC):** `2026-06-05T10:10:00Z`",
            f"- **Case ID:** `{case.case_id}`",
            f"- **Campaign ID:** `{case.campaign_id}`",
            f"- **As-Of Cutoff:** `{case.as_of}`",
            "- **LLM Provider:** `fake`",
            "- **LLM Model:** `fake-stage3`",
        ]
    )
    s3 = s3_header + "\n\n" + _build_valid_stage3_markdown(stage3_ev) + "\n"

    full = s1 + "\n" + s2 + "\n" + s3
    path = contexts_dir / f"{case.case_id}.md"
    path.write_text(full, encoding="utf-8", newline="\n")
    return path


def _build_valid_stage4_payload(
    plan: DeterministicDecisionPlan,
    *,
    creative_recommendations: list[dict[str, Any]] | None = None,
    comparisons: list[dict[str, Any]] | None = None,
    additional_evidence_refs: list[dict[str, str]] | None = None,
    rationale: str | None = None,
    stakeholder_answers: list[dict[str, Any]] | None = None,
    decision_conclusion: str | None = None,
) -> dict[str, Any]:
    """Build a valid, grounded Stage 4 LLM JSON payload matching the required schema."""
    default_rationale = (
        f"For {plan.case_id} ({plan.campaign_id}) as of {plan.as_of}, allocate "
        f"${plan.total_allocated_usd} across {len(plan.allocations)} placement(s) and retain "
        f"${plan.unallocated_budget_usd} unallocated under {plan.objective} and "
        f"{plan.secondary_metric} {plan.secondary_operator} {plan.secondary_limit_pct}%."
    )
    default_qa = [
        {
            "question": f"How should the ${plan.budget_usd} budget be allocated for {plan.case_id}?",
            "answer": default_rationale,
            "source_ids": [plan.case_id],
        }
    ]
    default_conclusion = (
        f"Allocated ${plan.total_allocated_usd} of ${plan.budget_usd}; "
        f"retained ${plan.unallocated_budget_usd} unallocated."
    )
    return {
        "creative_recommendations": (
            list(creative_recommendations) if creative_recommendations is not None else []
        ),
        "comparisons": list(comparisons) if comparisons is not None else [],
        "additional_evidence_refs": (
            list(additional_evidence_refs) if additional_evidence_refs is not None else []
        ),
        "rationale": rationale if rationale is not None else default_rationale,
        "stakeholder_answers": (
            list(stakeholder_answers) if stakeholder_answers is not None else default_qa
        ),
        "decision_conclusion": (
            decision_conclusion if decision_conclusion is not None else default_conclusion
        ),
    }


def _build_record_from_plan(
    plan: DeterministicDecisionPlan,
    payload: dict[str, Any] | None = None,
) -> Stage4DecisionRecord:
    p = payload if payload is not None else _build_valid_stage4_payload(plan)
    refs = list(plan.baseline_evidence_refs)
    seen = {r["source_id"] for r in refs}
    for extra in p.get("additional_evidence_refs", []):
        if extra["source_id"] not in seen:
            seen.add(extra["source_id"])
            refs.append(extra)
    return Stage4DecisionRecord(
        case_id=plan.case_id,
        allocations=plan.allocations,
        unallocated_budget_usd=plan.unallocated_budget_usd,
        decision_metrics=plan.decision_metrics,
        creative_recommendations=tuple(p.get("creative_recommendations", [])),
        comparisons=tuple(p.get("comparisons", [])),
        evidence_refs=tuple(refs),
        rationale=str(p.get("rationale", "")),
        stakeholder_answers=tuple(p.get("stakeholder_answers", [])),
        decision_conclusion=str(p.get("decision_conclusion", "")),
    )


class _FakeStage1LLM:
    def __init__(self, evidence_factory: Callable[[], CaseEvidenceBundle]) -> None:
        self._evidence_factory = evidence_factory
        self.calls: int = 0

    @property
    def provider_name(self) -> str:
        return "fake-stage1"

    @property
    def model_name(self) -> str:
        return "fake-stage1-model"

    def generate(self, request: LLMRequest) -> LLMResponse:
        self.calls += 1
        return LLMResponse(
            text=_build_valid_stage1_markdown(self._evidence_factory()),
            model_name=self.model_name,
            provider_name=self.provider_name,
            input_tokens=100,
            output_tokens=200,
            total_tokens=300,
            finish_reason="STOP",
        )


class _FakeStage2ToolProvider:
    def __init__(self, evidence_factory: Callable[[], CaseEvidenceBundle]) -> None:
        self._evidence_factory = evidence_factory
        self.calls: int = 0

    @property
    def provider_name(self) -> str:
        return "fake-stage2"

    @property
    def model_name(self) -> str:
        return "fake-stage2-model"

    def run_with_tools(
        self,
        request: Stage2LLMRequest,
        tool_executor: Callable[[str, Any], ToolExecutionResult],
    ) -> Stage2LLMResponse:
        self.calls += 1
        return Stage2LLMResponse(
            text=_build_valid_stage2_markdown(self._evidence_factory()),
            model_name=self.model_name,
            provider_name=self.provider_name,
            rounds_completed=1,
            tool_call_trace=(),
            input_tokens=120,
            output_tokens=240,
            thoughts_tokens=0,
            tool_use_prompt_tokens=0,
            total_tokens=360,
            finish_reason="STOP",
        )


class _FakeStage3LLM:
    def __init__(self, stage3_factory: Callable[[], Stage3EvidenceBundle]) -> None:
        self._stage3_factory = stage3_factory
        self.calls: int = 0

    @property
    def provider_name(self) -> str:
        return "fake-stage3"

    @property
    def model_name(self) -> str:
        return "fake-stage3-model"

    def generate(self, request: Stage3LLMRequest) -> Stage3LLMResponse:
        self.calls += 1
        return Stage3LLMResponse(
            text=_build_valid_stage3_markdown(self._stage3_factory()),
            model_name=self.model_name,
            provider_name=self.provider_name,
            input_tokens=150,
            output_tokens=300,
            total_tokens=450,
            finish_reason="STOP",
        )


class _FakeStage4LLM:
    """Configurable offline Stage4LLMProvider supporting sequences or factory callables."""

    def __init__(
        self,
        responder: str | dict[str, Any] | list[str | dict[str, Any]] | Callable[[Stage4LLMRequest], str | dict[str, Any]],
        *,
        model_name: str = "fake-stage4-model",
        provider_name: str = "fake-stage4",
    ) -> None:
        self._responder = responder
        self._model_name = model_name
        self._provider_name = provider_name
        self.calls: int = 0
        self.requests: list[Stage4LLMRequest] = []

    @property
    def provider_name(self) -> str:
        return self._provider_name

    @property
    def model_name(self) -> str:
        return self._model_name

    def generate(self, request: Stage4LLMRequest) -> Stage4LLMResponse:
        idx = self.calls
        self.calls += 1
        self.requests.append(request)
        if callable(self._responder):
            out = self._responder(request)
        elif isinstance(self._responder, list):
            out = self._responder[min(idx, len(self._responder) - 1)]
        else:
            out = self._responder
        text = json.dumps(out, ensure_ascii=False) if isinstance(out, dict) else str(out)
        return Stage4LLMResponse(
            text=text,
            model_name=self._model_name,
            provider_name=self._provider_name,
            input_tokens=200,
            output_tokens=150,
            thoughts_tokens=50,
            total_tokens=400,
            finish_reason="STOP",
        )


# ---------------------------------------------------------------------------
# 1. Primary Objective Ranking & Full 37/37 Exact Match Regression Test
# ---------------------------------------------------------------------------


class TestStage4DecisionEngineObjectivesAndRegression(unittest.TestCase):
    """Covers Area 1: Primary objectives (CPO, max_confirmed_outcomes, net_value) & 37/37 regression."""

    def test_all_37_sample_cases_exact_match_against_sample_output_csv(self) -> None:
        """Full 37/37 exact regression of Stage4DecisionEngine.compute() vs dataset/sample_output.csv."""
        self.assertEqual(len(_SAMPLE_REQUESTS_BY_CASE), 37)
        self.assertEqual(len(_SAMPLE_OUTPUT_BY_CASE), 37)

        for case_id, expected_row in _SAMPLE_OUTPUT_BY_CASE.items():
            with self.subTest(case_id=case_id):
                _, _, plan = _load_sample_case_plan(case_id)

                # 1. Exact allocations_json match
                exp_allocs = [
                    (a["ad_variant_id"], a["scope"]["scope_id"], float(a["allocation_usd"]))
                    for a in json.loads(expected_row["allocations_json"])
                ]
                got_allocs = [
                    (a.ad_variant_id, a.scope_id, float(a.allocation_usd))
                    for a in plan.allocations
                ]
                self.assertEqual(
                    set(got_allocs),
                    set(exp_allocs),
                    f"{case_id}: allocations mismatch: got={got_allocs}, expected={exp_allocs}",
                )
                self.assertEqual(len(got_allocs), len(exp_allocs))

                # 2. Exact unallocated_budget_usd match
                self.assertAlmostEqual(
                    float(plan.unallocated_budget_usd),
                    float(expected_row["unallocated_budget_usd"]),
                    places=6,
                    msg=f"{case_id}: unallocated_budget_usd mismatch",
                )

                # 3. Exact decision_metrics_json match
                exp_metrics = {
                    (m["ad_variant_id"], m["scope"]["scope_id"]): m
                    for m in json.loads(expected_row["decision_metrics_json"])
                }
                got_metrics = {
                    (m.ad_variant_id, m.scope_id): m.to_output_dict()
                    for m in plan.decision_metrics
                }
                self.assertEqual(
                    set(got_metrics.keys()),
                    set(exp_metrics.keys()),
                    f"{case_id}: decision_metrics key mismatch",
                )
                for pair, exp_m in exp_metrics.items():
                    got_m = got_metrics[pair]
                    for field in ("name", "unit", "value", "status"):
                        self.assertEqual(
                            got_m["primary"].get(field),
                            exp_m["primary"].get(field),
                            f"{case_id} {pair} primary.{field} mismatch",
                        )
                    for field in ("name", "unit", "value", "status", "limit", "operator", "meets_limit"):
                        self.assertEqual(
                            got_m["secondary"].get(field),
                            exp_m["secondary"].get(field),
                            f"{case_id} {pair} secondary.{field} mismatch",
                        )

    def test_primary_objective_cost_per_outcome_ranking(self) -> None:
        _, _, plan01 = _load_sample_case_plan("case_01")
        self.assertEqual(plan01.objective, "cost_per_outcome")
        self.assertEqual(
            [(a.ad_variant_id, a.scope_id, a.allocation_usd) for a in plan01.allocations],
            [("ad_13", "scope_29", 110), ("ad_12", "scope_110", 55)],
        )
        self.assertEqual(plan01.unallocated_budget_usd, 15)
        for m in plan01.decision_metrics:
            self.assertEqual(m.primary_name, "cost_per_outcome")
            self.assertEqual(m.primary_unit, "USD")

    def test_primary_objective_max_confirmed_outcomes_case_03(self) -> None:
        _, _, plan03 = _load_sample_case_plan("case_03")
        self.assertEqual(plan03.objective, "max_confirmed_outcomes")
        self.assertEqual(
            [(a.ad_variant_id, a.scope_id, a.allocation_usd) for a in plan03.allocations],
            [("ad_06", "scope_76", 73)],
        )
        self.assertEqual(plan03.unallocated_budget_usd, 112)
        for m in plan03.decision_metrics:
            self.assertEqual(m.primary_name, "max_confirmed_outcomes")
            self.assertEqual(m.primary_unit, "count")

    def test_primary_objective_net_value_case_12_and_case_27(self) -> None:
        _, _, plan12 = _load_sample_case_plan("case_12")
        self.assertEqual(plan12.objective, "net_value")
        self.assertEqual(
            [(a.ad_variant_id, a.scope_id, a.allocation_usd) for a in plan12.allocations],
            [("ad_53", "scope_101", 75), ("ad_53", "scope_46", 50)],
        )
        self.assertEqual(plan12.unallocated_budget_usd, 0)
        for m in plan12.decision_metrics:
            self.assertEqual(m.primary_name, "net_value")
            self.assertEqual(m.primary_unit, "USD")

        _, _, plan27 = _load_sample_case_plan("case_27")
        self.assertEqual(plan27.objective, "net_value")
        self.assertEqual(
            [(a.ad_variant_id, a.scope_id, a.allocation_usd) for a in plan27.allocations],
            [("ad_124", "scope_26", 84), ("ad_123", "scope_07", 86)],
        )
        self.assertEqual(plan27.unallocated_budget_usd, 27)


# ---------------------------------------------------------------------------
# 2. Secondary Metric Pending Behavior (Policy 1)
# ---------------------------------------------------------------------------


class TestStage4Policy1PendingSecondary(unittest.TestCase):
    """Covers Area 2: Pending secondary metric never funded + counterfactual accuracy."""

    def test_pending_secondary_never_funded_and_counterfactuals_case_04_13_19(self) -> None:
        # case_04: ad_15 pending in scope_69 (would NOT beat ad_16) and scope_103 ($0 cap -> None)
        _, _, plan04 = _load_sample_case_plan("case_04")
        funded04 = {(a.ad_variant_id, a.scope_id) for a in plan04.allocations}
        self.assertEqual(funded04, {("ad_16", "scope_69")})
        pending04 = {(p.ad_variant_id, p.scope_id): p for p in plan04.pending_evidence}
        self.assertIn(("ad_15", "scope_69"), pending04)
        self.assertFalse(pending04[("ad_15", "scope_69")].would_beat_current_scope_winner)
        self.assertIn(("ad_15", "scope_103"), pending04)
        self.assertIsNone(pending04[("ad_15", "scope_103")].would_beat_current_scope_winner)
        for pair in pending04:
            self.assertNotIn(pair, funded04)

        # case_13: ALL candidates pending secondary -> $0 allocated, $200 unallocated, all would_beat=True
        _, _, plan13 = _load_sample_case_plan("case_13")
        self.assertEqual(plan13.allocations, ())
        self.assertEqual(plan13.unallocated_budget_usd, 200)
        self.assertGreaterEqual(len(plan13.pending_evidence), 4)
        for p in plan13.pending_evidence:
            self.assertEqual(p.evidence_kind, "secondary")
            self.assertTrue(p.would_beat_current_scope_winner)

        # case_19: ad_84 pending in scope_74 WOULD beat confirmed winner ad_82, yet NOT funded
        _, _, plan19 = _load_sample_case_plan("case_19")
        funded19 = {(a.ad_variant_id, a.scope_id) for a in plan19.allocations}
        self.assertEqual(funded19, {("ad_82", "scope_74")})
        pending19 = {(p.ad_variant_id, p.scope_id): p for p in plan19.pending_evidence}
        self.assertIn(("ad_84", "scope_74"), pending19)
        self.assertTrue(pending19[("ad_84", "scope_74")].would_beat_current_scope_winner)
        self.assertEqual(pending19[("ad_84", "scope_74")].scope_winner_ad_id, "ad_82")
        self.assertNotIn(("ad_84", "scope_74"), funded19)


# ---------------------------------------------------------------------------
# 3, 4, 5. Scope Eligibility, Ad/Scope Caps, and Runner-Up Priority (Policy 2)
# ---------------------------------------------------------------------------


class TestStage4EligibilityCapsAndRunnerUp(unittest.TestCase):
    """Covers Areas 3, 4, and 5: Scope eligibility, caps, and Policy 2 runner-up funding."""

    def test_ineligible_and_peer_scopes_excluded_and_zero_cap_included_case_02_03_15(self) -> None:
        for cid, expected_zero_cap_scopes in (
            ("case_02", set()),
            ("case_03", {"scope_115"}),
            ("case_15", {"scope_73"}),
        ):
            with self.subTest(case_id=cid):
                case_ev, _, plan = _load_sample_case_plan(cid)
                inelig_ids = {s.scope_id for s in case_ev.ineligible_scopes}
                peer_ids = {s.scope_id for s in case_ev.peer_scopes}
                forbidden = inelig_ids | peer_ids

                metric_scopes = {m.scope_id for m in plan.decision_metrics}
                alloc_scopes = {a.scope_id for a in plan.allocations}

                self.assertTrue(metric_scopes.isdisjoint(forbidden))
                self.assertTrue(alloc_scopes.isdisjoint(forbidden))

                # $0-cap eligible scopes appear in decision_metrics with qualifies=False and $0 allocation
                for z_scope in expected_zero_cap_scopes:
                    self.assertEqual(plan.scope_caps_usd[z_scope], 0)
                    self.assertIn(z_scope, metric_scopes)
                    self.assertNotIn(z_scope, alloc_scopes)
                    z_items = [m for m in plan.decision_metrics if m.scope_id == z_scope]
                    self.assertTrue(len(z_items) > 0)
                    for zm in z_items:
                        self.assertFalse(zm.qualifies_for_funding)

    def test_ad_caps_and_scope_caps_enforced_case_01_16_26_35(self) -> None:
        # case_01: ad_12@scope_110 capped at $55 (< scope cap $70); scope_29 capped at $110
        _, _, p01 = _load_sample_case_plan("case_01")
        self.assertEqual(p01.ad_caps_usd.get(("ad_12", "scope_110")), 55)
        self.assertEqual(p01.scope_caps_usd.get("scope_29"), 110)
        self.assertEqual(p01.allocations[0].binding_constraint, "scope_cap")
        self.assertEqual(p01.allocations[1].binding_constraint, "ad_cap")
        self.assertEqual(p01.allocations[1].allocation_usd, 55)

        # case_35: ad_75@scope_126 capped at $0, ad_76@scope_126 capped at $50 (< scope cap $70)
        _, _, p35 = _load_sample_case_plan("case_35")
        self.assertEqual(p35.ad_caps_usd.get(("ad_75", "scope_126")), 0)
        self.assertEqual(p35.ad_caps_usd.get(("ad_76", "scope_126")), 50)
        self.assertEqual(
            [(a.ad_variant_id, a.scope_id, a.allocation_usd) for a in p35.allocations],
            [("ad_76", "scope_126", 50)],
        )
        self.assertEqual(p35.unallocated_budget_usd, 20)

    def test_runner_up_funded_only_when_leader_hits_ad_cap_no_proportional_splitting(self) -> None:
        # case_16: ad_69 hits $30 ad cap in scope_93 (cap $75) -> runner-up ad_70 gets $45 in scope_93
        _, _, p16 = _load_sample_case_plan("case_16")
        self.assertEqual(
            [(a.ad_variant_id, a.scope_id, a.allocation_usd, a.binding_constraint) for a in p16.allocations],
            [
                ("ad_69", "scope_93", 30, "ad_cap"),
                ("ad_70", "scope_121", 89, "scope_cap"),
                ("ad_70", "scope_93", 45, "scope_cap"),
            ],
        )
        self.assertEqual(p16.unallocated_budget_usd, 36)

        # case_26: ad_120 hits $25 ad cap in scope_70 (cap $105) -> runner-up ad_117 gets remaining $50 budget
        _, _, p26 = _load_sample_case_plan("case_26")
        self.assertEqual(
            [(a.ad_variant_id, a.scope_id, a.allocation_usd, a.binding_constraint) for a in p26.allocations],
            [
                ("ad_120", "scope_70", 25, "ad_cap"),
                ("ad_120", "scope_113", 87, "scope_cap"),
                ("ad_117", "scope_70", 50, "budget"),
            ],
        )
        self.assertEqual(p26.unallocated_budget_usd, 0)

        # No proportional splitting when leader has no ad cap: case_02 fills each scope with 1 winner
        _, _, p02 = _load_sample_case_plan("case_02")
        scopes_02 = [a.scope_id for a in p02.allocations]
        self.assertEqual(len(scopes_02), len(set(scopes_02)))


# ---------------------------------------------------------------------------
# 6 & 7. Unallocated Budget, Proposed Experiment Separation & Confounded Tests
# ---------------------------------------------------------------------------


class TestStage4Policy3AndConfoundedExperiments(unittest.TestCase):
    """Covers Areas 6 & 7: Policy 3 unallocated/proposed separation (case_636, case_637) & case_32."""

    def test_proposed_experiment_separation_and_feasibility_case_636_and_637(self) -> None:
        # case_636: $90 allocated, $60 unallocated; $50 test fits_budget=True
        ev636, _, plan636 = _load_sample_case_plan("case_636")
        self.assertEqual(plan636.total_allocated_usd, 90)
        self.assertEqual(plan636.unallocated_budget_usd, 60)
        prop_ok_636 = [
            {
                "status": "proposed",
                "comparison_id": None,
                "arms": ["A: current ad_139", "B: updated instruction"],
                "varied": ["verification instruction wording"],
                "held_fixed": ["audience", "placement", "budget"],
                "decision_rule": "Switch to B if CPO drops and failures <= 6%.",
                "estimated_cost_usd": 50,
                "available_for_test_usd": 60,
                "fits_budget": True,
            }
        ]
        rec636 = _build_record_from_plan(plan636, _build_valid_stage4_payload(plan636, comparisons=prop_ok_636))
        val636 = Stage4DecisionValidator.validate(rec636, plan636, ev636)
        self.assertTrue(val636.is_valid, val636.reasons)

        # case_637: $120 allocated, $30 unallocated; $50 test fits_budget=False
        ev637, _, plan637 = _load_sample_case_plan("case_637")
        self.assertEqual(plan637.total_allocated_usd, 120)
        self.assertEqual(plan637.unallocated_budget_usd, 30)
        prop_ok_637 = [
            {
                "status": "proposed",
                "comparison_id": None,
                "arms": ["A: current ad_139", "B: updated instruction"],
                "varied": ["verification instruction wording"],
                "held_fixed": ["audience", "placement", "budget"],
                "decision_rule": "Switch to B if CPO drops and failures <= 6%.",
                "estimated_cost_usd": 50,
                "available_for_test_usd": 30,
                "fits_budget": False,
            }
        ]
        rec637 = _build_record_from_plan(plan637, _build_valid_stage4_payload(plan637, comparisons=prop_ok_637))
        val637 = Stage4DecisionValidator.validate(rec637, plan637, ev637)
        self.assertTrue(val637.is_valid, val637.reasons)

        # Reject mismatched available_for_test_usd or wrong fits_budget
        prop_bad_avail = [dict(prop_ok_637[0], available_for_test_usd=60, fits_budget=True)]
        rec_bad_avail = _build_record_from_plan(plan637, _build_valid_stage4_payload(plan637, comparisons=prop_bad_avail))
        val_bad_avail = Stage4DecisionValidator.validate(rec_bad_avail, plan637, ev637)
        self.assertFalse(val_bad_avail.is_valid)
        self.assertTrue(any("Rule 11:" in r for r in val_bad_avail.reasons))

        prop_bad_fits = [dict(prop_ok_637[0], fits_budget=True)]
        rec_bad_fits = _build_record_from_plan(plan637, _build_valid_stage4_payload(plan637, comparisons=prop_bad_fits))
        val_bad_fits = Stage4DecisionValidator.validate(rec_bad_fits, plan637, ev637)
        self.assertFalse(val_bad_fits.is_valid)
        self.assertTrue(any("fits_budget" in r for r in val_bad_fits.reasons))

        # Reject non-null comparison_id on proposed comparison
        prop_bad_id = [dict(prop_ok_636[0], comparison_id="ab-test_99")]
        rec_bad_id = _build_record_from_plan(plan636, _build_valid_stage4_payload(plan636, comparisons=prop_bad_id))
        val_bad_id = Stage4DecisionValidator.validate(rec_bad_id, plan636, ev636)
        self.assertFalse(val_bad_id.is_valid)
        self.assertTrue(any("comparison_id=null" in r for r in val_bad_id.reasons))

    def test_confounded_experiment_case_32_surfaced_cleanly(self) -> None:
        ev32, s3_32, plan32 = _load_sample_case_plan("case_32")
        self.assertEqual(len(plan32.analyzed_comparisons_seed), 1)
        seed = plan32.analyzed_comparisons_seed[0]
        self.assertEqual(seed.comparison_id, "ab-test_32")
        self.assertEqual(seed.arms, ("arm_01", "arm_02"))
        varied_blob = " ".join(seed.varied).lower()
        self.assertIn("composition", varied_blob)
        self.assertIn("flavor", varied_blob)

        # Prompt surfaces ab-test_32 and enforces anti-confounding Policy 4 rule
        req = Stage4PromptBuilder().build_request(
            goal_markdown="# Goal",
            policies_markdown="# Policies",
            case_evidence=ev32,
            plan=plan32,
            stage3_evidence=s3_32,
        )
        self.assertIn("ab-test_32", req.user_prompt)
        self.assertIn("multiple variables changed", req.system_instruction)

        # Valid analyzed + proposed single-variable follow-up passes validation
        comps = [
            {
                "status": "analyzed",
                "comparison_id": "ab-test_32",
                "arms": ["arm_01", "arm_02"],
                "varied": ["flavor", "composition"],
                "held_fixed": ["audience", "placement", "caption", "spend"],
                "finding": (
                    "Oolong had 18 pickups ($2 CPO, 2% cancellations) vs matcha 12 pickups "
                    "($3 CPO, 3% cancellations); confounded because both flavor and cup count changed."
                ),
            },
            {
                "status": "proposed",
                "comparison_id": None,
                "arms": ["One-cup oolong still (ad_102)", "Two-cup oolong still"],
                "varied": ["cup count"],
                "held_fixed": ["oolong flavor", "audience", "placement", "caption", "arm spend"],
                "decision_rule": "Switch to two cups if CPO drops and cancellations stay <= 8%.",
            },
        ]
        rec32 = _build_record_from_plan(plan32, _build_valid_stage4_payload(plan32, comparisons=comps))
        val32 = Stage4DecisionValidator.validate(rec32, plan32, ev32)
        self.assertTrue(val32.is_valid, val32.reasons)


# ---------------------------------------------------------------------------
# 8, 9, 10. Stakeholder Coverage, Evidence Refs, All Validator Rules & Leakage
# ---------------------------------------------------------------------------


class TestStage4ValidatorAllRulesAndPostAsOfLeakage(unittest.TestCase):
    """Covers Areas 8, 9, and 10: Evidence grounding, invalid allocations, and post-as_of rejection."""

    def test_stakeholder_answers_rationale_and_fabricated_evidence_refs(self) -> None:
        ev01, _, plan01 = _load_sample_case_plan("case_01")
        payload = _build_valid_stage4_payload(plan01)
        rec = _build_record_from_plan(plan01, payload)
        md = render_stage4_markdown(plan01, payload, rec, generated_at="2026-06-05T10:15:00Z")

        val = Stage4DecisionValidator.validate(rec, plan01, ev01, md)
        self.assertTrue(val.is_valid, val.reasons)
        self.assertEqual(val.subsections_found, REQUIRED_STAGE4_SUBSECTIONS)
        self.assertTrue(len(rec.stakeholder_answers) >= 1)

        # Ground-truth evaluator verdict check
        verdict = evaluate_case_record(
            rec, plan01, ev01, md, ground_truth_row=_SAMPLE_OUTPUT_BY_CASE["case_01"]
        )
        self.assertEqual(verdict.verdict, "PASS")
        self.assertTrue(verdict.evidence_passed)
        self.assertTrue(verdict.reasoning_passed)
        self.assertTrue(verdict.decision_passed)
        self.assertTrue(verdict.ground_truth_allocations_match)
        self.assertTrue(verdict.ground_truth_unallocated_match)
        self.assertTrue(verdict.ground_truth_metrics_match)

        # Fabricated source_id rejected (Rule 13)
        bad_refs = tuple(list(rec.evidence_refs) + [{"source_id": "ad_9999", "detail": "Fabricated ad"}])
        rec_fab = replace(rec, evidence_refs=bad_refs)
        val_fab = Stage4DecisionValidator.validate(rec_fab, plan01, ev01)
        self.assertFalse(val_fab.is_valid)
        self.assertTrue(any("Rule 13:" in r and "ad_9999" in r for r in val_fab.reasons))

        # Empty evidence_refs rejected
        rec_empty_refs = replace(rec, evidence_refs=())
        self.assertFalse(Stage4DecisionValidator.validate(rec_empty_refs, plan01, ev01).is_valid)

        # Empty rationale and placeholder rationale rejected (Rule 14)
        self.assertFalse(Stage4DecisionValidator.validate(replace(rec, rationale="   "), plan01, ev01).is_valid)
        val_todo = Stage4DecisionValidator.validate(
            replace(rec, rationale="Allocate budget; TODO verify later."), plan01, ev01
        )
        self.assertFalse(val_todo.is_valid)
        self.assertTrue(any("Rule 14:" in r and "placeholder" in r for r in val_todo.reasons))

    def test_validator_rejects_all_invalid_allocation_and_arithmetic_defects(self) -> None:
        ev01, _, plan01 = _load_sample_case_plan("case_01")
        base_rec = _build_record_from_plan(plan01)

        # Rule 1: Invalid ad ID
        r_bad_ad = replace(
            base_rec,
            allocations=(AllocationItem("ad_9999", "scope_29", 110), AllocationItem("ad_12", "scope_110", 55)),
        )
        res = Stage4DecisionValidator.validate(r_bad_ad, plan01, ev01)
        self.assertFalse(res.is_valid)
        self.assertTrue(any("Rule 1:" in r for r in res.reasons))

        # Rule 2: Invalid scope ID
        r_bad_scope = replace(
            base_rec,
            allocations=(AllocationItem("ad_13", "scope_9999", 110), AllocationItem("ad_12", "scope_110", 55)),
        )
        res = Stage4DecisionValidator.validate(r_bad_scope, plan01, ev01)
        self.assertFalse(res.is_valid)
        self.assertTrue(any("Rule 2:" in r for r in res.reasons))

        # Rule 3: Ineligible scope (use an actual ineligible scope from case_02)
        ev02, _, plan02 = _load_sample_case_plan("case_02")
        base_rec02 = _build_record_from_plan(plan02)
        inelig_scope = ev02.ineligible_scopes[0].scope_id
        r_inelig = replace(
            base_rec02,
            allocations=(AllocationItem("ad_05", inelig_scope, 77), AllocationItem("ad_04", "scope_40", 77)),
        )
        res = Stage4DecisionValidator.validate(r_inelig, plan02, ev02)
        self.assertFalse(res.is_valid)
        self.assertTrue(any("Rule 3:" in r for r in res.reasons))

        # Rule 3 ($0-cap eligible scope) & Rule 4 (pending secondary funding)
        ev03, _, plan03 = _load_sample_case_plan("case_03")
        base_rec03 = _build_record_from_plan(plan03)
        r_zero_cap = replace(
            base_rec03,
            allocations=(AllocationItem("ad_06", "scope_76", 73), AllocationItem("ad_11", "scope_115", 10)),
            unallocated_budget_usd=102,
        )
        res = Stage4DecisionValidator.validate(r_zero_cap, plan03, ev03)
        self.assertFalse(res.is_valid)
        self.assertTrue(any("Rule 3:" in r and "$0" in r for r in res.reasons))
        self.assertTrue(any("Rule 4:" in r for r in res.reasons))

        # Rule 4: Pending secondary funding in active scope (case_19 ad_84@scope_74)
        ev19, _, plan19 = _load_sample_case_plan("case_19")
        base_rec19 = _build_record_from_plan(plan19)
        r_pending = replace(
            base_rec19,
            allocations=(AllocationItem("ad_84", "scope_74", 81),),
            unallocated_budget_usd=101,
        )
        res = Stage4DecisionValidator.validate(r_pending, plan19, ev19)
        self.assertFalse(res.is_valid)
        self.assertTrue(any("Rule 4:" in r and "Policy 1" in r for r in res.reasons))

        # Rule 5: Ad cap breach (ad_12@scope_110 capped at $55 -> attempt $65)
        r_ad_cap = replace(
            base_rec,
            allocations=(AllocationItem("ad_13", "scope_29", 110), AllocationItem("ad_12", "scope_110", 65)),
            unallocated_budget_usd=5,
        )
        res = Stage4DecisionValidator.validate(r_ad_cap, plan01, ev01)
        self.assertFalse(res.is_valid)
        self.assertTrue(any("Rule 5:" in r for r in res.reasons))

        # Rule 6: Scope cap breach (scope_29 capped at $110 -> attempt $120)
        r_scope_cap = replace(
            base_rec,
            allocations=(AllocationItem("ad_13", "scope_29", 120), AllocationItem("ad_12", "scope_110", 55)),
            unallocated_budget_usd=5,
        )
        res = Stage4DecisionValidator.validate(r_scope_cap, plan01, ev01)
        self.assertFalse(res.is_valid)
        self.assertTrue(any("Rule 6:" in r for r in res.reasons))

        # Rule 7: Over-budget allocation (> $180)
        r_over_budget = replace(
            base_rec,
            allocations=(AllocationItem("ad_13", "scope_29", 130), AllocationItem("ad_12", "scope_110", 60)),
            unallocated_budget_usd=0,
        )
        res = Stage4DecisionValidator.validate(r_over_budget, plan01, ev01)
        self.assertFalse(res.is_valid)
        self.assertTrue(any("Rule 7:" in r and "exceeds budget_usd" in r for r in res.reasons))

        # Rule 7: Negative & zero allocation amounts
        for bad_amt in (0, -10):
            r_bad_amt = replace(
                base_rec,
                allocations=(AllocationItem("ad_13", "scope_29", bad_amt), AllocationItem("ad_12", "scope_110", 55)),
            )
            res = Stage4DecisionValidator.validate(r_bad_amt, plan01, ev01)
            self.assertFalse(res.is_valid)
            self.assertTrue(any("Rule 7:" in r and "invalid allocation_usd" in r for r in res.reasons))

        # Rule 8: Duplicate (ad_id, scope_id)
        r_dup = replace(
            base_rec,
            allocations=(
                AllocationItem("ad_13", "scope_29", 55),
                AllocationItem("ad_13", "scope_29", 55),
                AllocationItem("ad_12", "scope_110", 55),
            ),
        )
        res = Stage4DecisionValidator.validate(r_dup, plan01, ev01)
        self.assertFalse(res.is_valid)
        self.assertTrue(any("Rule 8:" in r for r in res.reasons))

        # Rule 9: Rank-order violation (swapped order)
        r_order = replace(
            base_rec,
            allocations=(AllocationItem("ad_12", "scope_110", 55), AllocationItem("ad_13", "scope_29", 110)),
        )
        res = Stage4DecisionValidator.validate(r_order, plan01, ev01)
        self.assertFalse(res.is_valid)
        self.assertTrue(any("Rule 9:" in r for r in res.reasons))

        # Rule 10: Wrong unallocated_budget_usd
        r_unalloc = replace(base_rec, unallocated_budget_usd=99)
        res = Stage4DecisionValidator.validate(r_unalloc, plan01, ev01)
        self.assertFalse(res.is_valid)
        self.assertTrue(any("Rule 10:" in r for r in res.reasons))

        # raise_on_error=True raises Stage4ValidationError with reasons
        with self.assertRaises(Stage4ValidationError) as ctx:
            Stage4DecisionValidator.validate(r_unalloc, plan01, ev01, raise_on_error=True)
        self.assertTrue(len(ctx.exception.reasons) >= 1)

    def test_post_as_of_future_evidence_rejected_everywhere_including_variants(self) -> None:
        ev01, _, plan01 = _load_sample_case_plan("case_01")
        self.assertIn("secondary-report_05", ev01.excluded_post_as_of_source_ids)
        base_rec = _build_record_from_plan(plan01)

        # Test both exact hyphen form and underscore variant across all output fields
        for variant in ("secondary-report_05", "secondary_report_05", "SECONDARY_REPORT_05"):
            # 1. In rationale
            rec_rat = replace(base_rec, rationale=f"Based on {variant}, allocate $165.")
            res_rat = Stage4DecisionValidator.validate(rec_rat, plan01, ev01)
            self.assertFalse(res_rat.is_valid, f"Failed to reject {variant} in rationale")
            self.assertTrue(any("Post-as_of" in r for r in res_rat.reasons))

            # 2. In creative_recommendations_json
            rec_cr = replace(
                base_rec,
                creative_recommendations=(
                    {"ad_variant_id": "ad_13", "element": "CTA", "proposed_change": f"Adjust per {variant}"},
                ),
            )
            res_cr = Stage4DecisionValidator.validate(rec_cr, plan01, ev01)
            self.assertFalse(res_cr.is_valid, f"Failed to reject {variant} in creative_recommendations")
            self.assertTrue(any("Post-as_of" in r for r in res_cr.reasons))

            # 3. In comparisons_json
            rec_cmp = replace(
                base_rec,
                comparisons=(
                    {
                        "status": "analyzed",
                        "comparison_id": "ab-test_01",
                        "arms": ["arm_01", "arm_02"],
                        "varied": ["CTA"],
                        "held_fixed": ["audience"],
                        "finding": f"Confirmed via {variant}.",
                    },
                ),
            )
            res_cmp = Stage4DecisionValidator.validate(rec_cmp, plan01, ev01)
            self.assertFalse(res_cmp.is_valid, f"Failed to reject {variant} in comparisons")
            self.assertTrue(any("Post-as_of" in r for r in res_cmp.reasons))

            # 4. In evidence_refs_json
            rec_ref = replace(
                base_rec,
                evidence_refs=tuple(list(base_rec.evidence_refs) + [{"source_id": variant, "detail": "Future"}]),
            )
            res_ref = Stage4DecisionValidator.validate(rec_ref, plan01, ev01)
            self.assertFalse(res_ref.is_valid, f"Failed to reject {variant} in evidence_refs")

            # 5. In Stage 4 Markdown
            md = render_stage4_markdown(
                plan01, _build_valid_stage4_payload(plan01), base_rec, generated_at="2026-06-05T10:15:00Z"
            )
            leaked_md = md + f"\nNote referencing {variant}.\n"
            res_md = Stage4DecisionValidator.validate(base_rec, plan01, ev01, leaked_md)
            self.assertFalse(res_md.is_valid, f"Failed to reject {variant} in stage4_markdown")
            self.assertTrue(any("Post-as_of" in r for r in res_md.reasons))

    def test_stage4_markdown_heading_validation_rule_15(self) -> None:
        ev01, _, plan01 = _load_sample_case_plan("case_01")
        payload = _build_valid_stage4_payload(plan01)
        rec = _build_record_from_plan(plan01, payload)
        good_md = render_stage4_markdown(plan01, payload, rec, generated_at="2026-06-05T10:15:00Z")
        self.assertTrue(Stage4DecisionValidator.validate(rec, plan01, ev01, good_md).is_valid)

        # Missing one required H3 heading -> fails Rule 15
        bad_md = good_md.replace("### Decision Conclusion", "### Wrong Heading")
        res = Stage4DecisionValidator.validate(rec, plan01, ev01, bad_md)
        self.assertFalse(res.is_valid)
        self.assertTrue(any("Rule 15:" in r for r in res.reasons))

        # Placeholder inside Markdown -> fails Rule 15
        todo_md = good_md + "\nTBD\n"
        res_todo = Stage4DecisionValidator.validate(rec, plan01, ev01, todo_md)
        self.assertFalse(res_todo.is_valid)
        self.assertTrue(any("Rule 15:" in r and "placeholder" in r for r in res_todo.reasons))


# ---------------------------------------------------------------------------
# 11. Atomic Context Writing & Byte-for-Byte Prefix Preservation
# ---------------------------------------------------------------------------


class TestStage4ContextWriterAndAtomicPreservation(unittest.TestCase):
    """Covers Area 11: Exact 9 H3 headings and byte-for-byte Stage 1+2+3 prefix preservation."""

    def test_append_initial_and_regenerate_preserve_stage123_prefix_byte_for_byte(self) -> None:
        ev01, s3_01, plan01 = _load_sample_case_plan("case_01")
        payload1 = _build_valid_stage4_payload(plan01, decision_conclusion="Initial Stage 4 conclusion.")
        rec1 = _build_record_from_plan(plan01, payload1)
        md1 = render_stage4_markdown(plan01, payload1, rec1, generated_at="2026-06-05T10:15:00Z")

        with tempfile.TemporaryDirectory() as td:
            ctx_dir = Path(td) / "contexts"
            ctx_path = _write_stage123_context_file(contexts_dir=ctx_dir, case_ev=ev01, stage3_ev=s3_01)
            prefix_bytes_before = ctx_path.read_text(encoding="utf-8")
            prefix_sha_before = _sha256_text(prefix_bytes_before)

            appender = Stage4ContextAppender(ctx_dir)
            res1 = appender.append_stage4(
                case_id="case_01",
                campaign_id="campaign_03",
                expected_as_of=ev01.case.as_of,
                stage4_markdown=md1,
                cited_source_ids=("case_01",),
                regenerate=False,
                require_prior_stages=True,
                generated_at="2026-06-05T10:15:00Z",
            )
            self.assertFalse(res1.already_present)
            self.assertFalse(res1.replaced_existing_stage4)
            self.assertEqual(res1.prefix_sha256_before, prefix_sha_before)
            self.assertEqual(res1.prefix_sha256_after, prefix_sha_before)

            full_after_1 = ctx_path.read_text(encoding="utf-8")
            prefix_after_1, s4_after_1 = split_stage4(full_after_1)
            self.assertIsNotNone(s4_after_1)
            self.assertTrue(prefix_after_1.startswith(prefix_bytes_before))
            self.assertEqual(_sha256_text(prefix_after_1[: len(prefix_bytes_before)]), prefix_sha_before)

            # Verify exact 9 required H3 headings
            s1, s2, s3, s4 = split_stages_1234(full_after_1)
            self.assertIsNotNone(s1)
            self.assertIsNotNone(s2)
            self.assertIsNotNone(s3)
            self.assertIsNotNone(s4)
            val = Stage4DecisionValidator.validate(rec1, plan01, ev01, s4)
            self.assertTrue(val.is_valid, val.reasons)
            self.assertEqual(val.subsections_found, REQUIRED_STAGE4_SUBSECTIONS)

            # Regenerate Stage 4 -> prefix still identical byte-for-byte, Stage 4 content replaced
            payload2 = _build_valid_stage4_payload(plan01, decision_conclusion="Regenerated Stage 4 conclusion.")
            rec2 = _build_record_from_plan(plan01, payload2)
            md2 = render_stage4_markdown(plan01, payload2, rec2, generated_at="2026-06-05T10:20:00Z")
            res2 = appender.append_stage4(
                case_id="case_01",
                campaign_id="campaign_03",
                expected_as_of=ev01.case.as_of,
                stage4_markdown=md2,
                cited_source_ids=("case_01",),
                regenerate=True,
                require_prior_stages=True,
                generated_at="2026-06-05T10:20:00Z",
            )
            self.assertTrue(res2.replaced_existing_stage4)
            self.assertEqual(res2.prefix_sha256_before, res2.prefix_sha256_after)

            full_after_2 = ctx_path.read_text(encoding="utf-8")
            prefix_after_2, s4_after_2 = split_stage4(full_after_2)
            self.assertIsNotNone(s4_after_2)
            self.assertIn("Regenerated Stage 4 conclusion.", s4_after_2 or "")
            self.assertNotIn("Initial Stage 4 conclusion.", s4_after_2 or "")
            self.assertEqual(_sha256_text(prefix_after_2[: len(prefix_bytes_before)]), prefix_sha_before)

    def test_validation_failure_preserves_existing_context_file_byte_for_byte(self) -> None:
        ev01, s3_01, plan01 = _load_sample_case_plan("case_01")
        db_path = _get_sample_campaign_db("campaign_03")

        with tempfile.TemporaryDirectory() as td:
            ctx_dir = Path(td) / "contexts"
            ctx_path = _write_stage123_context_file(contexts_dir=ctx_dir, case_ev=ev01, stage3_ev=s3_01)
            file_sha_before = _sha256_file(ctx_path)

            # Fake LLM leaks post-as_of ID on both initial + repair attempt -> must fail without touching file
            bad_payload = _build_valid_stage4_payload(
                plan01,
                rationale="Leaked future evidence secondary-report_05 must be rejected.",
            )
            fake_llm = _FakeStage4LLM(bad_payload)
            pipe = Stage4DecisionPipeline(
                workspace_db_path=db_path,
                contexts_dir=ctx_dir,
                llm_provider=fake_llm,
            )
            with self.assertRaises(Stage4ValidationError):
                pipe.run(
                    case_id="case_01",
                    campaign_id="campaign_03",
                    require_prior_stages=True,
                    write_context=True,
                )
            self.assertEqual(fake_llm.calls, 2)
            self.assertEqual(_sha256_file(ctx_path), file_sha_before)

    def test_stage4_pipeline_repair_retry_recovers_on_second_attempt(self) -> None:
        ev01, s3_01, plan01 = _load_sample_case_plan("case_01")
        db_path = _get_sample_campaign_db("campaign_03")
        bad_payload = _build_valid_stage4_payload(
            plan01,
            additional_evidence_refs=[{"source_id": "ad_9999", "detail": "Fabricated"}],
        )
        good_payload = _build_valid_stage4_payload(plan01)

        with tempfile.TemporaryDirectory() as td:
            ctx_dir = Path(td) / "contexts"
            _write_stage123_context_file(contexts_dir=ctx_dir, case_ev=ev01, stage3_ev=s3_01)
            fake_llm = _FakeStage4LLM([bad_payload, good_payload])
            pipe = Stage4DecisionPipeline(
                workspace_db_path=db_path,
                contexts_dir=ctx_dir,
                llm_provider=fake_llm,
            )
            res = pipe.run(
                case_id="case_01",
                campaign_id="campaign_03",
                require_prior_stages=True,
                write_context=True,
            )
            self.assertEqual(fake_llm.calls, 2)
            self.assertEqual(res.llm_calls, 2)
            self.assertIn("VALIDATION ERRORS TO FIX IN THIS RETRY", fake_llm.requests[1].user_prompt)
            self.assertTrue(res.validation.is_valid)
            self.assertEqual(res.verdict.verdict, "PASS")

    def test_fence_safe_split_and_path_and_stage3_guards(self) -> None:
        sample_md = (
            "# Case Context: `case_01`\n\n"
            "```markdown\n"
            f"## {STAGE4_HEADING}\n"
            "Not a real heading\n"
            "```\n\n"
            f"## {STAGE4_HEADING}\n\nReal Stage 4 body.\n"
        )
        prefix, s4 = split_stage4(sample_md)
        self.assertIn("Not a real heading", prefix)
        self.assertIsNotNone(s4)
        self.assertIn("Real Stage 4 body.", s4 or "")

        with tempfile.TemporaryDirectory() as td:
            appender = Stage4ContextAppender(Path(td))
            with self.assertRaises(Stage4ContextWriteError):
                appender.context_path("../escape")
            with self.assertRaises(Stage4ContextWriteError):
                appender.context_path("GOAL")

        with self.assertRaises(Stage3ContextMissingError):
            validate_stage3_context_block(None, expected_case_id="case_01", expected_as_of="2026-06-05")
        with self.assertRaises(Stage3ContextInvalidError):
            validate_stage3_context_block(
                f"## {STAGE3_HEADING}\n\n### Missing Subsections\n",
                expected_case_id="case_01",
                expected_as_of="2026-06-05",
            )


# ---------------------------------------------------------------------------
# 12. ProgressiveContextPipelineV4 Resume, Regeneration & Cascading Invalidation
# ---------------------------------------------------------------------------


class TestStage4ProgressivePipelineV4(unittest.TestCase):
    """Covers Area 12: Resume skipping Stages 1-4, Stage 4-only regen, and cascading invalidation."""

    def test_progressive_v4_resume_stage4_regen_and_cascading_invalidation(self) -> None:
        ev01, s3_01, plan01 = _load_sample_case_plan("case_01")
        s1_llm = _FakeStage1LLM(lambda: ev01)
        s2_llm = _FakeStage2ToolProvider(lambda: ev01)
        s3_llm = _FakeStage3LLM(lambda: s3_01)
        s4_llm = _FakeStage4LLM(lambda _req: _build_valid_stage4_payload(plan01))

        with tempfile.TemporaryDirectory() as td:
            tmp = Path(td)
            db_path = tmp / "prog.sqlite"
            ctx_dir = tmp / "contexts"
            pipe = ProgressiveContextPipelineV4(
                dataset_dir=DATASET_DIR,
                workspace_db_path=db_path,
                contexts_dir=ctx_dir,
                stage1_llm_provider=s1_llm,
                stage2_tool_calling_provider=s2_llm,
                stage3_llm_provider=s3_llm,
                stage4_llm_provider=s4_llm,
                requests_csv_path=SAMPLE_REQUESTS_CSV,
            )

            # Run 1: Fresh execution runs Stages 1, 2, 3, 4
            r1 = pipe.run(campaign_id="campaign_03", case_id="case_01")
            self.assertFalse(r1.stage1_skipped)
            self.assertFalse(r1.stage2_skipped)
            self.assertFalse(r1.stage3_skipped)
            self.assertFalse(r1.stage4_result.skipped_llm)
            self.assertEqual((s1_llm.calls, s2_llm.calls, s3_llm.calls, s4_llm.calls), (1, 1, 1, 1))

            # Run 2: Resume skips valid Stages 1, 2, 3, AND 4 (zero new LLM calls)
            r2 = pipe.run(campaign_id="campaign_03", case_id="case_01")
            self.assertTrue(r2.stage1_skipped)
            self.assertTrue(r2.stage2_skipped)
            self.assertTrue(r2.stage3_skipped)
            self.assertTrue(
                r2.stage4_result.skipped_llm,
                "Stage 4 must skip LLM on resume when valid Stage 4 already exists.",
            )
            self.assertEqual(
                (s1_llm.calls, s2_llm.calls, s3_llm.calls, s4_llm.calls),
                (1, 1, 1, 1),
                "Resume must not make duplicate LLM calls for Stages 1-4.",
            )

            # Run 3: regenerate_stage4=True reruns ONLY Stage 4
            r3 = pipe.run(campaign_id="campaign_03", case_id="case_01", regenerate_stage4=True)
            self.assertTrue(r3.stage1_skipped)
            self.assertTrue(r3.stage2_skipped)
            self.assertTrue(r3.stage3_skipped)
            self.assertFalse(r3.stage4_result.skipped_llm)
            self.assertEqual((s1_llm.calls, s2_llm.calls, s3_llm.calls, s4_llm.calls), (1, 1, 1, 2))

            # Run 4: regenerate_stage3=True invalidates Stage 3 & Stage 4 (skips 1 & 2)
            r4 = pipe.run(campaign_id="campaign_03", case_id="case_01", regenerate_stage3=True)
            self.assertTrue(r4.stage1_skipped)
            self.assertTrue(r4.stage2_skipped)
            self.assertFalse(r4.stage3_skipped)
            self.assertFalse(r4.stage4_result.skipped_llm)
            self.assertEqual((s1_llm.calls, s2_llm.calls, s3_llm.calls, s4_llm.calls), (1, 1, 2, 3))

            # Run 5: regenerate_stage2=True invalidates Stage 2, Stage 3 & Stage 4 (skips 1 only)
            r5 = pipe.run(campaign_id="campaign_03", case_id="case_01", regenerate_stage2=True)
            self.assertTrue(r5.stage1_skipped)
            self.assertFalse(r5.stage2_skipped)
            self.assertFalse(r5.stage3_skipped)
            self.assertFalse(r5.stage4_result.skipped_llm)
            self.assertEqual((s1_llm.calls, s2_llm.calls, s3_llm.calls, s4_llm.calls), (1, 2, 3, 4))


# ---------------------------------------------------------------------------
# 13. BatchEvaluationRunner CSV Formatting, Checkpoint Resume & Reports
# ---------------------------------------------------------------------------


class TestStage4BatchEvaluationRunner(unittest.TestCase):
    """Covers Area 13: output.csv schema/order, evaluation.md, usage_report.md & checkpoint resume."""

    def test_batch_runner_csv_order_reports_and_checkpoint_resume_zero_duplicates(self) -> None:
        selected_ids = ["case_02", "case_01", "case_12"]
        plans_by_case = {cid: _load_sample_case_plan(cid)[2] for cid in selected_ids}

        def _respond(req: Stage4LLMRequest) -> dict[str, Any]:
            for cid, plan in plans_by_case.items():
                if f'"case_id": "{cid}"' in req.user_prompt:
                    return _build_valid_stage4_payload(plan)
            raise AssertionError("Unexpected case_id in BatchEvaluationRunner request")

        fake_llm = _FakeStage4LLM(_respond)

        with tempfile.TemporaryDirectory() as td:
            tmp = Path(td)
            # Create a miniature 3-case requests CSV in a specific non-alphabetical order
            # (DatasetReader expects requests file inside dataset_dir, so we pass sample_marketing_requests.csv
            # or symlink/copy into a temp dataset dir; let's create a clean temp dataset_dir with symlinks)
            mini_ds = tmp / "dataset"
            mini_ds.mkdir()
            for item in DATASET_DIR.iterdir():
                if item.name not in ("sample_marketing_requests.csv", "marketing_requests.csv"):
                    os.symlink(item, mini_ds / item.name)

            mini_req_csv = mini_ds / "sample_marketing_requests.csv"
            with SAMPLE_REQUESTS_CSV.open("r", newline="", encoding="utf-8") as src:
                reader = csv.DictReader(src)
                fieldnames = list(reader.fieldnames or [])
                rows_map = {r["case_id"]: r for r in reader}
            with mini_req_csv.open("w", newline="", encoding="utf-8") as dst:
                writer = csv.DictWriter(dst, fieldnames=fieldnames, lineterminator="\n")
                writer.writeheader()
                for cid in selected_ids:
                    writer.writerow(rows_map[cid])

            out_csv = tmp / "output.csv"
            eval_md = tmp / "evaluation" / "evaluation.md"
            usage_md = tmp / "evaluation" / "usage_report.md"
            ctx_dir = tmp / "contexts"
            cache_dir = tmp / "campaigns"
            ckpt_dir = tmp / "checkpoints"

            runner = BatchEvaluationRunner(
                dataset_dir=mini_ds,
                requests_csv=mini_req_csv,
                output_csv=out_csv,
                evaluation_md=eval_md,
                usage_report_md=usage_md,
                contexts_dir=ctx_dir,
                campaigns_cache_dir=cache_dir,
                checkpoints_dir=ckpt_dir,
                mode="fast_stage4",
                max_workers=2,
                resume=True,
                ground_truth_csv=SAMPLE_OUTPUT_CSV,
                llm_provider=fake_llm,
            )

            # Run 1: Executes all 3 cases
            summary1 = runner.run(run_id="unit_batch_test")
            self.assertEqual(summary1.total_cases, 3)
            self.assertEqual(summary1.completed_cases, 3)
            self.assertEqual(summary1.passed_cases, 3)
            self.assertEqual(summary1.failed_cases, 0)
            self.assertEqual(summary1.resumed_cases, 0)
            self.assertEqual(fake_llm.calls, 3)

            # Verify output.csv: exact 8 columns, exact input row order, valid JSON arrays, no missing/dups
            with out_csv.open("r", newline="", encoding="utf-8") as fh:
                csv_reader = csv.DictReader(fh)
                self.assertEqual(tuple(csv_reader.fieldnames or ()), OUTPUT_CSV_COLUMNS)
                out_rows = list(csv_reader)
            self.assertEqual([r["case_id"] for r in out_rows], selected_ids)
            self.assertEqual(len(set(r["case_id"] for r in out_rows)), 3)

            json_cols = (
                "allocations_json",
                "decision_metrics_json",
                "creative_recommendations_json",
                "comparisons_json",
                "evidence_refs_json",
            )
            for row in out_rows:
                for col in json_cols:
                    parsed = json.loads(row[col])
                    self.assertIsInstance(parsed, list, f"{row['case_id']}.{col} must be JSON array")
                self.assertTrue(row["rationale"].strip())

            # Verify evaluation.md has 1 verdict row per case
            eval_text = eval_md.read_text(encoding="utf-8")
            for cid in selected_ids:
                self.assertEqual(eval_text.count(f"| `{cid}` |"), 1)
            self.assertIn("Ground-Truth Comparison", eval_text)
            self.assertIn("Allocations `3/3`", eval_text)

            # Verify usage_report.md exists and reports tokens & cost
            usage_text = usage_md.read_text(encoding="utf-8")
            self.assertIn("Token Usage and Cost Report", usage_text)
            self.assertIn("Estimated Total Cost (USD)", usage_text)
            self.assertIn("Total Model Calls:** `3`", usage_text)

            # Run 2: Resume from JSONL checkpoint -> 0 duplicate LLM calls!
            summary2 = runner.run(run_id="unit_batch_test")
            self.assertEqual(summary2.resumed_cases, 3)
            self.assertEqual(summary2.completed_cases, 3)
            self.assertEqual(fake_llm.calls, 3, "Checkpoint resume must make 0 duplicate LLM calls.")

            # Run 3: Partial checkpoint resume (truncate checkpoint to first 1 line) -> only 2 new calls
            ckpt_file = ckpt_dir / "unit_batch_test.jsonl"
            lines = ckpt_file.read_text(encoding="utf-8").splitlines()
            ckpt_file.write_text(lines[0] + "\n", encoding="utf-8")
            summary3 = runner.run(run_id="unit_batch_test")
            self.assertEqual(summary3.resumed_cases, 1)
            self.assertEqual(summary3.completed_cases, 3)
            self.assertEqual(fake_llm.calls, 5)
            with out_csv.open("r", newline="", encoding="utf-8") as fh:
                resumed_rows = list(csv.DictReader(fh))
            self.assertEqual([r["case_id"] for r in resumed_rows], selected_ids)


# ---------------------------------------------------------------------------
# 14. GeminiStage4Service Hardening
# ---------------------------------------------------------------------------


class _FakeHTTPError(Exception):
    def __init__(self, message: str, *, code: int | None = None, status: str | None = None) -> None:
        super().__init__(message)
        self.code = code
        self.status = status


def _make_fake_genai_response(
    *,
    text: str | None = '{"rationale": "ok"}',
    finish_reason: str | None = "STOP",
    prompt_tokens: int = 100,
    candidates_tokens: int = 50,
    thoughts_tokens: int = 10,
    total_tokens: int = 160,
) -> Any:
    return SimpleNamespace(
        text=text,
        candidates=[SimpleNamespace(finish_reason=finish_reason)],
        usage_metadata=SimpleNamespace(
            prompt_token_count=prompt_tokens,
            candidates_token_count=candidates_tokens,
            thoughts_token_count=thoughts_tokens,
            total_token_count=total_tokens,
        ),
    )


class TestGeminiStage4ServiceHardening(unittest.TestCase):
    """Covers Area 14: Retries (429/503), finish reasons, .env allowlist, redaction & __cause__."""

    def _make_request(self) -> Stage4LLMRequest:
        return Stage4LLMRequest(
            system_instruction="Return strict JSON.",
            user_prompt="Synthesize Stage 4 decision.",
            temperature=0.0,
            max_output_tokens=1024,
            response_mime_type="application/json",
        )

    def test_retries_transient_429_and_503_and_succeeds(self) -> None:
        sleeps: list[float] = []
        responses: list[Any] = [
            _FakeHTTPError("429 RESOURCE_EXHAUSTED", code=429, status="RESOURCE_EXHAUSTED"),
            _FakeHTTPError("503 UNAVAILABLE", code=503, status="UNAVAILABLE"),
            _make_fake_genai_response(text='{"rationale": "recovered"}'),
        ]
        call_count = 0

        def _generate_content(**kwargs: Any) -> Any:
            nonlocal call_count
            item = responses[call_count]
            call_count += 1
            if isinstance(item, Exception):
                raise item
            return item

        fake_client = SimpleNamespace(models=SimpleNamespace(generate_content=_generate_content))
        svc = GeminiStage4Service(
            model_name="gemini-2.5-flash",
            load_dotenv=False,
            max_retries=3,
            backoff_seconds=1.0,
            client=fake_client,
            sleep_fn=sleeps.append,
            jitter_fn=lambda a, b: 0.0,
        )
        resp = svc.generate(self._make_request())
        self.assertEqual(call_count, 3)
        self.assertEqual(sleeps, [1.0, 2.0])
        self.assertEqual(resp.text, '{"rationale": "recovered"}')
        self.assertEqual(resp.finish_reason, "STOP")

    def test_exhausted_429_and_503_redact_secrets_and_suppress_cause(self) -> None:
        secret_key = "AIzaSyFAKEKEY1234567890ABCDEFGHijkl"

        # 429 exhausted -> LLMRateLimitError, secret redacted, __cause__ is None
        def _fail_429(**kwargs: Any) -> Any:
            raise _FakeHTTPError(f"Rate limit for key {secret_key}", code=429, status="RESOURCE_EXHAUSTED")

        client_429 = SimpleNamespace(models=SimpleNamespace(generate_content=_fail_429))
        svc_429 = GeminiStage4Service(
            load_dotenv=False,
            max_retries=1,
            backoff_seconds=0.0,
            client=client_429,
            sleep_fn=lambda _: None,
        )
        with self.assertRaises(LLMRateLimitError) as ctx429:
            svc_429.generate(self._make_request())
        self.assertIsNone(ctx429.exception.__cause__)
        self.assertNotIn(secret_key, str(ctx429.exception))
        self.assertIn("[REDACTED]", str(ctx429.exception))

        # 503 exhausted -> LLMAPIError, secret redacted, __cause__ is None
        def _fail_503(**kwargs: Any) -> Any:
            raise _FakeHTTPError(f"503 UNAVAILABLE key={secret_key}", code=503, status="UNAVAILABLE")

        client_503 = SimpleNamespace(models=SimpleNamespace(generate_content=_fail_503))
        svc_503 = GeminiStage4Service(
            load_dotenv=False,
            max_retries=1,
            backoff_seconds=0.0,
            client=client_503,
            sleep_fn=lambda _: None,
        )
        with self.assertRaises(LLMAPIError) as ctx503:
            svc_503.generate(self._make_request())
        self.assertIsNone(ctx503.exception.__cause__)
        self.assertEqual(ctx503.exception.status_code, 503)
        self.assertNotIn(secret_key, str(ctx503.exception))
        self.assertIn("[REDACTED]", str(ctx503.exception))

    def test_rejects_max_tokens_safety_unexpected_finish_and_empty_text(self) -> None:
        cases = [
            ("MAX_TOKENS", LLMOutputTruncatedError),
            ("SAFETY", LLMSafetyBlockedError),
            ("RECITATION", LLMUnexpectedFinishError),
        ]
        for finish_reason, exc_type in cases:
            with self.subTest(finish_reason=finish_reason):
                client = SimpleNamespace(
                    models=SimpleNamespace(
                        generate_content=lambda **kw: _make_fake_genai_response(finish_reason=finish_reason)
                    )
                )
                svc = GeminiStage4Service(load_dotenv=False, client=client)
                with self.assertRaises(exc_type):
                    svc.generate(self._make_request())

        # Empty text -> LLMResponseFormatError
        empty_client = SimpleNamespace(
            models=SimpleNamespace(
                generate_content=lambda **kw: _make_fake_genai_response(text="   ", finish_reason="STOP")
            )
        )
        svc_empty = GeminiStage4Service(load_dotenv=False, client=empty_client)
        with self.assertRaises(LLMResponseFormatError):
            svc_empty.generate(self._make_request())

    def test_dotenv_allowlist_and_secret_redaction_helper(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            env_file = Path(td) / ".env"
            env_file.write_text(
                "GEMINI_API_KEY=AIzaSyTESTKEY1234567890123456789012\n"
                "GEMINI_MODEL=gemini-custom-test\n"
                "AWS_SECRET_ACCESS_KEY=super-secret-aws\n"
                "UNRELATED_TOKEN=do-not-load\n",
                encoding="utf-8",
            )
            with patch.dict(os.environ, {}, clear=False):
                os.environ.pop("GEMINI_MODEL", None)
                os.environ.pop("AWS_SECRET_ACCESS_KEY", None)
                os.environ.pop("UNRELATED_TOKEN", None)
                svc = GeminiStage4Service(dotenv_path=env_file, load_dotenv=True)
                self.assertEqual(svc.model_name, "gemini-custom-test")
                self.assertIn("GEMINI_API_KEY", svc._dotenv_vars)
                self.assertIn("GEMINI_MODEL", svc._dotenv_vars)
                self.assertNotIn("AWS_SECRET_ACCESS_KEY", svc._dotenv_vars)
                self.assertNotIn("UNRELATED_TOKEN", svc._dotenv_vars)
                self.assertNotIn("AWS_SECRET_ACCESS_KEY", os.environ)
                self.assertNotIn("UNRELATED_TOKEN", os.environ)

        # sanitize_secret_text redacts both explicit secret and AIza... tokens
        raw = "Error calling with AIzaSyABCDEFGHIJKLMNOPQRSTUVWXYZ1234 and my-secret-token"
        cleaned = sanitize_secret_text(raw, secret="my-secret-token")
        self.assertNotIn("AIzaSy", cleaned)
        self.assertNotIn("my-secret-token", cleaned)
        self.assertEqual(cleaned.count("[REDACTED]"), 2)

        # parse_llm_json_payload strips fenced JSON cleanly
        parsed = parse_llm_json_payload('```json\n{"rationale": "ok"}\n```')
        self.assertEqual(parsed, {"rationale": "ok"})


if __name__ == "__main__":
    unittest.main()
