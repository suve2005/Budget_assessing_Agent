"""Validation and atomic Markdown persistence for Stage 1 case context files."""

from __future__ import annotations

from datetime import datetime, timezone
import os
from pathlib import Path
import re
import tempfile

from .models import (
    DEFAULT_CONTEXTS_DIR,
    GOAL_FILENAME,
    POLICIES_FILENAME,
    REQUIRED_CONTEXT_SECTIONS,
    RESERVED_CONTEXT_STEMS,
    AgentFoundation,
    CaseEvidenceBundle,
    ContextFileExistsError,
    ContextValidationError,
    ContextValidationResult,
    ContextWriteResult,
    LLMResponse,
    Stage1ContextError,
    natural_sort_key,
)

_REPO_ROOT: Path = Path(__file__).resolve().parents[2]
_SAFE_CASE_ID_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_-]*$")
_H2_LINE_RE = re.compile(r"^##\s+(.+?)\s*$")
_FENCE_RE = re.compile(r"^```")
_PLACEHOLDER_RE = re.compile(
    r"(?i)^\s*(?:todo|tbd|n/a|none|placeholder|lorem ipsum|\[insert[^\]]*\]|\.\.\.)\s*\.?\s*$"
)
_EXPLICIT_ALLOCATION_SCHEMA_RE = re.compile(
    r"(?i)\b(?:allocations_json|allocation_usd|unallocated_budget_usd)\b"
)
_EXPLICIT_ALLOCATION_HEADING_RE = re.compile(
    r"(?im)^\s*(?:#{1,6}\s*|\*\*)?(?:final\s+allocation|recommended\s+allocation|"
    r"budget\s+allocation\s+plan)\s*(?:\*\*)?\s*:"
)
_DIRECTIVE_ALLOCATION_RE = re.compile(
    r"(?i)\b(?:allocate|assign|fund|commit|book)\s+(?:up\s+to\s+)?"
    r"(?:usd\s*|\$\s*)\d[\d,]*(?:\.\d+)?(?:\s*usd)?\s+(?:to|for|on|in|into)\b"
)
_LEAVE_UNALLOCATED_RE = re.compile(
    r"(?i)\b(?:leave|keep|hold)\s+(?:usd\s*|\$\s*)\d[\d,]*(?:\.\d+)?(?:\s*usd)?\s+unallocated\b"
)
_NEGATION_CONTEXT_RE = re.compile(
    r"(?i)\b(?:not|never|no|do\s+not|does\s+not|must\s+not|should\s+not|"
    r"cannot|can't|won't|without|avoid|prohibit(?:ed|s|ing)?|refus(?:e|es|ing)|"
    r"refrain\s+from|instead\s+of|rather\s+than)\b"
)
_LEADING_H1_RE = re.compile(r"^\s*#\s+[^\n]+\n+")
_SUBSTANTIVE_CHAR_RE = re.compile(r"[A-Za-z0-9]")
_MIN_SECTION_BODY_CHARS: int = 20


def _utc_now_iso() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def _format_display_path(path: Path) -> str:
    """Format a path as a clean repo-relative POSIX string when inside repo root, else POSIX path."""
    if not path.is_absolute():
        return path.as_posix()
    for candidate_path, candidate_root in (
        (path, _REPO_ROOT),
        (path.resolve(), _REPO_ROOT.resolve()),
    ):
        try:
            return candidate_path.relative_to(candidate_root).as_posix()
        except ValueError:
            continue
    return path.as_posix()


def _extract_h2_sections(markdown: str) -> list[tuple[str, str]]:
    """Extract ordered (heading, body) pairs for top-level H2 headings outside code fences."""
    sections: list[tuple[str, list[str]]] = []
    in_fence = False
    for line in markdown.splitlines():
        if _FENCE_RE.match(line.strip()):
            in_fence = not in_fence
            if sections:
                sections[-1][1].append(line)
            continue
        if not in_fence:
            match = _H2_LINE_RE.match(line)
            if match is not None:
                sections.append((match.group(1).strip(), []))
                continue
        if sections:
            sections[-1][1].append(line)
    return [(heading, "\n".join(body_lines).strip()) for heading, body_lines in sections]


def _token_pattern(token: str) -> re.Pattern[str]:
    return re.compile(rf"(?<![A-Za-z0-9_/-]){re.escape(token)}(?![A-Za-z0-9_/-])")


def _has_unnegated_match(pattern: re.Pattern[str], text: str) -> str | None:
    """Return the first matched snippet that is not preceded by a negation in the same clause."""
    for line in text.splitlines():
        for match in pattern.finditer(line):
            prefix_start = max(0, match.start() - 120)
            prefix = line[prefix_start : match.start()]
            # Restrict negation check to the current sentence/clause without splitting decimals
            clause_prefix = re.split(r"\.(?!\d)|[;:!?]", prefix)[-1]
            if _NEGATION_CONTEXT_RE.search(clause_prefix):
                continue
            return match.group(0)
    return None


class ContextValidator:
    """Validates generated Stage 1 context Markdown for structure, grounding, and scope."""

    def validate(
        self,
        generated_markdown: str,
        evidence: CaseEvidenceBundle,
    ) -> ContextValidationResult:
        """Validate LLM-generated analytical Markdown against Stage 1 invariants."""
        reasons: list[str] = []

        if not isinstance(generated_markdown, str) or not generated_markdown.strip():
            raise ContextValidationError(
                f"Generated context for case '{evidence.case.case_id}' is empty.",
                reasons=("Generated Markdown content is empty.",),
            )

        # 1. Required 9 H2 sections: presence, uniqueness, exact order, substantive body
        extracted_sections = _extract_h2_sections(generated_markdown)
        found_headings = [heading for heading, _ in extracted_sections]
        heading_counts: dict[str, int] = {}
        for heading in found_headings:
            heading_counts[heading] = heading_counts.get(heading, 0) + 1

        missing_sections = [
            req for req in REQUIRED_CONTEXT_SECTIONS if heading_counts.get(req, 0) == 0
        ]
        if missing_sections:
            reasons.append(f"Missing required H2 section(s): {missing_sections}.")

        duplicate_sections = [
            req for req in REQUIRED_CONTEXT_SECTIONS if heading_counts.get(req, 0) > 1
        ]
        if duplicate_sections:
            reasons.append(f"Duplicate required H2 section(s): {duplicate_sections}.")

        present_required_in_found_order = [
            h for h in found_headings if h in REQUIRED_CONTEXT_SECTIONS
        ]
        expected_present_order = [
            req for req in REQUIRED_CONTEXT_SECTIONS if req in heading_counts
        ]
        if (
            not duplicate_sections
            and present_required_in_found_order != expected_present_order
        ):
            reasons.append(
                "Required H2 sections are out of order. "
                f"Expected order {list(REQUIRED_CONTEXT_SECTIONS)}, "
                f"found {present_required_in_found_order}."
            )

        body_by_heading: dict[str, str] = {}
        for heading, body in extracted_sections:
            if heading in REQUIRED_CONTEXT_SECTIONS and heading not in body_by_heading:
                body_by_heading[heading] = body

        for req in REQUIRED_CONTEXT_SECTIONS:
            if req not in body_by_heading:
                continue
            body = body_by_heading[req].strip()
            alnum_len = len(_SUBSTANTIVE_CHAR_RE.findall(body))
            if not body or alnum_len < _MIN_SECTION_BODY_CHARS or _PLACEHOLDER_RE.match(body):
                reasons.append(
                    f"Section '## {req}' has insufficient or placeholder content "
                    f"(alphanumeric length={alnum_len}, minimum={_MIN_SECTION_BODY_CHARS})."
                )

        # 2. Grounded source-ID citations
        cited_ids: list[str] = []
        for source_id in sorted(evidence.valid_source_ids, key=natural_sort_key):
            if _token_pattern(source_id).search(generated_markdown):
                cited_ids.append(source_id)

        if not cited_ids:
            reasons.append(
                "Generated context does not cite any valid visible source ID from the case evidence."
            )

        if evidence.direct_deliveries:
            record_level_ids = {
                *(s.scope_id for s in evidence.eligible_scopes),
                *(s.scope_id for s in evidence.ineligible_scopes),
                *(s.scope_id for s in evidence.unknown_eligibility_scopes),
                *(v.delivery.delivery_id for v in evidence.direct_deliveries),
                *(r.record.report_id for r in evidence.direct_outcome_reports),
                *(r.record.report_id for r in evidence.direct_secondary_reports),
                *(a.ad_id for a in evidence.campaign_ads),
            }
            if not any(cid in record_level_ids for cid in cited_ids):
                reasons.append(
                    "Generated context must cite at least one visible scope, delivery, "
                    "report, or ad ID when direct deliveries exist."
                )

        # 3. Zero post-as_of leaked IDs
        leaked_ids = [
            excluded_id
            for excluded_id in sorted(
                evidence.excluded_post_as_of_source_ids, key=natural_sort_key
            )
            if _token_pattern(excluded_id).search(generated_markdown)
        ]
        if leaked_ids:
            reasons.append(
                f"Generated context references post-as_of excluded source ID(s): {leaked_ids}."
            )

        # 4. Anti-allocation guardrail
        schema_match = _EXPLICIT_ALLOCATION_SCHEMA_RE.search(generated_markdown)
        if schema_match is not None:
            reasons.append(
                f"Anti-allocation violation: prohibited allocation field '{schema_match.group(0)}' found."
            )

        heading_match = _EXPLICIT_ALLOCATION_HEADING_RE.search(generated_markdown)
        if heading_match is not None:
            reasons.append(
                "Anti-allocation violation: prohibited final allocation header/label "
                f"'{heading_match.group(0).strip()}' found."
            )

        directive_match = _has_unnegated_match(_DIRECTIVE_ALLOCATION_RE, generated_markdown)
        if directive_match is not None:
            reasons.append(
                "Anti-allocation violation: prohibited dollar-to-target allocation directive "
                f"'{directive_match}' found."
            )

        unallocated_match = _has_unnegated_match(_LEAVE_UNALLOCATED_RE, generated_markdown)
        if unallocated_match is not None:
            reasons.append(
                "Anti-allocation violation: prohibited unallocated-budget directive "
                f"'{unallocated_match}' found."
            )

        if reasons:
            raise ContextValidationError(
                f"Generated Stage 1 context for case '{evidence.case.case_id}' failed "
                f"validation ({len(reasons)} issue(s)): " + " ".join(reasons),
                reasons=reasons,
            )

        return ContextValidationResult(
            is_valid=True,
            cited_source_ids=tuple(cited_ids),
            sections_found=tuple(found_headings),
        )


class ContextWriter:
    """Validates and atomically writes Stage 1 Markdown case context files."""

    def __init__(
        self,
        contexts_dir: Path | str = DEFAULT_CONTEXTS_DIR,
        *,
        validator: ContextValidator | None = None,
    ) -> None:
        self.contexts_dir: Path = Path(contexts_dir)
        self.validator: ContextValidator = validator or ContextValidator()

    def target_path(self, case_id: str) -> Path:
        """Return the validated target Markdown path for case_id (blocking traversal and reserved stems)."""
        if not isinstance(case_id, str) or not _SAFE_CASE_ID_RE.match(case_id):
            raise Stage1ContextError(
                f"Invalid or unsafe case_id for context filename: {case_id!r}."
            )
        if case_id.strip().lower() in RESERVED_CONTEXT_STEMS:
            raise Stage1ContextError(
                f"Reserved foundation document stem cannot be used as a case_id: {case_id!r}."
            )
        return self.contexts_dir / f"{case_id}.md"

    def check_can_write(self, case_id: str, *, regenerate: bool = False) -> Path:
        """Verify target path is safe and respect the overwrite guard before LLM invocation."""
        path = self.target_path(case_id)
        if path.exists():
            if path.is_dir():
                raise Stage1ContextError(
                    f"Target context path is a directory, not a file: {path}"
                )
            if path.stat().st_size > 0 and not regenerate:
                raise ContextFileExistsError(path)
        return path

    def render_markdown(
        self,
        evidence: CaseEvidenceBundle,
        llm_response: LLMResponse,
        generated_at: str,
        *,
        foundation: AgentFoundation | None = None,
    ) -> str:
        """Render the complete Markdown context document with standardized Metadata header."""
        case = evidence.case
        goal_path = (
            foundation.goal_path
            if foundation is not None
            else self.contexts_dir / GOAL_FILENAME
        )
        policies_path = (
            foundation.policies_path
            if foundation is not None
            else self.contexts_dir / POLICIES_FILENAME
        )
        goal_display = _format_display_path(goal_path)
        policies_display = _format_display_path(policies_path)

        meta_lines: list[str] = [
            f"# Case Context: {case.case_id}",
            "",
            "## Metadata",
            "",
            "- **Stage:** Stage 1 — Case Context Preparation (Non-Decision Analytical Context)",
            f"- **Case ID:** `{case.case_id}`",
            f"- **Campaign ID:** `{evidence.campaign_id}`",
            f"- **Campaign Title:** {evidence.campaign_title}",
            f"- **Brand:** `{evidence.brand_slug}`",
            f"- **Analysis Timestamp (UTC):** `{generated_at}`",
            f"- **LLM Provider:** `{llm_response.provider_name}`",
            f"- **LLM Model:** `{llm_response.model_name}`",
            f"- **GOAL Document Used:** `{goal_display}`",
            f"- **POLICIES Document Used:** `{policies_display}`",
            (
                "- **Foundation Governance:** Generated under the permanent `GOAL` and `POLICIES` "
                "agent foundation (priority: `GOAL` & `POLICIES` > campaign brief & case request; "
                "full foundation texts omitted for brevity)."
            ),
            f"- **As-Of Cutoff:** `{case.as_of}`",
            f"- **Decision Deadline:** `{case.decision_deadline}`",
            f"- **Case Budget (USD):** `${case.budget_usd:.2f}`",
            f"- **Objective:** `{case.objective}`",
            f"- **Success Event:** `{case.success_event}`",
        ]
        if case.outcome_value_usd is not None:
            meta_lines.append(f"- **Outcome Value (USD):** `${case.outcome_value_usd:.2f}`")
        if case.incentive_cost_usd is not None:
            meta_lines.append(f"- **Incentive Cost (USD):** `${case.incentive_cost_usd:.2f}`")
        meta_lines.extend(
            [
                (
                    f"- **Secondary Metric Limit:** `{case.secondary_metric}` "
                    f"`{case.secondary_operator}` `{case.secondary_limit_pct:g}%`"
                ),
                f"- **Campaign Brief Path:** `{evidence.brief_path}`",
            ]
        )
        if llm_response.total_tokens is not None:
            meta_lines.append(
                f"- **Token Usage:** input=`{llm_response.input_tokens}`, "
                f"output=`{llm_response.output_tokens}`, total=`{llm_response.total_tokens}`"
            )

        body = _LEADING_H1_RE.sub("", llm_response.text.strip(), count=1).strip()
        return "\n".join(meta_lines) + "\n\n" + body + "\n"

    def write_context(
        self,
        evidence: CaseEvidenceBundle,
        llm_response: LLMResponse,
        *,
        regenerate: bool = False,
        generated_at: str | None = None,
        foundation: AgentFoundation | None = None,
    ) -> ContextWriteResult:
        """Validate LLM output, enforce overwrite guard, and write atomically to disk."""
        validation = self.validator.validate(llm_response.text, evidence)
        path = self.check_can_write(evidence.case.case_id, regenerate=regenerate)
        overwrote_existing = path.exists() and path.stat().st_size > 0
        timestamp = generated_at if generated_at is not None else _utc_now_iso()
        rendered = self.render_markdown(
            evidence,
            llm_response,
            timestamp,
            foundation=foundation,
        )

        self.contexts_dir.mkdir(parents=True, exist_ok=True)
        tmp_path: Path | None = None
        try:
            with tempfile.NamedTemporaryFile(
                mode="w",
                encoding="utf-8",
                newline="\n",
                dir=self.contexts_dir,
                prefix=f".{evidence.case.case_id}.",
                suffix=".tmp",
                delete=False,
            ) as tmp_file:
                tmp_path = Path(tmp_file.name)
                tmp_file.write(rendered)
                tmp_file.flush()
                os.fsync(tmp_file.fileno())
            os.replace(tmp_path, path)
            tmp_path = None
        finally:
            if tmp_path is not None and tmp_path.exists():
                tmp_path.unlink(missing_ok=True)

        effective_goal_path = (
            foundation.goal_path
            if foundation is not None
            else self.contexts_dir / GOAL_FILENAME
        )
        effective_policies_path = (
            foundation.policies_path
            if foundation is not None
            else self.contexts_dir / POLICIES_FILENAME
        )

        return ContextWriteResult(
            case_id=evidence.case.case_id,
            campaign_id=evidence.campaign_id,
            output_path=path,
            overwrote_existing=overwrote_existing,
            cited_source_ids=validation.cited_source_ids,
            generated_at=timestamp,
            goal_path=effective_goal_path,
            policies_path=effective_policies_path,
        )


__all__ = [
    "ContextValidator",
    "ContextWriter",
]
