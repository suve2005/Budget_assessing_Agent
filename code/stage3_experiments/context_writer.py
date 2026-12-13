"""Stage 1+2 integrity checks, Stage 3 Markdown validation, and atomic append-only persistence."""

from __future__ import annotations

from datetime import datetime, timezone
import hashlib
import os
from pathlib import Path
import re
import tempfile

from stage1_context.models import (
    DEFAULT_CONTEXTS_DIR,
    RESERVED_CONTEXT_STEMS,
    natural_sort_key,
)
from stage2_ads.context_writer import (
    _CAUSAL_CLAUSE_SPLIT_RE,
    _CAUSAL_ISOLATION_RE,
    _CREATIVE_CAUSAL_VERB_RE,
    _has_unnegated_causal_match,
    _validate_report_dates,
    _validate_single_delivery_table_rows,
    split_stage1_and_stage2,
    validate_stage1_context_file,
)
from stage2_ads.models import (
    REQUIRED_STAGE2_SUBSECTIONS,
    STAGE2_HEADING,
)
from stage3_experiments.models import (
    REQUIRED_STAGE3_SUBSECTIONS,
    STAGE3_HEADING,
    ExperimentArmView,
    Stage2ContextInvalidError,
    Stage2ContextMissingError,
    Stage3AppendResult,
    Stage3ContextWriteError,
    Stage3EvidenceBundle,
    Stage3LLMResponse,
    Stage3ValidationError,
    Stage3ValidationResult,
)

_SAFE_CASE_ID_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_-]*$")
_FENCE_RE = re.compile(r"^```")
_H2_LINE_RE = re.compile(r"^##\s+(.+?)\s*$")
_H3_LINE_RE = re.compile(r"^###\s+(.+?)\s*$")
_TABLE_SEPARATOR_RE = re.compile(r"^\|?[\s:|-]+\|?$")
_SUBSTANTIVE_CHAR_RE = re.compile(r"[A-Za-z0-9]")
_MIN_SUBSECTION_ALNUM_CHARS: int = 30

_ANCHORED_PLACEHOLDER_RE = re.compile(
    r"(?i)^\s*(?:todo|tbd|n/a|none|placeholder|lorem ipsum|\[insert[^\]]*\]|\.\.\.)\s*\.?\s*$"
)
_INLINE_PLACEHOLDER_RE = re.compile(
    r"(?i)(?:\b(?:TBD|TODO|FIXME|XXX)\b|\[insert[^\]]*\])"
)

_META_CASE_ID_RE = re.compile(r"^\s*-\s+\*\*Case ID:\*\*\s+`([^`]+)`\s*$", re.MULTILINE)
_META_AS_OF_RE = re.compile(r"^\s*-\s+\*\*As-Of Cutoff:\*\*\s+`([^`]+)`\s*$", re.MULTILINE)
_TIMESTAMP_META_RE = re.compile(
    r"^\s*-\s+\*\*Analysis Timestamp \(UTC\):\*\*\s+`([^`]+)`",
    re.MULTILINE,
)

# ID-shaped token extractor for active-case isolation & unsupported ID detection
_ID_SHAPED_TOKEN_RE = re.compile(
    r"(?i)(?<![A-Za-z0-9_-])("
    r"ad[_-]?\d+:asset[_-]?\d+"
    r"|ab[-_]?test[_-]?\d+"
    r"|arm[_-]?\d+"
    r"|delivery[_-]?\d+"
    r"|ad[-_]?limit[_-]?\d+"
    r"|ad[_-]?\d+"
    r"|scope[_-]?\d+"
    r"|outcome[-_]?report[_-]?\d+"
    r"|secondary[-_]?report[_-]?\d+"
    r"|video[-_]?segment[_-]?\d+"
    r"|case[_-]?\d+"
    r"|campaign[_-]?\d+"
    r")(?![A-Za-z0-9_-])"
)

# Statistical significance & inferential statistics guardrails
_STAT_SIGNIFICANCE_RE = re.compile(
    r"(?i)(?:"
    r"\bstatistically\s+significant\b"
    r"|\bstatistical\s+significance\b"
    r"|\bsignificance\s+level\b"
    r"|\bp\s*[<≤=]\s*0?\.\d+\b"
    r"|\bp[- ]values?\b"
    r"|\bconfidence\s+intervals?\b"
    r"|\b\d{2}%\s*ci\b"
    r"|\bz[- ]?scores?\b"
    r"|\bt[- ]?tests?\b"
    r"|\bchi[- ]?square\b"
    r"|\bstatistical\s+power\b"
    r"|\bmargin\s+of\s+error\b"
    r"|\breject(?:s|ed|ing)?\s+the\s+null\b"
    r")"
)
_STAT_CLAUSE_SPLIT_RE = re.compile(
    r"(?i)\.(?!\d)|[;!?]|\b(?:but|yet|however|whereas|although|though)\b"
)
_STAT_NEGATION_RE = re.compile(
    r"(?i)\b(?:not|never|no|none|neither|nor|do\s+not|does\s+not|did\s+not|"
    r"cannot|can't|could\s+not|couldn't|unable|unavailable|absent|missing|"
    r"without|lacks?|lacking|uncomputable|unverifiable|unknown|omit(?:s|ted|ting)?|"
    r"avoid(?:s|ing)?|prohibit(?:ed|s|ing)?|refrain(?:s|ing)?\s+from|"
    r"not\s+(?:available|calculated|computed|determined|provided|reported|possible|supported)|"
    r"cannot\s+(?:be\s+)?(?:determined|computed|assessed|established|tested|calculated))\b"
)

# Stage 3 causal challenge/rejection framing patterns (exempts quoted/challenged Stage 2 claims)
_STAGE3_CAUSAL_PREFIX_SPLIT_RE = re.compile(
    r"(?i)\.(?!\d)|[;!?]|\b(?:but|yet|however|whereas|although|though)\b"
)
_STAGE3_CAUSAL_SUFFIX_SPLIT_RE = re.compile(r"\.(?!\d)|[;!?]")
_STAGE3_CAUSAL_CHALLENGE_PREFIX_RE = re.compile(
    r"(?i)\b(?:"
    r"challeng(?:e|es|ed|ing)"
    r"|reject(?:s|ed|ing)?"
    r"|refut(?:e|es|ed|ing)"
    r"|disput(?:e|es|ed|ing)"
    r"|qualif(?:y|ies|ied|ying)"
    r"|unverified\s+claim"
    r"|unsupported\s+claim"
    r"|cannot\s+claim"
    r"|do\s+not\s+claim"
    r"|cannot\s+(?:be\s+)?(?:claimed|substantiated|validated|verified|proven|isolated|attributed)"
    r")\b"
)
_STAGE3_CAUSAL_CHALLENGE_SUFFIX_RE = re.compile(
    r"(?i)\b(?:"
    r"(?:is|are|was|were|remains?)\s+(?:unsupported|not\s+supported|unverified|"
    r"unsubstantiated|unproven|challenged|disputed|refuted|rejected|"
    r"observational(?:\s+only)?|non[- ]causal)"
    r"|cannot\s+be\s+(?:claimed|substantiated|validated|verified|proven|isolated|attributed)"
    r"|lacks?\s+causal"
    r"|not\s+(?:established|proven|proved|supported|validated|verified|substantiated)"
    r")\b"
)

# Anti-allocation / decision-boundary patterns (ported from Stage 2 + Stage 3 extensions)
_EXPLICIT_ALLOCATION_SCHEMA_RE = re.compile(
    r"(?i)\b(?:allocations_json|allocation_usd|unallocated_budget_usd)\b"
)
_ALLOCATION_LABEL_PHRASES = (
    r"(?:final\s+allocation|recommended\s+allocation|proposed\s+allocation|"
    r"budget\s+allocation(?:\s+plan)?|allocation\s+plan|budget\s+split|spend\s+plan)"
)
_EXPLICIT_ALLOCATION_HEADING_RE = re.compile(
    rf"(?im)^\s*(?:"
    rf"#{{1,6}}\s+(?:\*\*)?{_ALLOCATION_LABEL_PHRASES}(?:\*\*)?(?:\s*(?::|[-—].*)?|$)"
    rf"|(?:[-*]\s+)?\*\*{_ALLOCATION_LABEL_PHRASES}:\*\*"
    rf"|(?:[-*]\s+)?\*\*{_ALLOCATION_LABEL_PHRASES}\*\*\s*:?\s*$"
    rf"|(?:[-*]\s+)?(?:\*\*)?{_ALLOCATION_LABEL_PHRASES}(?:\*\*)?\s*:"
    rf"|(?:[^|\n]*\|)+\s*(?:\*\*)?{_ALLOCATION_LABEL_PHRASES}(?:\*\*)?\s*:?\s*(?:\||$)"
    rf")"
)
_ALLOC_MODIFIERS = (
    r"(?:(?:up\s+to|approximately|about|roughly|around|nearly|at\s+least|at\s+most|"
    r"the\s+remaining|remaining|all(?:\s+of)?(?:\s+the)?(?:\s+remaining)?)\s+)*"
)
_ALLOC_AMOUNT = (
    r"(?:"
    r"(?:usd\s*|\$\s*)\d[\d,]*(?:\.\d+)?(?:\s*(?:usd|dollars?)\b)?"
    r"|\d[\d,]*(?:\.\d+)?\s*(?:%(?:\s+of\s+(?:the\s+)?(?:remaining\s+)?budget\b)?|"
    r"\b(?:percent(?:\s+of\s+(?:the\s+)?(?:remaining\s+)?budget\b)?|usd|dollars?)\b)"
    r")"
)
_ALLOC_VERBS = (
    r"(?:allocat(?:e|es|ing)|assign(?:s|ing)?|fund(?:s|ing)?|commit(?:s|ting)?|"
    r"book(?:s|ing)?|spend(?:s|ing)?|invest(?:s|ing)?|deploy(?:s|ing)?|"
    r"reserv(?:e|es|ing)|dedicat(?:e|es|ing)|shift(?:s|ing)?|direct(?:s|ing)?|"
    r"put(?:s|ting)?)"
)
_TARGET_FIRST_VERBS = (
    r"(?:fund(?:s|ing)?|allocat(?:e|es|ing)|book(?:s|ing)?|assign(?:s|ing)?|"
    r"commit(?:s|ting)?|invest(?:s|ing)?|spend(?:s|ing)?|deploy(?:s|ing)?|"
    r"reserv(?:e|es|ing)|dedicat(?:e|es|ing))"
)
_NON_TARGET_NOUNS = (
    r"(?:cap|caps|limit|limits|ceiling|threshold|budget|history|data|total|"
    r"amount|level|rate|efficiency|metric|per|report|reports|evidence|window)"
)
_DIRECTIVE_ALLOCATION_RE = re.compile(
    rf"(?i)\b{_ALLOC_VERBS}\s+{_ALLOC_MODIFIERS}{_ALLOC_AMOUNT}\s+"
    rf"(?:to|for|on|in|into|toward|towards)\b"
)
_TARGET_FIRST_ALLOCATION_RE = re.compile(
    rf"(?i)\b{_TARGET_FIRST_VERBS}\s+(?:the\s+)?"
    rf"(?!{_NON_TARGET_NOUNS}\b)[`'\"]?[A-Za-z0-9_][A-Za-z0-9_.:/-]*[`'\"]?"
    rf"(?:\s+(?!with\b|for\b|at\b)[`'\"]?[A-Za-z0-9_][A-Za-z0-9_.:/-]*[`'\"]?){{0,2}}"
    rf"\s+(?:with|for|at)\s+{_ALLOC_MODIFIERS}{_ALLOC_AMOUNT}"
)
_LEAVE_UNALLOCATED_RE = re.compile(
    rf"(?i)\b(?:leav(?:e|es|ing)|keep(?:s|ing)?|hold(?:s|ing)?|retain(?:s|ing)?)\s+"
    rf"{_ALLOC_MODIFIERS}{_ALLOC_AMOUNT}\s+(?:as\s+)?unallocated\b"
)
_DECISION_LABEL_PHRASES = (
    r"(?:primary\s+recommendation|secondary\s+recommendation|final\s+recommendation|"
    r"recommended\s+winner|recommended\s+ad(?:vertisement)?|booking\s+decision)"
)
_DECISION_LABEL_RE = re.compile(
    rf"(?i)(?:"
    rf"^\s*#{{1,6}}\s+(?:\*\*)?{_DECISION_LABEL_PHRASES}(?:\*\*)?(?:\s*(?::|[-—].*)?|$)"
    rf"|\*\*{_DECISION_LABEL_PHRASES}\s*:\*\*"
    rf"|\*\*{_DECISION_LABEL_PHRASES}\s*:[^*\n]+\*\*"
    rf"|\*\*{_DECISION_LABEL_PHRASES}\*\*\s*:"
    rf"|\b{_DECISION_LABEL_PHRASES}\s*:"
    rf")"
)
_PRESCRIPTIVE_UNALLOCATED_RE = re.compile(
    r"(?i)\b(?:must|should|shall|will|needs?\s+to|has\s+to|have\s+to|ought\s+to)\s+"
    r"(?:[^,;:.!?]{0,45}\s+)?"
    r"(?:remain|stay|be\s+left|be\s+held|be\s+kept)\s+(?:as\s+)?unallocated\b"
)
_AMOUNTLESS_FUNDING_DIRECTIVE_RE = re.compile(
    r"(?i)(?:"
    r"\brecommend(?:s|ing)?\s+(?:funding|booking|selecting|investing\s+in)\b"
    r"|\bselect(?:s|ing)?\s+\S+\s+for\s+funding\b"
    r"|\b(?:allocate|deploy|reserve|commit|assign|spend)\s+"
    r"(?:the\s+|remaining\s+)?budget\s+(?:to|for|on|in|into)\b"
    r")"
)

_CLAUSE_SPLIT_RE = re.compile(
    r"(?i),|\.(?!\d)|[;:!?]|\b(?:so|therefore|thus|hence|consequently|but|yet|however)\b"
)
_MODAL_CLAUSE_SPLIT_RE = re.compile(
    r"(?i),|\.(?!\d)|[;:!?]|\b(?:and|or|so|therefore|thus|hence|consequently|but|yet|however)\b"
)
_NEGATION_LOOKBACK_CHARS: int = 45
_ANALYTICAL_LOOKBACK_CHARS: int = 90
# Clean allocation-only negation context (NO poisoned 'unknown'/'missing' words)
_ALLOC_NEGATION_CONTEXT_RE = re.compile(
    r"(?i)\b(?:not|never|do\s+not|does\s+not|must\s+not|should\s+not|"
    r"cannot|can't|won't|don't|doesn't|mustn't|shouldn't|"
    r"without|avoid(?:s|ing)?|prohibit(?:ed|s|ing)?|refus(?:e|es|ing)|"
    r"refrain(?:s|ing)?\s+from|forbid(?:s|den|ding)?)\b"
)
_ANALYTICAL_FRAMING_RE = re.compile(
    r"(?i)(?:"
    r"\b(?:asks?|asking|asked|questions?|questioning|inquir(?:e|es|ing)|"
    r"requests?|requesting|wants?\s+to\s+know|evaluat(?:e|es|ing)|"
    r"assess(?:es|ing)?|determin(?:e|es|ing)|explor(?:e|es|ing))\b"
    r"[^,;:.!?]{0,30}\b(?:how(?:\s+best)?|whether)\s+to\s*$"
    r"|\bwhether\b[^,;:.!?]{0,40}$"
    r"|\b(?:allows?|allowing|permits?|permitting|caps?|capping|limits?|limiting|"
    r"supports?|supporting|can\s+accommodate|eligible\s+for|eligibility\s+for|"
    r"capacity\s+(?:for|to)|headroom\s+(?:for|to))\s+(?:to\s+)?$"
    r"|\b(?:historical(?:ly)?|prior|past|observed|previously|recorded)\b"
    r"[^,;:.!?]{0,40}\b(?:reports?|reported|reporting|shows?|showed|shown|showing|"
    r"recorded|records?|spent|reflects?|indicates?|documents?|logged|observed)\s+"
    r"(?:(?:an?|the)\s+)?$"
    r")"
)

_EMPHASIS_UNDERSCORE_RE = re.compile(r"(?<!\w)_+|_+(?!\w)")
_NUMBER_RE = re.compile(r"-?\$?\s*(\d[\d,]*(?:\.\d+)?)\s*%?")
_NON_NUMERIC_CELL_RE = re.compile(
    r"(?i)^\s*[`*_]*(?:pending|unavailable|unknown|none|n/?a|—|-|null)[`*_]*\s*$"
)


def _utc_now_iso() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def _sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def _strip_markdown_formatting(line: str) -> str:
    """Produce a Markdown-stripped shadow line while preserving snake_case IDs."""
    cleaned = line.replace("`", "").replace("*", "")
    cleaned = _EMPHASIS_UNDERSCORE_RE.sub("", cleaned)
    return cleaned


def _token_pattern(token: str, *, case_insensitive: bool = False) -> re.Pattern[str]:
    flags = re.IGNORECASE if case_insensitive else 0
    if "/" in token:
        return re.compile(
            rf"(?<![A-Za-z0-9_/-]){re.escape(token)}(?![A-Za-z0-9_/-])",
            flags,
        )
    return re.compile(
        rf"(?<![A-Za-z0-9_-]){re.escape(token)}(?![A-Za-z0-9_-])",
        flags,
    )


def _iter_non_fenced_lines(markdown: str) -> list[str]:
    lines: list[str] = []
    in_fence = False
    for line in markdown.splitlines():
        if _FENCE_RE.match(line.strip()):
            in_fence = not in_fence
            continue
        if not in_fence:
            lines.append(line)
    return lines


def _extract_h2_headings(markdown: str) -> list[str]:
    headings: list[str] = []
    in_fence = False
    for line in markdown.splitlines():
        if _FENCE_RE.match(line.strip()):
            in_fence = not in_fence
            continue
        if not in_fence:
            match = _H2_LINE_RE.match(line)
            if match is not None:
                headings.append(match.group(1).strip())
    return headings


def _extract_h3_subsections(markdown: str) -> tuple[str, list[tuple[str, str]]]:
    """Return (preamble_before_first_h3, [(h3_heading, body), ...]) ignoring fenced blocks."""
    preamble_lines: list[str] = []
    sections: list[tuple[str, list[str]]] = []
    in_fence = False
    for line in markdown.splitlines():
        if _FENCE_RE.match(line.strip()):
            in_fence = not in_fence
            if sections:
                sections[-1][1].append(line)
            else:
                preamble_lines.append(line)
            continue
        if not in_fence:
            match = _H3_LINE_RE.match(line)
            if match is not None:
                sections.append((match.group(1).strip(), []))
                continue
        if sections:
            sections[-1][1].append(line)
        else:
            preamble_lines.append(line)
    preamble = "\n".join(preamble_lines).strip()
    return preamble, [
        (heading, "\n".join(body_lines).strip()) for heading, body_lines in sections
    ]


def _strip_optional_leading_stage3_heading(markdown: str) -> str:
    lines = markdown.strip().splitlines()
    if lines:
        match = _H2_LINE_RE.match(lines[0])
        if match is not None and match.group(1).strip() == STAGE3_HEADING:
            return "\n".join(lines[1:]).strip()
    return markdown.strip()


def split_stage3(full_content: str) -> tuple[str, str | None]:
    """Split a case context Markdown file into (stage1_plus_stage2_prefix, stage3_or_none).

    Splits strictly on an exact `## Stage 3 — Experiment Analysis` heading outside fenced
    code blocks, preserving the Stage 1 + Stage 2 prefix byte-for-byte.
    """
    in_fence = False
    offset = 0
    for line in full_content.splitlines(keepends=True):
        stripped_line = line.rstrip("\r\n")
        if _FENCE_RE.match(stripped_line.strip()):
            in_fence = not in_fence
        elif not in_fence:
            match = _H2_LINE_RE.match(stripped_line)
            if match is not None and match.group(1).strip() == STAGE3_HEADING:
                raw_prefix = full_content[:offset]
                stage3_part = full_content[offset:]
                if raw_prefix.endswith("\n\n"):
                    prefix = raw_prefix[:-1]
                else:
                    prefix = raw_prefix
                return prefix, stage3_part
        offset += len(line)
    return full_content, None


def split_stage1_stage2_stage3(
    full_content: str,
) -> tuple[str, str | None, str | None]:
    """Fence-safe split of a case context file into (stage1, stage2_or_none, stage3_or_none)."""
    prefix, stage3_block = split_stage3(full_content)
    stage1_prefix, stage2_block = split_stage1_and_stage2(prefix)
    return stage1_prefix, stage2_block, stage3_block


def validate_stage2_context_block(
    stage2_block: str | None,
    *,
    expected_case_id: str,
    expected_as_of: str,
) -> None:
    """Validate that a required Stage 2 block exists and contains all 9 subsections + metadata."""
    if stage2_block is None or not stage2_block.strip():
        raise Stage2ContextMissingError(
            f"Required Stage 2 section ('## {STAGE2_HEADING}') is missing for case "
            f"'{expected_case_id}'. Run Stage 2 before Stage 3."
        )

    lines = stage2_block.splitlines()
    first_non_empty = next((ln for ln in lines if ln.strip()), "")
    h2_match = _H2_LINE_RE.match(first_non_empty)
    if h2_match is None or h2_match.group(1).strip() != STAGE2_HEADING:
        raise Stage2ContextInvalidError(
            f"Stage 2 block for case '{expected_case_id}' does not start with "
            f"'## {STAGE2_HEADING}'."
        )

    body_after_h2 = "\n".join(lines[1:])
    preamble, h3_sections = _extract_h3_subsections(body_after_h2)
    found_h3 = [h for h, _ in h3_sections]

    counts: dict[str, int] = {}
    for h in found_h3:
        counts[h] = counts.get(h, 0) + 1

    missing = [req for req in REQUIRED_STAGE2_SUBSECTIONS if counts.get(req, 0) == 0]
    if missing:
        raise Stage2ContextInvalidError(
            f"Stage 2 block for case '{expected_case_id}' is missing required H3 "
            f"subsection(s): {missing}."
        )
    duplicates = [req for req in REQUIRED_STAGE2_SUBSECTIONS if counts.get(req, 0) > 1]
    if duplicates:
        raise Stage2ContextInvalidError(
            f"Stage 2 block for case '{expected_case_id}' has duplicate H3 "
            f"subsection(s): {duplicates}."
        )
    present_order = [h for h in found_h3 if h in REQUIRED_STAGE2_SUBSECTIONS]
    if present_order != list(REQUIRED_STAGE2_SUBSECTIONS):
        raise Stage2ContextInvalidError(
            f"Stage 2 block for case '{expected_case_id}' has out-of-order H3 subsections. "
            f"Expected {list(REQUIRED_STAGE2_SUBSECTIONS)}, found {present_order}."
        )

    case_match = _META_CASE_ID_RE.search(preamble)
    found_case_id = case_match.group(1) if case_match is not None else None
    if found_case_id != expected_case_id:
        raise Stage2ContextInvalidError(
            f"Stage 2 block Case ID mismatch: expected '{expected_case_id}', "
            f"found {found_case_id!r}."
        )

    as_of_match = _META_AS_OF_RE.search(preamble)
    found_as_of = as_of_match.group(1) if as_of_match is not None else None
    if found_as_of != expected_as_of:
        raise Stage2ContextInvalidError(
            f"Stage 2 block As-Of Cutoff mismatch: expected '{expected_as_of}', "
            f"found {found_as_of!r}."
        )


def _has_unnegated_allocation_match(
    pattern: re.Pattern[str],
    text: str,
    *,
    clause_split_re: re.Pattern[str] = _CLAUSE_SPLIT_RE,
    allow_analytical_framing: bool = True,
) -> str | None:
    """Match anti-allocation patterns against raw AND markdown-stripped lines (including fences)."""
    for raw_line in text.splitlines():
        candidates = (raw_line, _strip_markdown_formatting(raw_line))
        for line in candidates:
            for match in pattern.finditer(line):
                neg_start = max(0, match.start() - _NEGATION_LOOKBACK_CHARS)
                neg_prefix = line[neg_start : match.start()]
                neg_clause = clause_split_re.split(neg_prefix)[-1]
                if _ALLOC_NEGATION_CONTEXT_RE.search(neg_clause):
                    continue

                if allow_analytical_framing:
                    ana_start = max(0, match.start() - _ANALYTICAL_LOOKBACK_CHARS)
                    ana_prefix = line[ana_start : match.start()]
                    ana_clause = clause_split_re.split(ana_prefix)[-1]
                    if _ANALYTICAL_FRAMING_RE.search(ana_clause):
                        continue

                return match.group(0)
    return None


def _has_unnegated_stat_significance_match(text: str) -> str | None:
    """Return first unnegated statistical significance / p-value / CI claim across all lines."""
    for raw_line in text.splitlines():
        for line in (raw_line, _strip_markdown_formatting(raw_line)):
            for clause in _STAT_CLAUSE_SPLIT_RE.split(line):
                match = _STAT_SIGNIFICANCE_RE.search(clause)
                if match is None:
                    continue
                if _STAT_NEGATION_RE.search(clause):
                    continue
                return match.group(0)
    return None


def _has_unnegated_stage3_causal_match(
    pattern: re.Pattern[str],
    text: str,
) -> str | None:
    """Stage 3 wrapper around Stage 2 causal check that exempts explicitly challenged/rejected claims."""
    for line in _iter_non_fenced_lines(text):
        for match in pattern.finditer(line):
            prefix = line[: match.start()]
            suffix = line[match.end() :]
            # Preserve Stage 2 clause-level negation/hedge check first
            enclosing_clause = (
                _CAUSAL_CLAUSE_SPLIT_RE.split(prefix)[-1]
                + match.group(0)
                + _CAUSAL_CLAUSE_SPLIT_RE.split(suffix)[0]
            )
            if _has_unnegated_causal_match(pattern, enclosing_clause) is None:
                continue
            sentence_before = _STAGE3_CAUSAL_PREFIX_SPLIT_RE.split(prefix)[-1]
            sentence_after = _STAGE3_CAUSAL_SUFFIX_SPLIT_RE.split(suffix)[0]
            if _STAGE3_CAUSAL_CHALLENGE_PREFIX_RE.search(sentence_before):
                continue
            if _STAGE3_CAUSAL_CHALLENGE_SUFFIX_RE.search(sentence_after):
                continue
            return match.group(0)
    return None


def _parse_numeric_cell(cell: str) -> float | None:
    if _NON_NUMERIC_CELL_RE.match(cell):
        return None
    cleaned = _strip_markdown_formatting(cell).strip()
    match = _NUMBER_RE.search(cleaned)
    if match is None:
        return None
    raw_num = match.group(1).replace(",", "")
    try:
        val = float(raw_num)
    except ValueError:
        return None
    if cleaned.startswith("-") or cleaned.startswith("-$"):
        val = -val
    return val


def _classify_numeric_column(header: str) -> str | None:
    h = _strip_markdown_formatting(header).strip().lower()
    if any(k in h for k in ("diff", "delta", "change", "rel", "limit", "target", "cap")):
        return None
    if "cpo" in h or "cpa" in h or "cost per outcome" in h:
        return "cpo"
    if "ctr" in h or "click-through" in h or "click through" in h:
        return "ctr"
    if (
        "secondary_rate" in h
        or "secondary rate" in h
        or "rejection" in h
        or "uninstall" in h
        or "guardrail rate" in h
    ):
        return "secondary_rate"
    if "spend" in h:
        return "spend"
    if any(k in h for k in ("primary_count", "outcome_count", "outcomes", "confirmed", "conversions")):
        if "rate" not in h and "cpo" not in h and "cpa" not in h and "cost" not in h:
            return "outcomes"
    return None


def _validate_experiment_table_rows(
    body_markdown: str,
    stage3_evidence: Stage3EvidenceBundle,
) -> list[str]:
    """Verify experiment arm table rows for ID bindings and numerical accuracy."""
    all_groups = (*stage3_evidence.direct_experiments, *stage3_evidence.peer_experiments)
    if not all_groups:
        return []

    arm_by_delivery: dict[str, ExperimentArmView] = {}
    arm_by_comp_arm: dict[tuple[str, str], ExperimentArmView] = {}
    comp_ids: set[str] = set()
    arm_ids: set[str] = set()
    ad_ids: set[str] = set()

    for grp in all_groups:
        comp_ids.add(grp.comparison_id)
        for arm in grp.arms:
            arm_by_delivery[arm.delivery_id] = arm
            arm_by_comp_arm[(arm.comparison_id, arm.arm_id)] = arm
            arm_ids.add(arm.arm_id)
            if arm.ad_id:
                ad_ids.add(arm.ad_id)

    delivery_pats = {
        did: _token_pattern(did) for did in sorted(arm_by_delivery, key=natural_sort_key)
    }
    comp_pats = {cid: _token_pattern(cid) for cid in sorted(comp_ids, key=natural_sort_key)}
    arm_pats = {aid: _token_pattern(aid) for aid in sorted(arm_ids, key=natural_sort_key)}
    ad_pats = {aid: _token_pattern(aid) for aid in sorted(ad_ids, key=natural_sort_key)}

    reasons: list[str] = []
    seen: set[str] = set()

    def _add(msg: str) -> None:
        if msg not in seen:
            seen.add(msg)
            reasons.append(msg)

    lines = _iter_non_fenced_lines(body_markdown)
    current_col_types: list[str | None] | None = None

    for idx, raw_line in enumerate(lines):
        stripped = raw_line.strip()
        if stripped.count("|") < 2:
            current_col_types = None
            continue

        if _TABLE_SEPARATOR_RE.match(stripped):
            if idx > 0 and lines[idx - 1].strip().count("|") >= 2:
                header_cells = [
                    c.strip() for c in lines[idx - 1].strip().strip("|").split("|")
                ]
                current_col_types = [_classify_numeric_column(h) for h in header_cells]
            continue

        # Skip header row (immediately followed by separator)
        if idx + 1 < len(lines) and _TABLE_SEPARATOR_RE.match(lines[idx + 1].strip()):
            continue

        matched_deliveries = [
            did for did, pat in delivery_pats.items() if pat.search(stripped)
        ]
        matched_comps = [cid for cid, pat in comp_pats.items() if pat.search(stripped)]
        matched_arms = [aid for aid, pat in arm_pats.items() if pat.search(stripped)]
        matched_ads = [aid for aid, pat in ad_pats.items() if pat.search(stripped)]

        target_arm: ExperimentArmView | None = None
        if len(matched_deliveries) == 1:
            target_arm = arm_by_delivery[matched_deliveries[0]]
        elif len(matched_comps) == 1 and len(matched_arms) == 1:
            target_arm = arm_by_comp_arm.get((matched_comps[0], matched_arms[0]))

        if target_arm is None:
            continue

        # Verify ID bindings
        if len(matched_comps) == 1 and matched_comps[0] != target_arm.comparison_id:
            _add(
                f"Experiment table mismatch for '{target_arm.delivery_id}': row associates "
                f"comparison '{matched_comps[0]}', but ground truth is '{target_arm.comparison_id}'."
            )
        if len(matched_arms) == 1 and matched_arms[0] != target_arm.arm_id:
            _add(
                f"Experiment table mismatch for '{target_arm.delivery_id}': row associates "
                f"arm '{matched_arms[0]}', but ground truth is '{target_arm.arm_id}'."
            )
        if (
            len(matched_ads) == 1
            and target_arm.ad_id is not None
            and matched_ads[0] != target_arm.ad_id
        ):
            _add(
                f"Experiment table mismatch for '{target_arm.delivery_id}': row associates "
                f"ad '{matched_ads[0]}', but ground truth is '{target_arm.ad_id}'."
            )

        # Verify numeric columns when header mapping is available
        if current_col_types is None:
            continue
        cells = [c.strip() for c in stripped.strip("|").split("|")]
        for col_idx, col_type in enumerate(current_col_types):
            if col_type is None or col_idx >= len(cells):
                continue
            parsed = _parse_numeric_cell(cells[col_idx])
            if parsed is None:
                continue

            if col_type == "spend" and target_arm.spend_usd is not None:
                if abs(parsed - target_arm.spend_usd) > 0.02:
                    _add(
                        f"Numeric table mismatch for '{target_arm.delivery_id}' spend: "
                        f"reported {parsed:.2f}, ground truth is {target_arm.spend_usd:.2f}."
                    )
            elif (
                col_type == "outcomes"
                and target_arm.primary_outcome_status == "available"
                and target_arm.primary_outcome_count is not None
            ):
                if abs(parsed - target_arm.primary_outcome_count) > 1e-6:
                    _add(
                        f"Numeric table mismatch for '{target_arm.delivery_id}' outcome count: "
                        f"reported {parsed:g}, ground truth is {target_arm.primary_outcome_count}."
                    )
            elif col_type == "cpo" and target_arm.cpo_usd is not None:
                if abs(parsed - target_arm.cpo_usd) > 0.02:
                    _add(
                        f"Numeric table mismatch for '{target_arm.delivery_id}' CPO: "
                        f"reported {parsed:.2f}, ground truth is {target_arm.cpo_usd:.2f}."
                    )
            elif (
                col_type == "secondary_rate"
                and target_arm.secondary_status == "available"
                and target_arm.secondary_rate_pct is not None
            ):
                if abs(parsed - target_arm.secondary_rate_pct) > 0.10:
                    _add(
                        f"Numeric table mismatch for '{target_arm.delivery_id}' secondary rate: "
                        f"reported {parsed:.2f}%, ground truth is {target_arm.secondary_rate_pct:.2f}%."
                    )
            elif col_type == "ctr" and target_arm.ctr_pct is not None:
                if abs(parsed - target_arm.ctr_pct) > 0.10:
                    _add(
                        f"Numeric table mismatch for '{target_arm.delivery_id}' CTR: "
                        f"reported {parsed:.2f}%, ground truth is {target_arm.ctr_pct:.2f}%."
                    )

    return reasons


class Stage3ContextValidator:
    """Validates generated Stage 3 Markdown against structure, grounding, causal, and policy rules."""

    def validate(
        self,
        markdown: str,
        stage3_evidence: Stage3EvidenceBundle,
    ) -> Stage3ValidationResult:
        """Validate generated Stage 3 Markdown; raises Stage3ValidationError on any failure."""
        case_evidence = stage3_evidence.case_evidence
        case_id = stage3_evidence.case_id
        reasons: list[str] = []

        if not isinstance(markdown, str) or not markdown.strip():
            raise Stage3ValidationError(
                f"Generated Stage 3 analysis for case '{case_id}' is empty.",
                reasons=("Generated Stage 3 Markdown content is empty.",),
            )

        body_markdown = _strip_optional_leading_stage3_heading(markdown)
        if not body_markdown:
            raise Stage3ValidationError(
                f"Generated Stage 3 analysis for case '{case_id}' has no body.",
                reasons=("Generated Stage 3 Markdown body is empty.",),
            )

        # 1. Structural checks: no stray H2, no preamble, exact 9 H3s in exact order, substantive bodies
        stray_h2 = _extract_h2_headings(body_markdown)
        if stray_h2:
            reasons.append(
                f"Stray H2 heading(s) are not allowed inside Stage 3 body: {stray_h2}."
            )

        preamble, h3_sections = _extract_h3_subsections(body_markdown)
        if preamble:
            reasons.append(
                "Non-empty preamble text before the first H3 subsection is not allowed in Stage 3."
            )

        found_h3 = [h for h, _ in h3_sections]
        counts: dict[str, int] = {}
        for h in found_h3:
            counts[h] = counts.get(h, 0) + 1

        missing = [req for req in REQUIRED_STAGE3_SUBSECTIONS if counts.get(req, 0) == 0]
        if missing:
            reasons.append(f"Missing required Stage 3 H3 subsection(s): {missing}.")

        duplicates = [h for h, c in counts.items() if c > 1]
        if duplicates:
            reasons.append(f"Duplicate Stage 3 H3 subsection(s): {duplicates}.")

        extra = [h for h in found_h3 if h not in REQUIRED_STAGE3_SUBSECTIONS]
        if extra:
            reasons.append(f"Unexpected extra Stage 3 H3 subsection(s): {extra}.")

        if (
            not missing
            and not duplicates
            and not extra
            and found_h3 != list(REQUIRED_STAGE3_SUBSECTIONS)
        ):
            reasons.append(
                "Required Stage 3 H3 subsections are out of order. "
                f"Expected {list(REQUIRED_STAGE3_SUBSECTIONS)}, found {found_h3}."
            )

        body_by_h3: dict[str, str] = {}
        for heading, body in h3_sections:
            if heading in REQUIRED_STAGE3_SUBSECTIONS and heading not in body_by_h3:
                body_by_h3[heading] = body

        for req in REQUIRED_STAGE3_SUBSECTIONS:
            if req not in body_by_h3:
                continue
            body = body_by_h3[req].strip()
            alnum_len = len(_SUBSTANTIVE_CHAR_RE.findall(body))
            if (
                not body
                or alnum_len < _MIN_SUBSECTION_ALNUM_CHARS
                or _ANCHORED_PLACEHOLDER_RE.match(body)
            ):
                reasons.append(
                    f"Subsection '### {req}' has insufficient or placeholder content "
                    f"(alphanumeric length={alnum_len}, minimum={_MIN_SUBSECTION_ALNUM_CHARS})."
                )
            inline_ph = _INLINE_PLACEHOLDER_RE.search(body)
            if inline_ph is not None:
                reasons.append(
                    f"Subsection '### {req}' contains inline placeholder '{inline_ph.group(0)}'."
                )

        # 2. Supported Evidence IDs & Active-Case Isolation
        allowed_ids = stage3_evidence.allowed_source_ids
        extracted_tokens = sorted(
            {m.group(1) for m in _ID_SHAPED_TOKEN_RE.finditer(body_markdown)},
            key=natural_sort_key,
        )
        unsupported_tokens = [tok for tok in extracted_tokens if tok not in allowed_ids]
        if unsupported_tokens:
            reasons.append(
                "Unsupported, fabricated, or cross-case ID token(s) cited in Stage 3: "
                f"{unsupported_tokens}."
            )

        cited_ids = [
            sid
            for sid in sorted(allowed_ids, key=natural_sort_key)
            if _token_pattern(sid).search(body_markdown)
        ]
        if not cited_ids:
            reasons.append(
                "Generated Stage 3 analysis does not cite any valid visible source ID."
            )
        elif set(cited_ids).issubset({case_id, stage3_evidence.campaign_id}):
            reasons.append(
                "Generated Stage 3 analysis cites only case/campaign IDs; record-level "
                "source ID citations are required."
            )

        for required_cited_section in (
            "Experiment Evidence Inventory",
            "Stage 3 Conclusion",
        ):
            sec_body = body_by_h3.get(required_cited_section)
            if sec_body is not None and allowed_ids:
                if not any(
                    _token_pattern(sid).search(sec_body) for sid in allowed_ids
                ):
                    reasons.append(
                        f"Subsection '### {required_cited_section}' must cite at least one "
                        "valid visible source ID."
                    )

        # 3. Post-as_of Exclusion (including '-' / '_' normalized variants across entire text)
        leaked_ids: list[str] = []
        for excluded_id in sorted(
            case_evidence.excluded_post_as_of_source_ids, key=natural_sort_key
        ):
            variants = {
                excluded_id,
                excluded_id.replace("-", "_"),
                excluded_id.replace("_", "-"),
            }
            if any(
                _token_pattern(v, case_insensitive=True).search(body_markdown)
                for v in variants
            ):
                leaked_ids.append(excluded_id)
        if leaked_ids:
            reasons.append(
                "Generated Stage 3 analysis references post-as_of excluded source ID(s): "
                f"{leaked_ids}."
            )

        # 4. Numerical & Factual Table Verification
        reasons.extend(_validate_single_delivery_table_rows(body_markdown, case_evidence))
        reasons.extend(_validate_report_dates(body_markdown, case_evidence))
        reasons.extend(_validate_experiment_table_rows(body_markdown, stage3_evidence))

        # 5. Statistical Significance & Confidence Guardrails
        stat_match = _has_unnegated_stat_significance_match(body_markdown)
        if stat_match is not None:
            reasons.append(
                "Unsupported inferential statistics claim: dataset lacks per-user variance "
                f"and assignment counts, but unnegated claim '{stat_match}' was found."
            )

        # 6. Causal Claim Guardrails
        if not stage3_evidence.has_valid_complete_controlled_experiment:
            causal_match = _has_unnegated_stage3_causal_match(
                _CAUSAL_ISOLATION_RE, body_markdown
            ) or _has_unnegated_stage3_causal_match(_CREATIVE_CAUSAL_VERB_RE, body_markdown)
            if causal_match is not None:
                reasons.append(
                    "Unsupported causal claim: no valid, complete, settled controlled direct "
                    f"experiment exists on or before as_of, but unhedged causal phrasing "
                    f"'{causal_match}' was found."
                )
        else:
            # Even when a valid experiment exists, enforce causal guardrail on lines referencing
            # any confounded, incomplete, unsettled, or peer comparison_id.
            invalid_comp_ids = [
                g.comparison_id
                for g in (
                    *stage3_evidence.direct_experiments,
                    *stage3_evidence.peer_experiments,
                )
                if g.experiment_status != "completed_confirmed"
                or not g.is_valid_controlled
                or g.is_peer
            ]
            invalid_comp_pats = {
                cid: _token_pattern(cid) for cid in invalid_comp_ids
            }
            for line in _iter_non_fenced_lines(body_markdown):
                referenced_invalid = [
                    cid for cid, pat in invalid_comp_pats.items() if pat.search(line)
                ]
                if not referenced_invalid:
                    continue
                causal_match = _has_unnegated_stage3_causal_match(
                    _CAUSAL_ISOLATION_RE, line
                ) or _has_unnegated_stage3_causal_match(_CREATIVE_CAUSAL_VERB_RE, line)
                if causal_match is not None:
                    reasons.append(
                        f"Unsupported causal claim on non-confirmed/invalid experiment "
                        f"{referenced_invalid}: unhedged causal phrasing '{causal_match}' found."
                    )
                    break

        # 7. Decision Boundary / Anti-Allocation Guardrails (raw + markdown-stripped, incl. fences & tables)
        for raw_line in body_markdown.splitlines():
            for line in (raw_line, _strip_markdown_formatting(raw_line)):
                schema_match = _EXPLICIT_ALLOCATION_SCHEMA_RE.search(line)
                if schema_match is not None:
                    reasons.append(
                        "Anti-allocation violation: prohibited allocation field "
                        f"'{schema_match.group(0)}' found."
                    )
                    break
            else:
                continue
            break

        for raw_line in body_markdown.splitlines():
            for line in (raw_line, _strip_markdown_formatting(raw_line)):
                heading_match = _EXPLICIT_ALLOCATION_HEADING_RE.search(line)
                if heading_match is not None:
                    reasons.append(
                        "Anti-allocation violation: prohibited allocation header/label "
                        f"'{heading_match.group(0).strip()}' found."
                    )
                    break
            else:
                continue
            break

        directive_match = _has_unnegated_allocation_match(
            _DIRECTIVE_ALLOCATION_RE, body_markdown
        ) or _has_unnegated_allocation_match(
            _TARGET_FIRST_ALLOCATION_RE, body_markdown
        )
        if directive_match is not None:
            reasons.append(
                "Anti-allocation violation: prohibited budget-to-target allocation directive "
                f"'{directive_match}' found."
            )

        unallocated_match = _has_unnegated_allocation_match(
            _LEAVE_UNALLOCATED_RE, body_markdown
        )
        if unallocated_match is not None:
            reasons.append(
                "Anti-allocation violation: prohibited unallocated-budget directive "
                f"'{unallocated_match}' found."
            )

        decision_label_match = _has_unnegated_allocation_match(
            _DECISION_LABEL_RE,
            body_markdown,
            allow_analytical_framing=False,
        )
        if decision_label_match is not None:
            reasons.append(
                "Anti-allocation violation: prohibited decision-oriented label "
                f"'{decision_label_match.strip()}' found."
            )

        prescriptive_unallocated_match = _has_unnegated_allocation_match(
            _PRESCRIPTIVE_UNALLOCATED_RE,
            body_markdown,
            clause_split_re=_MODAL_CLAUSE_SPLIT_RE,
            allow_analytical_framing=False,
        )
        if prescriptive_unallocated_match is not None:
            reasons.append(
                "Anti-allocation violation: prohibited prescriptive unallocated-budget "
                f"directive '{prescriptive_unallocated_match}' found."
            )

        amountless_funding_match = _has_unnegated_allocation_match(
            _AMOUNTLESS_FUNDING_DIRECTIVE_RE,
            body_markdown,
            allow_analytical_framing=False,
        )
        if amountless_funding_match is not None:
            reasons.append(
                "Anti-allocation violation: prohibited funding/booking/selection directive "
                f"'{amountless_funding_match}' found."
            )

        if reasons:
            raise Stage3ValidationError(
                f"Generated Stage 3 analysis for case '{case_id}' failed validation "
                f"({len(reasons)} issue(s)): " + " ".join(reasons),
                reasons=reasons,
            )

        return Stage3ValidationResult(
            is_valid=True,
            cited_source_ids=tuple(cited_ids),
            subsections_found=tuple(found_h3),
            reasons=(),
        )


class Stage3ContextAppender:
    """Validates Stage 1, Stage 2, and Stage 3 and atomically appends Stage 3 preserving Stage 1+2."""

    def __init__(
        self,
        contexts_dir: Path | str = DEFAULT_CONTEXTS_DIR,
        *,
        validator: Stage3ContextValidator | None = None,
    ) -> None:
        self.contexts_dir: Path = Path(contexts_dir)
        self.validator: Stage3ContextValidator = validator or Stage3ContextValidator()

    def target_path(self, case_id: str) -> Path:
        """Return validated target Markdown path for case_id (blocking traversal & reserved stems)."""
        if not isinstance(case_id, str) or not _SAFE_CASE_ID_RE.match(case_id):
            raise Stage3ContextWriteError(
                f"Invalid or unsafe case_id for context filename: {case_id!r}."
            )
        if case_id.strip().lower() in RESERVED_CONTEXT_STEMS:
            raise Stage3ContextWriteError(
                f"Reserved foundation document stem cannot be used as a case_id: {case_id!r}."
            )
        return self.contexts_dir / f"{case_id}.md"

    def has_stage3(self, case_id: str) -> bool:
        """Return True iff the case context file exists and contains a non-fenced Stage 3 heading."""
        path = self.target_path(case_id)
        if not path.is_file():
            return False
        content = path.read_text(encoding="utf-8")
        _, stage3_block = split_stage3(content)
        return stage3_block is not None

    def inspect_existing_stage3(
        self,
        stage3_evidence: Stage3EvidenceBundle,
    ) -> Stage3AppendResult | None:
        """Return a populated Stage3AppendResult if valid Stage 1+2+3 exist on disk, else None."""
        case_evidence = stage3_evidence.case_evidence
        path = self.target_path(stage3_evidence.case_id)
        validate_stage1_context_file(
            path,
            expected_case_id=stage3_evidence.case_id,
            expected_as_of=stage3_evidence.as_of,
            valid_source_ids=case_evidence.valid_source_ids,
        )
        full_content = path.read_text(encoding="utf-8")
        stage1_prefix, stage2_block, existing_stage3 = split_stage1_stage2_stage3(
            full_content
        )
        validate_stage2_context_block(
            stage2_block,
            expected_case_id=stage3_evidence.case_id,
            expected_as_of=stage3_evidence.as_of,
        )
        if existing_stage3 is None:
            return None

        assert stage2_block is not None
        prefix_only, _ = split_stage3(full_content)
        stage1_sha = _sha256_text(stage1_prefix)
        stage2_sha = _sha256_text(stage2_block)
        prefix_sha = _sha256_text(prefix_only)

        ts_match = _TIMESTAMP_META_RE.search(existing_stage3)
        existing_ts = ts_match.group(1) if ts_match is not None else ""

        cited = tuple(
            sid
            for sid in sorted(stage3_evidence.allowed_source_ids, key=natural_sort_key)
            if _token_pattern(sid).search(existing_stage3)
        )
        return Stage3AppendResult(
            case_id=stage3_evidence.case_id,
            campaign_id=stage3_evidence.campaign_id,
            output_path=path,
            already_present=True,
            replaced_existing_stage3=False,
            cited_source_ids=cited,
            generated_at=existing_ts,
            stage1_sha256_before=stage1_sha,
            stage1_sha256_after=stage1_sha,
            stage2_sha256_before=stage2_sha,
            stage2_sha256_after=stage2_sha,
            prefix_sha256_before=prefix_sha,
            prefix_sha256_after=prefix_sha,
        )

    def render_stage3_block(
        self,
        stage3_evidence: Stage3EvidenceBundle,
        llm_response: Stage3LLMResponse,
        *,
        generated_at: str,
    ) -> str:
        """Render the canonical Stage 3 H2 block with audit metadata bullets inside the section."""
        header_lines: list[str] = [
            f"## {STAGE3_HEADING}",
            "",
            "- **Stage:** Stage 3 — Experiment Analysis (Non-Decision Analytical Context)",
            f"- **Analysis Timestamp (UTC):** `{generated_at}`",
            f"- **Case ID:** `{stage3_evidence.case_id}`",
            f"- **Campaign ID:** `{stage3_evidence.campaign_id}`",
            f"- **As-Of Cutoff:** `{stage3_evidence.as_of}`",
            f"- **LLM Provider:** `{llm_response.provider_name}`",
            f"- **LLM Model:** `{llm_response.model_name}`",
            f"- **Direct Experiments Analyzed:** `{len(stage3_evidence.direct_experiments)}`",
            f"- **Peer Experiments Quarantined:** `{len(stage3_evidence.peer_experiments)}`",
            (
                "- **Valid Complete Controlled Experiment Available:** "
                f"`{stage3_evidence.has_valid_complete_controlled_experiment}`"
            ),
        ]
        if llm_response.total_tokens is not None:
            header_lines.append(
                f"- **Token Usage:** input=`{llm_response.input_tokens}`, "
                f"output=`{llm_response.output_tokens}`, "
                f"thoughts=`{llm_response.thoughts_tokens}`, "
                f"total=`{llm_response.total_tokens}`"
            )

        body = _strip_optional_leading_stage3_heading(llm_response.text)
        return "\n".join(header_lines) + "\n\n" + body + "\n"

    def append_stage3(
        self,
        stage3_evidence: Stage3EvidenceBundle,
        llm_response: Stage3LLMResponse,
        *,
        regenerate_stage3: bool = False,
        generated_at: str | None = None,
    ) -> Stage3AppendResult:
        """Validate Stage 1, Stage 2, and Stage 3 and atomically append preserving Stage 1+2."""
        case_evidence = stage3_evidence.case_evidence
        path = self.target_path(stage3_evidence.case_id)

        # 1. Validate Stage 1 prerequisite on disk
        validate_stage1_context_file(
            path,
            expected_case_id=stage3_evidence.case_id,
            expected_as_of=stage3_evidence.as_of,
            valid_source_ids=case_evidence.valid_source_ids,
        )

        full_content = path.read_text(encoding="utf-8")
        prefix_before_raw, existing_stage3 = split_stage3(full_content)
        stage1_before, stage2_before = split_stage1_and_stage2(prefix_before_raw)

        # 2. Validate Stage 2 prerequisite on disk
        validate_stage2_context_block(
            stage2_before,
            expected_case_id=stage3_evidence.case_id,
            expected_as_of=stage3_evidence.as_of,
        )
        assert stage2_before is not None

        if existing_stage3 is not None and not regenerate_stage3:
            existing_result = self.inspect_existing_stage3(stage3_evidence)
            assert existing_result is not None
            return existing_result

        # 3. Validate new Stage 3 Markdown BEFORE touching disk
        validation = self.validator.validate(llm_response.text, stage3_evidence)

        # Normalize trailing newline on prefix so split_stage3 round-trips byte-for-byte
        effective_prefix = (
            prefix_before_raw
            if prefix_before_raw.endswith("\n")
            else prefix_before_raw + "\n"
        )
        eff_stage1_before, eff_stage2_before = split_stage1_and_stage2(effective_prefix)
        assert eff_stage2_before is not None

        stage1_sha_before = _sha256_text(eff_stage1_before)
        stage2_sha_before = _sha256_text(eff_stage2_before)
        prefix_sha_before = _sha256_text(effective_prefix)

        timestamp = generated_at if generated_at is not None else _utc_now_iso()
        stage3_block = self.render_stage3_block(
            stage3_evidence,
            llm_response,
            generated_at=timestamp,
        )
        combined = effective_prefix + "\n" + stage3_block

        # 4. Pre-write in-memory SHA-256 verification
        preview_prefix, preview_stage3 = split_stage3(combined)
        preview_stage1, preview_stage2 = split_stage1_and_stage2(preview_prefix)
        if (
            preview_stage3 is None
            or preview_stage2 is None
            or _sha256_text(preview_stage1) != stage1_sha_before
            or _sha256_text(preview_stage2) != stage2_sha_before
            or _sha256_text(preview_prefix) != prefix_sha_before
        ):
            raise Stage3ContextWriteError(
                f"Pre-write Stage 1+2 preservation check failed for '{path}'."
            )

        # 5. Atomic write with fsync + os.replace + guaranteed temp cleanup
        tmp_path: Path | None = None
        try:
            with tempfile.NamedTemporaryFile(
                mode="w",
                encoding="utf-8",
                newline="\n",
                dir=path.parent,
                prefix=f".{stage3_evidence.case_id}.",
                suffix=".stage3.tmp",
                delete=False,
            ) as tmp_file:
                tmp_path = Path(tmp_file.name)
                tmp_file.write(combined)
                tmp_file.flush()
                os.fsync(tmp_file.fileno())
            os.replace(tmp_path, path)
            tmp_path = None
        except OSError as exc:
            raise Stage3ContextWriteError(
                f"Failed to atomically append Stage 3 to '{path}': {exc}"
            ) from exc
        finally:
            if tmp_path is not None and tmp_path.exists():
                tmp_path.unlink(missing_ok=True)

        # 6. Post-write read-back SHA-256 verification
        persisted_full = path.read_text(encoding="utf-8")
        persisted_prefix, persisted_stage3 = split_stage3(persisted_full)
        persisted_stage1, persisted_stage2 = split_stage1_and_stage2(persisted_prefix)

        stage1_sha_after = _sha256_text(persisted_stage1)
        stage2_sha_after = (
            _sha256_text(persisted_stage2) if persisted_stage2 is not None else ""
        )
        prefix_sha_after = _sha256_text(persisted_prefix)

        if (
            persisted_stage3 is None
            or persisted_stage2 is None
            or stage1_sha_after != stage1_sha_before
            or stage2_sha_after != stage2_sha_before
            or prefix_sha_after != prefix_sha_before
        ):
            raise Stage3ContextWriteError(
                f"Post-write Stage 1+2 preservation check failed for '{path}': "
                f"prefix_before={prefix_sha_before}, prefix_after={prefix_sha_after}."
            )

        return Stage3AppendResult(
            case_id=stage3_evidence.case_id,
            campaign_id=stage3_evidence.campaign_id,
            output_path=path,
            already_present=False,
            replaced_existing_stage3=existing_stage3 is not None,
            cited_source_ids=validation.cited_source_ids,
            generated_at=timestamp,
            stage1_sha256_before=stage1_sha_before,
            stage1_sha256_after=stage1_sha_after,
            stage2_sha256_before=stage2_sha_before,
            stage2_sha256_after=stage2_sha_after,
            prefix_sha256_before=prefix_sha_before,
            prefix_sha256_after=prefix_sha_after,
        )


__all__ = [
    "split_stage3",
    "split_stage1_stage2_stage3",
    "validate_stage2_context_block",
    "Stage3ContextValidator",
    "Stage3ContextAppender",
]
