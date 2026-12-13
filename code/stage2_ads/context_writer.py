"""Stage 1 integrity checks, Stage 2 Markdown validation, and atomic append-only persistence."""

from __future__ import annotations

from collections.abc import Collection, Sequence
from datetime import datetime, timezone
import hashlib
import os
from pathlib import Path
import re
import tempfile

from stage1_context.models import (
    DEFAULT_CONTEXTS_DIR,
    REQUIRED_CONTEXT_SECTIONS,
    RESERVED_CONTEXT_STEMS,
    AbTestGroup,
    CaseEvidenceBundle,
    natural_sort_key,
)

from .media_utils import build_active_asset_fingerprints
from .models import (
    REQUIRED_STAGE2_SUBSECTIONS,
    STAGE2_HEADING,
    Stage1ContextInvalidError,
    Stage1ContextMissingError,
    Stage2AppendResult,
    Stage2ContextWriteError,
    Stage2LLMResponse,
    Stage2ValidationError,
    Stage2ValidationResult,
    ToolCallTraceEntry,
)

_SAFE_CASE_ID_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_-]*$")
_FENCE_RE = re.compile(r"^```")
_H2_LINE_RE = re.compile(r"^##\s+(.+?)\s*$")
_H3_LINE_RE = re.compile(r"^###\s+(.+?)\s*$")
_PLACEHOLDER_RE = re.compile(
    r"(?i)^\s*(?:todo|tbd|n/a|none|placeholder|lorem ipsum|\[insert[^\]]*\]|\.\.\.)\s*\.?\s*$"
)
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
_CLAUSE_SPLIT_RE = re.compile(
    r"(?i),|\.(?!\d)|[;:!?]|\b(?:so|therefore|thus|hence|consequently|but|yet|however)\b"
)
_MODAL_CLAUSE_SPLIT_RE = re.compile(
    r"(?i),|\.(?!\d)|[;:!?]|\b(?:and|or|so|therefore|thus|hence|consequently|but|yet|however)\b"
)
_NEGATION_LOOKBACK_CHARS: int = 45
_ANALYTICAL_LOOKBACK_CHARS: int = 90
_NEGATION_CONTEXT_RE = re.compile(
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

# Area 1: Visual pixel-grounding and precomputed-summary limitation checks
_VISUAL_SECTIONS: tuple[str, ...] = (
    "Creative Analysis",
    "Creative Strengths and Weaknesses",
    "Relationship Between Creative and Performance",
)
_VISUAL_DEPICTION_CLAIM_RE = re.compile(
    r"(?i)(?:"
    r"\b(?:image|photo(?:graph)?|picture|graphic|artwork|thumbnail|shot|visuals?)\s+"
    r"(?:depicts?|shows?|features?|displays?|portrays?|presents?|illustrates?|captures?|contains?)\b"
    r"|\b(?:depicts?|portrays?|visually\s+(?:shows?|depicts?|features?|presents?|highlights?))\s+"
    r"(?:(?:a|an|the|two|three|multiple|several)\s+)?[A-Za-z]"
    r"|\b(?:foreground|background|lighting|colou?r\s+palette|warm\s+tones?|cool\s+tones?|"
    r"bright\s+lighting|natural\s+lighting|studio\s+lighting|close[- ]up|wide\s+shot|"
    r"flat[- ]lay|lifestyle\s+(?:shot|photo(?:graph)?|imagery|scene)|"
    r"product\s+(?:shot|photo(?:graph)?|imagery)|hero\s+(?:image|shot)|overhead\s+shot|"
    r"composition\s+(?:shows?|features?|centers?|places?|highlights?)|"
    r"visual\s+(?:style|aesthetic|framing|composition|hierarchy|contrast|clutter|appeal|"
    r"storytelling|scene|imagery)|text\s+overlay|on[- ]image\s+text|logo\s+placement|"
    r"facial\s+expression|smiling|wearing|holding|standing|sitting|outdoors?|indoors?|"
    r"kitchen|tabletop|backdrop|palette|typography|font\s+style|vibrant\s+colou?rs?|"
    r"muted\s+colou?rs?|high[- ]contrast\s+visuals?|soft\s+focus|bokeh|depth\s+of\s+field)\b"
    r"|\b(?:visual(?:ly)?\s+(?:distinct|different|identical|similar|clean|minimalist|"
    r"cluttered|polished|appealing|engaging|compelling|striking|bold|subtle|warm|"
    r"bright|dark|vibrant|busy)|distinct\s+visual(?:s|\s+style|\s+imagery)?|"
    r"different\s+visual(?:s|\s+style|\s+imagery)?)\b"
    r")"
)
_VISUAL_CLAUSE_SPLIT_RE = re.compile(
    r"(?i),|\.(?!\d)|[;:!?]|\b(?:but|yet|however|whereas|although|though)\b"
)
_VISUAL_NEGATION_RE = re.compile(
    r"(?i)\b(?:not|never|no|none|neither|nor|cannot|can't|could\s+not|couldn't|"
    r"unable|unverified|uninspected|unavailable|unknown|omitted|skipped|lacks?|"
    r"missing|without|metadata[- ]only|zero\s+pixels|do\s+not\s+infer|"
    r"must\s+not\s+infer|prohibit(?:ed|s|ing)?|avoid(?:s|ing)?)\b"
)
_PRECOMPUTED_SUMMARY_DISCLOSURE_RE = re.compile(
    r"(?i)(?:"
    r"precomputed_creative_summary_available\s*=\s*false"
    r"|\bno\s+precomputed\s+creative\s+summar(?:y|ies)\b"
    r"|\bwithout\s+(?:a\s+)?precomputed\s+creative\s+summar(?:y|ies)\b"
    r"|\bprecomputed\s+creative\s+summar(?:y|ies)\s+(?:is|are|was|were)\s+"
    r"(?:not\s+available|unavailable|absent)\b"
    r"|\black(?:s|ing)?\s+(?:a\s+)?precomputed\s+creative\s+summar(?:y|ies)\b"
    r"|\bunavailability\s+of\s+precomputed\s+creative\s+summar(?:y|ies)\b"
    r")"
)

# Area 2: Deterministic A/B test validity classification & observational causal guardrails
_NON_RANDOMIZED_ASSIGNMENT_RE = re.compile(
    r"(?i)\b(?:non[- ]?random(?:ized|ised)?|unrandom(?:ized|ised)?|"
    r"not\s+random(?:ized|ised)?|observational|convenience|"
    r"manual(?:ly)?\s+assign(?:ed|ment)?|self[- ]?select(?:ed|ion)?|"
    r"sequential(?:ly)?|before[- ]?and[- ]?after|historical\s+comparison|"
    r"quasi[- ]?experiment|ad[- ]?hoc)\b"
)
_CONFOUNDED_CHANGED_ELEMENT_RE = re.compile(
    r"(?i)\b(?:multi[- ]?variable|multiple\s+(?:elements?|variables?|factors?|changes?|dimensions?)|"
    r"confound(?:ed|ing)|bundled\s+(?:changes?|variables?)|"
    r"simultaneous(?:ly)?\s+chang(?:ed|ing)|various\s+(?:elements?|changes?))\b"
)
_EMPTY_HELD_FIXED_RE = re.compile(
    r"(?i)(?:^\s*(?:none|nothing|n/?a|null|unknown|not\s+applicable|uncontrolled|"
    r"not\s+held\s+fixed|no\s+controls?)\s*\.?\s*$|"
    r"\b(?:nothing\s+(?:was\s+)?held\s+fixed|not\s+held\s+fixed|no\s+variables?\s+held\s+fixed)\b)"
)
_CAUSAL_ISOLATION_RE = re.compile(
    r"(?i)\b(?:"
    r"isolat(?:e|es|ed|ing)\s+(?:the\s+)?(?:causal\s+)?(?:effect|impact|lift|contribution|performance|role)\b"
    r"|causally\s+(?:proven|proved|established|confirmed|isolated|attributed|linked|"
    r"driven|drove|causes?|caused|increases?|increased|improves?|improved|"
    r"outperforms?|outperformed)\b"
    r"|causal\s+(?:proof|isolation|effect\s+(?:is|was)\s+(?:proven|confirmed|established|isolated))\b"
    r"|natural\s+(?:experiment|a/b\s+test|ab\s+test)\b"
    r"|(?:proves?|proved|confirms?|confirmed|establishes?|established|demonstrates?|demonstrated)\s+"
    r"(?:causation|causality|(?:a\s+)?causal\b)"
    r"|(?:proves?|proved|establishes?|established)\s+that\s+(?:the\s+)?"
    r"(?:creative|ad\s+copy|copy|visuals?|image|photo(?:graph)?|video|cta|messaging|framing|headline|offer|format)\b"
    r"|directly\s+(?:caused|drove|generated|produced|triggered|resulted\s+in)\b"
    r"|is\s+(?:solely|directly)\s+responsible\s+for\s+(?:the\s+)?"
    r"(?:higher|lower|stronger|weaker|superior|inferior|lift|increase|decrease|drop|"
    r"outperformance|performance|conversions?|clicks?|ctr|outcomes?|results?|"
    r"rejection(?:\s+rate)?|uninstall(?:\s+rate)?|secondary\s+metric)\b"
    r"|controlled\s+(?:a/b\s+test|experiment)\s+(?:proves?|confirms?|shows?|demonstrates?|establishes?|isolates?)\b"
    r")"
)
_CAUSAL_PERF_TARGET = (
    r"(?:higher|lower|stronger|weaker|superior|inferior|better|worse|performance|outperformance|"
    r"lift|increase|decrease|drop|decline|conversion(?:s|\s+rate)?|outcomes?|clicks?|ctr|"
    r"engagement|efficiency|cpo|cpa|cpc|cpm|cost|installs?|purchases?|signups?|registrations?|"
    r"results?|retention|drop[- ]off|rejection(?:\s+rate)?|uninstall(?:\s+rate)?|"
    r"secondary\s+metric|rate)"
)
_CREATIVE_CAUSAL_VERB_RE = re.compile(
    rf"(?i)\b(?:"
    rf"(?:creative|ad\s+copy|copy|messaging|cta|call[- ]to[- ]action|headline|framing|"
    rf"visual(?:s|\s+framing|\s+style)?|imagery|image|photo(?:graph)?|video|format|hook)\s+"
    rf"(?:[^,;:.!?]{{0,45}}\s+)?"
    rf"(?:caused|drove|drives|led\s+to|resulted\s+in|triggered|accounts?\s+for|explains?|"
    rf"lowered|reduced|improved|increased|raised|boosted|lifted|cut|depressed)\s+"
    rf"(?:the\s+|its\s+|a\s+|an\s+|higher\s+|lower\s+|stronger\s+|weaker\s+|superior\s+|inferior\s+|"
    rf"better\s+|worse\s+|improved\s+|increased\s+|reduced\s+|observed\s+)?"
    rf"{_CAUSAL_PERF_TARGET}\b"
    rf"|(?:depict(?:ing|ion)|pairing)\s+[^,;:.!?]{{1,90}}\b"
    rf"(?:lowered|reduced|improved|increased|raised|boosted|lifted|drove|drives|"
    rf"caused|led\s+to|resulted\s+in|triggered|cut|depressed)\s+"
    rf"(?:the\s+|its\s+|a\s+|an\s+)?{_CAUSAL_PERF_TARGET}\b"
    rf"|(?:ad_\d+)\s+(?:[^,;:.!?]{{0,35}}\s+)?"
    rf"(?:caused|drove|drives|led\s+to|resulted\s+in|triggered)\s+"
    rf"(?:the\s+|its\s+|a\s+|an\s+|higher\s+|lower\s+|stronger\s+|weaker\s+|superior\s+|inferior\s+|"
    rf"better\s+|worse\s+|improved\s+|increased\s+|reduced\s+)?"
    rf"{_CAUSAL_PERF_TARGET}\b"
    rf"|(?:higher|lower|stronger|weaker|superior|inferior|better|worse|improved)\s+"
    rf"(?:performance|outperformance|conversion(?:s|\s+rate)?|outcomes?|clicks?|ctr|"
    rf"engagement|efficiency|cpo|cpa|cpc|cpm|cost|installs?|purchases?|results?|"
    rf"rejection(?:\s+rate)?|uninstall(?:\s+rate)?|secondary\s+metric)\s+"
    rf"(?:was|were|is|are)\s+(?:caused|driven|produced|generated|triggered)\s+by\s+(?:the\s+)?"
    rf"(?:creative|ad\s+copy|copy|messaging|cta|visual(?:s)?|imagery|image|photo(?:graph)?|"
    rf"video|format|framing|headline|ad_\d+)\b"
    rf")"
)
_CAUSAL_CLAUSE_SPLIT_RE = re.compile(
    r"(?i),|\.(?!\d)|[;:!?]|\b(?:but|yet|however|whereas|although|though)\b"
)
_CAUSAL_HEDGE_OR_NEGATION_RE = re.compile(
    r"(?i)\b(?:"
    r"not|never|no|none|neither|nor|do\s+not|does\s+not|did\s+not|cannot|can't|"
    r"could\s+not|couldn't|unable\s+to|impossible\s+to|without|fails?\s+to|insufficient\s+to|"
    r"avoid(?:s|ing)?|prohibit(?:ed|s|ing)?|refrain(?:s|ing)?\s+from|"
    r"may(?:\s+have)?|might(?:\s+have)?|could(?:\s+have)?|possibly|potentially|plausibly|"
    r"appears?\s+to|seems?\s+to|suggests?(?:\s+that)?|hypothesi[sz](?:e|ed|es|ing)|hypothesis|"
    r"speculat(?:e|ed|ive)|conjectur(?:e|ed)|tentative(?:ly)?|directionally|correlat(?:ed|ion|es)|"
    r"associat(?:ed|ion|es)|observational(?:\s+only)?|non[- ]causal|confounded|uncontrolled|"
    r"whether|if"
    r")\b"
)

# Area 3: Deterministic factual table & report-date verification patterns
_TABLE_SEPARATOR_RE = re.compile(r"^\|?[\s:|-]+\|?$")
_ELIGIBLE_EXPLICIT_RE = re.compile(r"(?i)\beligible\s*\(\s*1\s*\)")
_INELIGIBLE_EXPLICIT_RE = re.compile(r"(?i)\bineligible\s*\(\s*0\s*\)")
_ELIGIBLE_CELL_EXACT_RE = re.compile(r"(?i)^\s*[`*_]*eligible[`*_]*\s*$")
_INELIGIBLE_CELL_EXACT_RE = re.compile(
    r"(?i)^\s*[`*_]*(?:ineligible|not\s+eligible)[`*_]*\s*$"
)
_DATE_CAPTURE = r"[`*_]*(\d{4}-\d{2}-\d{2})[`*_]*"
_IMMEDIATE_DATE_NEGATION_RE = re.compile(
    r"(?i)\b(?:not|never|does\s+not|did\s+not|was\s+not|is\s+not|will\s+not|won't)\s+$"
)
_META_CASE_ID_RE = re.compile(r"^\s*-\s+\*\*Case ID:\*\*\s+`([^`]+)`\s*$", re.MULTILINE)
_META_AS_OF_RE = re.compile(r"^\s*-\s+\*\*As-Of Cutoff:\*\*\s+`([^`]+)`\s*$", re.MULTILINE)
_SUBSTANTIVE_CHAR_RE = re.compile(r"[A-Za-z0-9]")
_MIN_SUBSECTION_BODY_CHARS: int = 20
_TIMESTAMP_META_RE = re.compile(
    r"^\s*-\s+\*\*Analysis Timestamp \(UTC\):\*\*\s+`([^`]+)`",
    re.MULTILINE,
)


def _utc_now_iso() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def _sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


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


def _is_visual_mime_type(mime_type: str) -> bool:
    normalized = (mime_type or "").strip().lower()
    return normalized.startswith("image/") or normalized.startswith("video/")


def summarize_asset_inspections(
    tool_call_trace: Sequence[ToolCallTraceEntry],
) -> tuple[tuple[str, ...], tuple[str, ...]]:
    """Aggregate (metadata_inspected, visually_inspected) asset IDs across a Stage 2 tool trace.

    Provides graceful fallback for legacy/synthetic ToolCallTraceEntry objects that only
    populate `assets_inspected` and `attachment_count`/`attachment_mime_types`.
    """
    metadata_set: set[str] = set()
    visual_set: set[str] = set()
    for entry in tool_call_trace:
        if entry.status != "ok":
            continue
        if entry.assets_metadata_inspected or entry.assets_visually_inspected:
            metadata_set.update(entry.assets_metadata_inspected)
            visual_set.update(entry.assets_visually_inspected)
            continue
        if not entry.assets_inspected:
            continue
        # Legacy / synthetic ToolCallTraceEntry fallback
        metadata_set.update(entry.assets_inspected)
        has_visual = entry.visual_inspection_mode in (
            "pixels_attached",
            "pixels_deduplicated",
        ) or (
            entry.attachment_count > 0
            and any(_is_visual_mime_type(mt) for mt in entry.attachment_mime_types)
        )
        if has_visual:
            visual_set.update(entry.assets_inspected)

    return (
        tuple(sorted(metadata_set, key=natural_sort_key)),
        tuple(sorted(visual_set, key=natural_sort_key)),
    )


def is_ab_test_group_valid_controlled(grp: AbTestGroup) -> bool:
    """Return True iff an A/B test group is a valid, non-confounded, multi-arm controlled experiment."""
    if not grp.is_multi_arm_complete or grp.distinct_arm_count < 2:
        return False

    assignment_texts = [
        t.strip()
        for t in (grp.assignment_method, *(arm.assignment_method for arm in grp.arms))
        if isinstance(t, str) and t.strip()
    ]
    for text in assignment_texts:
        if _NON_RANDOMIZED_ASSIGNMENT_RE.search(text):
            return False

    changed_texts = [
        t.strip()
        for t in (grp.changed_element, *(arm.changed_element for arm in grp.arms))
        if isinstance(t, str) and t.strip()
    ]
    for text in changed_texts:
        if _CONFOUNDED_CHANGED_ELEMENT_RE.search(text):
            return False

    held_fixed_texts = [
        t.strip()
        for t in (grp.held_fixed, *(arm.held_fixed for arm in grp.arms))
        if isinstance(t, str) and t.strip()
    ]
    if not held_fixed_texts:
        return False
    for text in held_fixed_texts:
        if _EMPTY_HELD_FIXED_RE.search(text):
            return False

    return True


def has_valid_direct_ab_test(evidence: CaseEvidenceBundle) -> bool:
    """Return True iff the case has at least one visible non-confounded multi-arm direct A/B test."""
    return any(
        is_ab_test_group_valid_controlled(grp) for grp in evidence.direct_ab_tests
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


def _has_unnegated_match(
    pattern: re.Pattern[str],
    text: str,
    *,
    clause_split_re: re.Pattern[str] = _CLAUSE_SPLIT_RE,
    allow_analytical_framing: bool = True,
) -> str | None:
    """Return the first matched snippet not exempted by direct same-clause negation or analytical framing."""
    for line in _iter_non_fenced_lines(text):
        for match in pattern.finditer(line):
            neg_start = max(0, match.start() - _NEGATION_LOOKBACK_CHARS)
            neg_prefix = line[neg_start : match.start()]
            neg_clause = clause_split_re.split(neg_prefix)[-1]
            if _NEGATION_CONTEXT_RE.search(neg_clause):
                continue

            if allow_analytical_framing:
                ana_start = max(0, match.start() - _ANALYTICAL_LOOKBACK_CHARS)
                ana_prefix = line[ana_start : match.start()]
                ana_clause = clause_split_re.split(ana_prefix)[-1]
                if _ANALYTICAL_FRAMING_RE.search(ana_clause):
                    continue

            return match.group(0)
    return None


def _has_unnegated_visual_depiction_claim(text: str) -> str | None:
    """Return the first visual depiction claim not exempted by same-clause negation/unavailability."""
    for line in _iter_non_fenced_lines(text):
        for clause in _VISUAL_CLAUSE_SPLIT_RE.split(line):
            match = _VISUAL_DEPICTION_CLAIM_RE.search(clause)
            if match is None:
                continue
            if _VISUAL_NEGATION_RE.search(clause):
                continue
            return match.group(0)
    return None


def _has_unnegated_causal_match(
    pattern: re.Pattern[str],
    text: str,
) -> str | None:
    """Return the first causal assertion not exempted by same-clause negation or epistemic hedge."""
    for line in _iter_non_fenced_lines(text):
        for match in pattern.finditer(line):
            # Inspect the enclosing clause containing the match
            prefix = line[: match.start()]
            suffix = line[match.end() :]
            clause_before = _CAUSAL_CLAUSE_SPLIT_RE.split(prefix)[-1]
            clause_after = _CAUSAL_CLAUSE_SPLIT_RE.split(suffix)[0]
            enclosing_clause = clause_before + match.group(0) + clause_after
            if _CAUSAL_HEDGE_OR_NEGATION_RE.search(clause_before + match.group(0)):
                continue
            if re.search(
                r"(?i)\b(?:observational(?:\s+only)?|non[- ]causal|unconfirmed|"
                r"hypothesi[sz]ed|cannot\s+(?:be\s+)?(?:isolated|proven|confirmed))\b",
                enclosing_clause,
            ):
                continue
            return match.group(0)
    return None


def _validate_pixel_grounding(
    body_by_h3: dict[str, str],
    evidence: CaseEvidenceBundle,
    *,
    tool_call_trace: Sequence[ToolCallTraceEntry],
    dataset_dir: Path | str | None,
) -> list[str]:
    """Check 1B: Block ungrounded visual depiction claims when image pixels were not attached."""
    image_assets = [m for m in evidence.ad_media_assets if m.media_type == "image"]
    if not image_assets:
        return []

    _, visually_inspected_tuple = summarize_asset_inspections(tool_call_trace)
    visually_inspected: set[str] = set(visually_inspected_tuple)

    if dataset_dir is not None and visually_inspected:
        fingerprints, _ = build_active_asset_fingerprints(
            evidence.ad_media_assets, Path(dataset_dir)
        )
        for aid in list(visually_inspected):
            fp = fingerprints.get(aid)
            if fp is not None:
                visually_inspected.update(fp.identical_to_asset_ids)

    image_asset_ids = {f"{m.ad_id}:asset_{m.position}" for m in image_assets}
    visually_inspected_images = image_asset_ids & visually_inspected
    uninspected_image_asset_ids = image_asset_ids - visually_inspected_images

    image_assets_by_ad: dict[str, set[str]] = {}
    for m in image_assets:
        image_assets_by_ad.setdefault(m.ad_id, set()).add(f"{m.ad_id}:asset_{m.position}")
    uninspected_image_ad_ids = {
        ad_id
        for ad_id, aids in image_assets_by_ad.items()
        if aids and aids.isdisjoint(visually_inspected_images)
    }

    # Visually inspected non-image assets/ads (e.g. videos whose frames were attached)
    inspected_video_asset_ids = {
        f"{m.ad_id}:asset_{m.position}"
        for m in evidence.ad_media_assets
        if m.media_type != "image" and f"{m.ad_id}:asset_{m.position}" in visually_inspected
    }
    inspected_video_ad_ids = {
        m.ad_id
        for m in evidence.ad_media_assets
        if m.media_type != "image" and f"{m.ad_id}:asset_{m.position}" in visually_inspected
    }

    reasons: list[str] = []
    if len(visually_inspected_images) == 0:
        uninspected_tokens = {
            tok: _token_pattern(tok)
            for tok in (uninspected_image_asset_ids | uninspected_image_ad_ids)
        }
        inspected_video_tokens = {
            tok: _token_pattern(tok)
            for tok in (inspected_video_asset_ids | inspected_video_ad_ids)
        }
        for section in _VISUAL_SECTIONS:
            sec_body = body_by_h3.get(section)
            if not sec_body:
                continue
            for line in _iter_non_fenced_lines(sec_body):
                claim = _has_unnegated_visual_depiction_claim(line)
                if claim is None:
                    continue
                mentions_uninspected_img = any(
                    pat.search(line) for pat in uninspected_tokens.values()
                )
                mentions_inspected_vid = any(
                    pat.search(line) for pat in inspected_video_tokens.values()
                )
                if mentions_inspected_vid and not mentions_uninspected_img:
                    continue
                reasons.append(
                    f"Pixel-grounding violation in '### {section}': zero active-case image "
                    f"assets were visually inspected (pixels attached), but an unnegated visual "
                    f"depiction claim '{claim}' was found."
                )
                break
    elif uninspected_image_asset_ids:
        uninspected_tokens = {
            tok: _token_pattern(tok)
            for tok in (uninspected_image_asset_ids | uninspected_image_ad_ids)
        }
        inspected_image_ad_ids = {
            ad_id
            for ad_id, aids in image_assets_by_ad.items()
            if not aids.isdisjoint(visually_inspected_images)
        }
        inspected_tokens = {
            tok: _token_pattern(tok)
            for tok in (
                visually_inspected_images
                | inspected_image_ad_ids
                | inspected_video_asset_ids
                | inspected_video_ad_ids
            )
        }
        for section in _VISUAL_SECTIONS:
            sec_body = body_by_h3.get(section)
            if not sec_body:
                continue
            for line in _iter_non_fenced_lines(sec_body):
                matched_uninspected = [
                    tok
                    for tok, pat in sorted(
                        uninspected_tokens.items(), key=lambda kv: natural_sort_key(kv[0])
                    )
                    if pat.search(line)
                ]
                if not matched_uninspected:
                    continue
                mentions_inspected = any(
                    pat.search(line) for pat in inspected_tokens.values()
                )
                if not mentions_inspected:
                    claim = _has_unnegated_visual_depiction_claim(line)
                    if claim is not None:
                        reasons.append(
                            f"Pixel-grounding violation in '### {section}': line references "
                            f"uninspected image asset/ad {matched_uninspected} with unnegated "
                            f"visual depiction claim '{claim}'."
                        )
                        break
                else:
                    # Line mentions both inspected and uninspected assets: check clauses referencing uninspected
                    found_in_clause = False
                    for clause in _VISUAL_CLAUSE_SPLIT_RE.split(line):
                        clause_uninspected = [
                            tok
                            for tok in matched_uninspected
                            if uninspected_tokens[tok].search(clause)
                        ]
                        if not clause_uninspected:
                            continue
                        claim = _has_unnegated_visual_depiction_claim(clause)
                        if claim is not None:
                            reasons.append(
                                f"Pixel-grounding violation in '### {section}': clause references "
                                f"uninspected image asset/ad {clause_uninspected} with unnegated "
                                f"visual depiction claim '{claim}'."
                            )
                            found_in_clause = True
                            break
                    if found_in_clause:
                        break
    return reasons


def _validate_single_delivery_table_rows(
    body_markdown: str,
    evidence: CaseEvidenceBundle,
) -> list[str]:
    """Check 3A & 3C: Verify single-delivery Markdown table rows against CaseEvidenceBundle ground truth."""
    all_deliveries = (*evidence.direct_deliveries, *evidence.peer_deliveries)
    if not all_deliveries:
        return []

    delivery_map = {v.delivery.delivery_id: v for v in all_deliveries}
    delivery_patterns = {
        did: _token_pattern(did)
        for did in sorted(delivery_map.keys(), key=natural_sort_key)
    }

    known_ad_ids = {
        a.ad_id for a in (*evidence.campaign_ads, *evidence.peer_ads)
    } | {v.delivery.ad_id for v in all_deliveries}
    ad_patterns = {
        aid: _token_pattern(aid) for aid in sorted(known_ad_ids, key=natural_sort_key)
    }

    scope_eligibility: dict[str, int | None] = {}
    for s in (
        *evidence.eligible_scopes,
        *evidence.ineligible_scopes,
        *evidence.unknown_eligibility_scopes,
        *evidence.peer_scopes,
    ):
        scope_eligibility[s.scope_id] = s.eligible
    for v in all_deliveries:
        scope_eligibility.setdefault(v.delivery.scope_id, v.scope_eligible)
    scope_patterns = {
        sid: _token_pattern(sid)
        for sid in sorted(scope_eligibility.keys(), key=natural_sort_key)
    }

    outcome_report_to_delivery = {
        r.record.report_id: r.record.delivery_id
        for r in (*evidence.direct_outcome_reports, *evidence.peer_outcome_reports)
    }
    outcome_patterns = {
        rid: _token_pattern(rid)
        for rid in sorted(outcome_report_to_delivery.keys(), key=natural_sort_key)
    }

    secondary_report_to_delivery = {
        r.record.report_id: r.record.delivery_id
        for r in (*evidence.direct_secondary_reports, *evidence.peer_secondary_reports)
    }
    secondary_patterns = {
        rid: _token_pattern(rid)
        for rid in sorted(secondary_report_to_delivery.keys(), key=natural_sort_key)
    }

    reasons: list[str] = []
    seen_reasons: set[str] = set()

    def _add(msg: str) -> None:
        if msg not in seen_reasons:
            seen_reasons.add(msg)
            reasons.append(msg)

    for line in _iter_non_fenced_lines(body_markdown):
        stripped = line.strip()
        if stripped.count("|") < 2 or _TABLE_SEPARATOR_RE.match(stripped):
            continue
        matched_deliveries = [
            did for did, pat in delivery_patterns.items() if pat.search(stripped)
        ]
        if len(matched_deliveries) != 1:
            continue

        did = matched_deliveries[0]
        view = delivery_map[did]
        expected_ad = view.delivery.ad_id
        expected_scope = view.delivery.scope_id
        expected_eligible = (
            view.scope_eligible
            if view.scope_eligible is not None
            else scope_eligibility.get(expected_scope)
        )

        # Verify uniquely matched ad_id
        matched_ads = [aid for aid, pat in ad_patterns.items() if pat.search(stripped)]
        if len(matched_ads) == 1 and matched_ads[0] != expected_ad:
            _add(
                f"Factual table row mismatch for '{did}': row associates '{did}' with "
                f"ad '{matched_ads[0]}', but ground truth is '{expected_ad}'."
            )

        # Verify uniquely matched scope_id
        matched_scopes = [
            sid for sid, pat in scope_patterns.items() if pat.search(stripped)
        ]
        if len(matched_scopes) == 1 and matched_scopes[0] != expected_scope:
            _add(
                f"Factual table row mismatch for '{did}': row associates '{did}' with "
                f"scope '{matched_scopes[0]}', but ground truth is '{expected_scope}'."
            )

        # Verify outcome_report_ids belonging to this delivery
        matched_outcome_reports = [
            rid for rid, pat in outcome_patterns.items() if pat.search(stripped)
        ]
        for rid in matched_outcome_reports:
            actual_did = outcome_report_to_delivery[rid]
            if actual_did != did:
                _add(
                    f"Factual table row mismatch for '{did}': row associates outcome report "
                    f"'{rid}' with '{did}', but ground truth ties '{rid}' to '{actual_did}'."
                )

        # Verify secondary_report_ids belonging to this delivery
        matched_secondary_reports = [
            rid for rid, pat in secondary_patterns.items() if pat.search(stripped)
        ]
        for rid in matched_secondary_reports:
            actual_did = secondary_report_to_delivery[rid]
            if actual_did != did:
                _add(
                    f"Factual table row mismatch for '{did}': row associates secondary report "
                    f"'{rid}' with '{did}', but ground truth ties '{rid}' to '{actual_did}'."
                )

        # Check 3C: Verify explicit Eligible (1) / Ineligible (0) cell markers
        cells = [cell.strip() for cell in stripped.strip("|").split("|")]
        for cell in cells:
            marks_eligible = bool(
                _ELIGIBLE_EXPLICIT_RE.search(cell)
                or _ELIGIBLE_CELL_EXACT_RE.match(cell)
            )
            marks_ineligible = bool(
                _INELIGIBLE_EXPLICIT_RE.search(cell)
                or _INELIGIBLE_CELL_EXACT_RE.match(cell)
            )
            if marks_eligible and not marks_ineligible:
                if expected_eligible == 0 or view.scope_type == "peer":
                    _add(
                        f"Factual eligibility mismatch for '{did}' (scope '{expected_scope}'): "
                        f"table row marks delivery as Eligible, but ground truth eligibility "
                        f"is {expected_eligible} (scope_type='{view.scope_type}')."
                    )
            elif marks_ineligible and not marks_eligible:
                if expected_eligible == 1 and view.scope_type == "case":
                    _add(
                        f"Factual eligibility mismatch for '{did}' (scope '{expected_scope}'): "
                        f"table row marks delivery as Ineligible, but ground truth eligibility "
                        f"is 1 (Eligible)."
                    )

    return reasons


def _validate_report_dates(
    body_markdown: str,
    evidence: CaseEvidenceBundle,
) -> list[str]:
    """Check 3B: Verify explicit reported_on and settles_on date assertions against CaseEvidenceBundle."""
    all_deliveries = (*evidence.direct_deliveries, *evidence.peer_deliveries)
    delivery_dates = {v.delivery.delivery_id: v.delivery.delivery_date for v in all_deliveries}

    # report_id -> (reported_on, settles_on, parent_delivery_date)
    report_truth: dict[str, tuple[str, str | None, str | None]] = {}
    for rep in (*evidence.direct_outcome_reports, *evidence.peer_outcome_reports):
        r = rep.record
        report_truth[r.report_id] = (
            r.reported_on,
            r.settles_on,
            delivery_dates.get(r.delivery_id),
        )
    for rep in (*evidence.direct_secondary_reports, *evidence.peer_secondary_reports):
        r = rep.record
        report_truth[r.report_id] = (
            r.reported_on,
            r.settles_on,
            delivery_dates.get(r.delivery_id),
        )
    for seg in (*evidence.direct_video_segments, *evidence.peer_video_segments):
        report_truth[seg.segment_report_id] = (
            seg.reported_on,
            None,
            delivery_dates.get(seg.delivery_id),
        )

    if not report_truth:
        return []

    known_ids_sorted = sorted(report_truth.keys(), key=lambda s: (-len(s), s))
    known_id_alt = "|".join(re.escape(rid) for rid in known_ids_sorted)
    known_id_capture = (
        rf"[`*_]*(?<![A-Za-z0-9_-])({known_id_alt})(?![A-Za-z0-9_-])[`*_]*"
    )
    reported_in_on_re = re.compile(
        rf"(?i)\breported\s+(?:in|via|by|under|from)\s+{known_id_capture}\s+on\s+{_DATE_CAPTURE}"
    )
    report_paren_reported_re = re.compile(
        rf"(?i){known_id_capture}\s*\([^)\n]{{0,80}}?\breported(?:_on|\s+on)?\s*(?:=|:)?\s*{_DATE_CAPTURE}"
    )
    report_verb_reported_re = re.compile(
        rf"(?i){known_id_capture}\s*(?:,|\s+(?:was|is))?\s*\breported\s+on\s+{_DATE_CAPTURE}"
    )
    report_settles_on_re = re.compile(
        rf"(?i){known_id_capture}[^.;\n]{{0,80}}?\bsettl(?:es|ed|ing)(?:_on|\s+on)?\s*(?:=|:)?\s*{_DATE_CAPTURE}"
    )
    report_paren_settles_re = re.compile(
        rf"(?i){known_id_capture}\s*\([^)\n]{{0,80}}?\bsettles_on\s*=\s*{_DATE_CAPTURE}"
    )

    other_id_patterns = {
        rid: _token_pattern(rid) for rid in report_truth
    }
    reasons: list[str] = []
    seen_keys: set[tuple[str, str, str]] = set()

    def _record_reported_mismatch(rid: str, claimed: str) -> None:
        expected_reported, _, parent_delivery_date = report_truth[rid]
        if claimed == expected_reported:
            return
        key = ("reported_on", rid, claimed)
        if key in seen_keys:
            return
        seen_keys.add(key)
        if parent_delivery_date is not None and claimed == parent_delivery_date:
            reasons.append(
                f"Factual report date mismatch for '{rid}': text states reported_on "
                f"'{claimed}' (delivery-date conflation: '{claimed}' is the parent "
                f"delivery_date, not reported_on), but ground truth reported_on is "
                f"'{expected_reported}'."
            )
        else:
            reasons.append(
                f"Factual report date mismatch for '{rid}': text states reported_on "
                f"'{claimed}', but ground truth reported_on is '{expected_reported}'."
            )

    def _record_settles_mismatch(rid: str, claimed: str) -> None:
        _, expected_settles, parent_delivery_date = report_truth[rid]
        if expected_settles is None or claimed == expected_settles:
            return
        key = ("settles_on", rid, claimed)
        if key in seen_keys:
            return
        seen_keys.add(key)
        if parent_delivery_date is not None and claimed == parent_delivery_date:
            reasons.append(
                f"Factual settlement date mismatch for '{rid}': text states settles_on "
                f"'{claimed}' (delivery-date conflation: '{claimed}' is the parent "
                f"delivery_date, not settles_on), but ground truth settles_on is "
                f"'{expected_settles}'."
            )
        else:
            reasons.append(
                f"Factual settlement date mismatch for '{rid}': text states settles_on "
                f"'{claimed}', but ground truth settles_on is '{expected_settles}'."
            )

    for line in _iter_non_fenced_lines(body_markdown):
        # Reported-on patterns
        for pat in (reported_in_on_re, report_paren_reported_re, report_verb_reported_re):
            for match in pat.finditer(line):
                rid, claimed = match.group(1), match.group(2)
                if rid not in report_truth:
                    continue
                prefix_window = line[max(0, match.start() - 25) : match.start()]
                if _IMMEDIATE_DATE_NEGATION_RE.search(prefix_window):
                    continue
                # Ensure no other known report ID intervenes between rid and date
                intervening = line[match.end(1) : match.start(2)]
                if any(
                    other != rid and other_id_patterns[other].search(intervening)
                    for other in other_id_patterns
                ):
                    continue
                _record_reported_mismatch(rid, claimed)

        # Settles-on patterns
        for pat in (report_settles_on_re, report_paren_settles_re):
            for match in pat.finditer(line):
                rid, claimed = match.group(1), match.group(2)
                if rid not in report_truth:
                    continue
                intervening = line[match.end(1) : match.start(2)]
                if _IMMEDIATE_DATE_NEGATION_RE.search(intervening):
                    continue
                if any(
                    other != rid and other_id_patterns[other].search(intervening)
                    for other in other_id_patterns
                ):
                    continue
                _record_settles_mismatch(rid, claimed)

    return reasons


def _extract_h2_sections(markdown: str) -> list[tuple[str, str]]:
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


def _extract_h3_subsections(markdown: str) -> list[tuple[str, str]]:
    sections: list[tuple[str, list[str]]] = []
    in_fence = False
    for line in markdown.splitlines():
        if _FENCE_RE.match(line.strip()):
            in_fence = not in_fence
            if sections:
                sections[-1][1].append(line)
            continue
        if not in_fence:
            match = _H3_LINE_RE.match(line)
            if match is not None:
                sections.append((match.group(1).strip(), []))
                continue
        if sections:
            sections[-1][1].append(line)
    return [(heading, "\n".join(body_lines).strip()) for heading, body_lines in sections]


def _strip_optional_leading_stage2_heading(markdown: str) -> str:
    lines = markdown.strip().splitlines()
    if lines:
        match = _H2_LINE_RE.match(lines[0])
        if match is not None and match.group(1).strip() == STAGE2_HEADING:
            return "\n".join(lines[1:]).strip()
    return markdown.strip()


def split_stage1_and_stage2(markdown: str) -> tuple[str, str | None]:
    """Split a case context Markdown file into (stage1_prefix, stage2_section_or_none).

    Splits strictly on an exact `## Stage 2 — Advertisement and Performance Analysis`
    heading outside fenced code blocks, preserving the Stage 1 prefix byte-for-byte.
    """
    in_fence = False
    offset = 0
    for line in markdown.splitlines(keepends=True):
        stripped_line = line.rstrip("\r\n")
        if _FENCE_RE.match(stripped_line.strip()):
            in_fence = not in_fence
        elif not in_fence:
            match = _H2_LINE_RE.match(stripped_line)
            if match is not None and match.group(1).strip() == STAGE2_HEADING:
                raw_prefix = markdown[:offset]
                stage2_part = markdown[offset:]
                # Strip the single blank separator line inserted by append_stage2
                # so the Stage 1 prefix round-trips byte-for-byte identically.
                if raw_prefix.endswith("\n\n"):
                    stage1_prefix = raw_prefix[:-1]
                else:
                    stage1_prefix = raw_prefix
                return stage1_prefix, stage2_part
        offset += len(line)
    return markdown, None


def validate_stage1_context_file(
    path: Path,
    *,
    expected_case_id: str | None = None,
    expected_as_of: str | None = None,
    valid_source_ids: Collection[str] | None = None,
) -> tuple[str, str | None]:
    """Verify that a Stage 1 context file exists, is readable UTF-8, and has valid Stage 1 content."""
    target = Path(path)
    if not target.exists():
        raise Stage1ContextMissingError(
            f"Required Stage 1 context file does not exist: {target}"
        )
    if target.is_dir():
        raise Stage1ContextInvalidError(
            f"Stage 1 context path is a directory, not a file: {target}"
        )
    try:
        content = target.read_text(encoding="utf-8")
    except (OSError, UnicodeDecodeError) as exc:
        raise Stage1ContextInvalidError(
            f"Failed to read Stage 1 context file '{target}' as UTF-8: {exc}"
        ) from exc

    if not content.strip():
        raise Stage1ContextInvalidError(f"Stage 1 context file is empty: {target}")

    stage1_prefix, stage2_block = split_stage1_and_stage2(content)
    h2_sections = _extract_h2_sections(stage1_prefix)
    h2_headings = [heading for heading, _ in h2_sections]

    counts: dict[str, int] = {}
    for heading in h2_headings:
        counts[heading] = counts.get(heading, 0) + 1

    missing = [req for req in REQUIRED_CONTEXT_SECTIONS if counts.get(req, 0) == 0]
    if missing:
        raise Stage1ContextInvalidError(
            f"Stage 1 context file '{target}' is missing required Stage 1 H2 section(s): {missing}."
        )
    duplicates = [req for req in REQUIRED_CONTEXT_SECTIONS if counts.get(req, 0) > 1]
    if duplicates:
        raise Stage1ContextInvalidError(
            f"Stage 1 context file '{target}' has duplicate Stage 1 H2 section(s): {duplicates}."
        )
    found_req_order = [h for h in h2_headings if h in REQUIRED_CONTEXT_SECTIONS]
    if found_req_order != list(REQUIRED_CONTEXT_SECTIONS):
        raise Stage1ContextInvalidError(
            f"Stage 1 context file '{target}' has out-of-order Stage 1 H2 sections. "
            f"Expected {list(REQUIRED_CONTEXT_SECTIONS)}, found {found_req_order}."
        )

    body_by_h2: dict[str, str] = {}
    for heading, body in h2_sections:
        if heading not in body_by_h2:
            body_by_h2[heading] = body

    for req in REQUIRED_CONTEXT_SECTIONS:
        if not body_by_h2.get(req, "").strip():
            raise Stage1ContextInvalidError(
                f"Stage 1 context file '{target}' has an empty required H2 section: '## {req}'."
            )

    if expected_case_id is not None or expected_as_of is not None:
        metadata_body = body_by_h2.get("Metadata")
        if metadata_body is None or not metadata_body.strip():
            raise Stage1ContextInvalidError(
                f"Stage 1 context file '{target}' is missing required '## Metadata' section "
                "to verify active case identity and as_of cutoff."
            )
        if expected_case_id is not None:
            case_match = _META_CASE_ID_RE.search(metadata_body)
            found_case_id = case_match.group(1) if case_match is not None else None
            if found_case_id != expected_case_id:
                raise Stage1ContextInvalidError(
                    f"Stage 1 context file '{target}' Metadata Case ID mismatch: "
                    f"expected '{expected_case_id}', found {found_case_id!r}."
                )
        if expected_as_of is not None:
            as_of_match = _META_AS_OF_RE.search(metadata_body)
            found_as_of = as_of_match.group(1) if as_of_match is not None else None
            if found_as_of != expected_as_of:
                raise Stage1ContextInvalidError(
                    f"Stage 1 context file '{target}' Metadata As-Of Cutoff mismatch: "
                    f"expected '{expected_as_of}', found {found_as_of!r}."
                )

    if valid_source_ids:
        evidence_refs_body = body_by_h2.get("Evidence References", "")
        if not any(
            _token_pattern(source_id).search(evidence_refs_body)
            for source_id in valid_source_ids
        ):
            raise Stage1ContextInvalidError(
                f"Stage 1 context file '{target}' section '## Evidence References' does not "
                "reference any valid visible source ID for the active case."
            )

    return stage1_prefix, stage2_block


class Stage2ContextValidator:
    """Validates generated Stage 2 Markdown for structure, grounding, as_of safety, and policy."""

    def validate(
        self,
        generated_markdown: str,
        evidence: CaseEvidenceBundle,
        *,
        tool_call_trace: Sequence[ToolCallTraceEntry] | None = None,
        dataset_dir: Path | str | None = None,
    ) -> Stage2ValidationResult:
        """Validate LLM-generated Stage 2 analytical Markdown against all Stage 2 invariants."""
        reasons: list[str] = []

        if not isinstance(generated_markdown, str) or not generated_markdown.strip():
            raise Stage2ValidationError(
                f"Generated Stage 2 context for case '{evidence.case.case_id}' is empty.",
                reasons=("Generated Stage 2 Markdown content is empty.",),
            )

        body_markdown = _strip_optional_leading_stage2_heading(generated_markdown)
        if not body_markdown:
            raise Stage2ValidationError(
                f"Generated Stage 2 context for case '{evidence.case.case_id}' has no body.",
                reasons=("Generated Stage 2 Markdown body is empty.",),
            )

        # 1. Reject any stray H2 headings inside Stage 2 body
        stray_h2 = _extract_h2_headings(body_markdown)
        if stray_h2:
            reasons.append(
                f"Stray H2 heading(s) are not allowed inside Stage 2 body: {stray_h2}."
            )

        # 2. Required 9 H3 subsections: presence, uniqueness, exact order, substantive content
        extracted = _extract_h3_subsections(body_markdown)
        found_h3 = [heading for heading, _ in extracted]
        counts: dict[str, int] = {}
        for heading in found_h3:
            counts[heading] = counts.get(heading, 0) + 1

        missing = [
            req for req in REQUIRED_STAGE2_SUBSECTIONS if counts.get(req, 0) == 0
        ]
        if missing:
            reasons.append(f"Missing required Stage 2 H3 subsection(s): {missing}.")

        duplicates = [
            req for req in REQUIRED_STAGE2_SUBSECTIONS if counts.get(req, 0) > 1
        ]
        if duplicates:
            reasons.append(f"Duplicate required Stage 2 H3 subsection(s): {duplicates}.")

        present_req_in_order = [
            h for h in found_h3 if h in REQUIRED_STAGE2_SUBSECTIONS
        ]
        expected_present_order = [
            req for req in REQUIRED_STAGE2_SUBSECTIONS if req in counts
        ]
        if not duplicates and present_req_in_order != expected_present_order:
            reasons.append(
                "Required Stage 2 H3 subsections are out of order. "
                f"Expected {list(REQUIRED_STAGE2_SUBSECTIONS)}, found {present_req_in_order}."
            )

        body_by_h3: dict[str, str] = {}
        for heading, body in extracted:
            if heading in REQUIRED_STAGE2_SUBSECTIONS and heading not in body_by_h3:
                body_by_h3[heading] = body

        for req in REQUIRED_STAGE2_SUBSECTIONS:
            if req not in body_by_h3:
                continue
            body = body_by_h3[req].strip()
            alnum_len = len(_SUBSTANTIVE_CHAR_RE.findall(body))
            if (
                not body
                or alnum_len < _MIN_SUBSECTION_BODY_CHARS
                or _PLACEHOLDER_RE.match(body)
            ):
                reasons.append(
                    f"Subsection '### {req}' has insufficient or placeholder content "
                    f"(alphanumeric length={alnum_len}, minimum={_MIN_SUBSECTION_BODY_CHARS})."
                )

        # 3. Grounded visible source / asset citations
        asset_ids = {
            f"{m.ad_id}:asset_{m.position}" for m in evidence.ad_media_assets
        }
        allowed_ids = set(evidence.valid_source_ids) | asset_ids
        cited_ids: list[str] = []
        for source_id in sorted(allowed_ids, key=natural_sort_key):
            if _token_pattern(source_id).search(body_markdown):
                cited_ids.append(source_id)

        if not cited_ids:
            reasons.append(
                "Generated Stage 2 analysis does not cite any valid visible source or asset ID."
            )

        if evidence.campaign_ads or evidence.peer_ads:
            record_level_ids = {
                *asset_ids,
                *(a.ad_id for a in evidence.campaign_ads),
                *(a.ad_id for a in evidence.peer_ads),
                *(v.delivery.delivery_id for v in evidence.direct_deliveries),
                *(v.delivery.delivery_id for v in evidence.peer_deliveries),
                *(r.record.report_id for r in evidence.direct_outcome_reports),
                *(r.record.report_id for r in evidence.direct_secondary_reports),
                *(s.segment_report_id for s in evidence.direct_video_segments),
                *(s.segment_report_id for s in evidence.peer_video_segments),
                *(g.comparison_id for g in evidence.direct_ab_tests),
            }
            if not any(cid in record_level_ids for cid in cited_ids):
                reasons.append(
                    "Generated Stage 2 analysis must cite at least one visible ad, asset, "
                    "delivery, report, segment, or comparison ID."
                )

        if allowed_ids and "Evidence References" in body_by_h3:
            ev_refs_body = body_by_h3["Evidence References"]
            if not any(_token_pattern(sid).search(ev_refs_body) for sid in allowed_ids):
                reasons.append(
                    "Subsection '### Evidence References' must cite at least one valid "
                    "visible source or asset ID."
                )

        # 4. Zero post-as_of leaked IDs (case-insensitive, '/' treated as boundary for non-path IDs)
        leaked_ids = [
            excluded_id
            for excluded_id in sorted(
                evidence.excluded_post_as_of_source_ids, key=natural_sort_key
            )
            if _token_pattern(excluded_id, case_insensitive=True).search(body_markdown)
        ]
        if leaked_ids:
            reasons.append(
                f"Generated Stage 2 analysis references post-as_of excluded source ID(s): {leaked_ids}."
            )

        # 5. Anti-allocation guardrails
        schema_match = _EXPLICIT_ALLOCATION_SCHEMA_RE.search(body_markdown)
        if schema_match is not None:
            reasons.append(
                f"Anti-allocation violation: prohibited allocation field '{schema_match.group(0)}' found."
            )

        heading_match = _EXPLICIT_ALLOCATION_HEADING_RE.search(body_markdown)
        if heading_match is not None:
            reasons.append(
                "Anti-allocation violation: prohibited final allocation header/label "
                f"'{heading_match.group(0).strip()}' found."
            )

        directive_match = _has_unnegated_match(
            _DIRECTIVE_ALLOCATION_RE, body_markdown
        ) or _has_unnegated_match(_TARGET_FIRST_ALLOCATION_RE, body_markdown)
        if directive_match is not None:
            reasons.append(
                "Anti-allocation violation: prohibited budget-to-target allocation directive "
                f"'{directive_match}' found."
            )

        unallocated_match = _has_unnegated_match(_LEAVE_UNALLOCATED_RE, body_markdown)
        if unallocated_match is not None:
            reasons.append(
                "Anti-allocation violation: prohibited unallocated-budget directive "
                f"'{unallocated_match}' found."
            )

        decision_label_match = _has_unnegated_match(
            _DECISION_LABEL_RE,
            body_markdown,
            allow_analytical_framing=False,
        )
        if decision_label_match is not None:
            reasons.append(
                "Anti-allocation violation: prohibited decision-oriented label "
                f"'{decision_label_match.strip()}' found (use neutral analytical labels "
                "such as 'Top Qualifying Candidate' instead of recommendation/decision labels)."
            )

        prescriptive_unallocated_match = _has_unnegated_match(
            _PRESCRIPTIVE_UNALLOCATED_RE,
            body_markdown,
            clause_split_re=_MODAL_CLAUSE_SPLIT_RE,
            allow_analytical_framing=False,
        )
        if prescriptive_unallocated_match is not None:
            reasons.append(
                "Anti-allocation violation: prohibited prescriptive unallocated-budget "
                f"directive '{prescriptive_unallocated_match}' found (report capacity ceilings "
                "and budget-to-capacity gaps neutrally)."
            )

        # 6. Area 1 (Check 1B & 1C): Pixel-grounding & precomputed-summary disclosure
        if tool_call_trace is not None:
            reasons.extend(
                _validate_pixel_grounding(
                    body_by_h3,
                    evidence,
                    tool_call_trace=tool_call_trace,
                    dataset_dir=dataset_dir,
                )
            )
            called_creative_summary = any(
                entry.tool_name == "get_ad_creative_summary" and entry.status == "ok"
                for entry in tool_call_trace
            )
            if (
                called_creative_summary
                and _PRECOMPUTED_SUMMARY_DISCLOSURE_RE.search(body_markdown) is None
            ):
                reasons.append(
                    "Limitation disclosure violation: tool 'get_ad_creative_summary' returned "
                    "precomputed_creative_summary_available=false, but the Stage 2 analysis "
                    "omits an explicit disclosure that no precomputed creative summaries are available."
                )

        # 7. Area 2: Causal reasoning guardrails when zero valid controlled direct A/B tests exist
        if not has_valid_direct_ab_test(evidence):
            causal_match = _has_unnegated_causal_match(
                _CAUSAL_ISOLATION_RE, body_markdown
            ) or _has_unnegated_causal_match(_CREATIVE_CAUSAL_VERB_RE, body_markdown)
            if causal_match is not None:
                reasons.append(
                    "Unsupported causal claim: no valid non-confounded multi-arm direct "
                    f"A/B test exists on or before as_of, but unhedged causal phrasing "
                    f"'{causal_match}' was found."
                )

        # 8. Area 3: Deterministic factual table row & report-date verification
        reasons.extend(_validate_single_delivery_table_rows(body_markdown, evidence))
        reasons.extend(_validate_report_dates(body_markdown, evidence))

        if reasons:
            raise Stage2ValidationError(
                f"Generated Stage 2 analysis for case '{evidence.case.case_id}' failed "
                f"validation ({len(reasons)} issue(s)): " + " ".join(reasons),
                reasons=reasons,
            )

        return Stage2ValidationResult(
            is_valid=True,
            cited_source_ids=tuple(cited_ids),
            subsections_found=tuple(found_h3),
        )


class Stage2ContextAppender:
    """Validates and atomically appends Stage 2 Markdown to an existing Stage 1 context file."""

    def __init__(
        self,
        contexts_dir: Path | str = DEFAULT_CONTEXTS_DIR,
        *,
        validator: Stage2ContextValidator | None = None,
        dataset_dir: Path | str | None = None,
    ) -> None:
        self.contexts_dir: Path = Path(contexts_dir)
        self.validator: Stage2ContextValidator = validator or Stage2ContextValidator()
        self.dataset_dir: Path | None = (
            Path(dataset_dir) if dataset_dir is not None else None
        )

    def target_path(self, case_id: str) -> Path:
        """Return the validated target Markdown path for case_id (blocking traversal/reserved stems)."""
        if not isinstance(case_id, str) or not _SAFE_CASE_ID_RE.match(case_id):
            raise Stage2ContextWriteError(
                f"Invalid or unsafe case_id for context filename: {case_id!r}."
            )
        if case_id.strip().lower() in RESERVED_CONTEXT_STEMS:
            raise Stage2ContextWriteError(
                f"Reserved foundation document stem cannot be used as a case_id: {case_id!r}."
            )
        return self.contexts_dir / f"{case_id}.md"

    def has_stage2(self, case_id: str) -> bool:
        """Return True iff the case context file exists, has valid Stage 1, and already contains Stage 2."""
        path = self.target_path(case_id)
        if not path.exists():
            return False
        _, stage2_block = validate_stage1_context_file(path)
        return stage2_block is not None

    def read_stage1_prefix(self, case_id: str) -> str:
        """Validate the Stage 1 context file and return its exact Stage 1 prefix."""
        stage1_prefix, _ = validate_stage1_context_file(self.target_path(case_id))
        return stage1_prefix

    def inspect_existing_stage2(
        self,
        evidence: CaseEvidenceBundle,
    ) -> Stage2AppendResult | None:
        """Return a Stage2AppendResult if Stage 2 is already present on disk, else None."""
        path = self.target_path(evidence.case.case_id)
        stage1_prefix, existing_stage2 = validate_stage1_context_file(
            path,
            expected_case_id=evidence.case.case_id,
            expected_as_of=evidence.case.as_of,
            valid_source_ids=evidence.valid_source_ids,
        )
        if existing_stage2 is None:
            return None
        stage1_sha = _sha256_text(stage1_prefix)
        ts_match = _TIMESTAMP_META_RE.search(existing_stage2)
        existing_ts = ts_match.group(1) if ts_match is not None else ""

        asset_ids = {
            f"{m.ad_id}:asset_{m.position}" for m in evidence.ad_media_assets
        }
        allowed_ids = set(evidence.valid_source_ids) | asset_ids
        cited = tuple(
            sid
            for sid in sorted(allowed_ids, key=natural_sort_key)
            if _token_pattern(sid).search(existing_stage2)
        )
        return Stage2AppendResult(
            case_id=evidence.case.case_id,
            campaign_id=evidence.campaign_id,
            output_path=path,
            already_present=True,
            replaced_existing_stage2=False,
            cited_source_ids=cited,
            generated_at=existing_ts,
            stage1_sha256_before=stage1_sha,
            stage1_sha256_after=stage1_sha,
        )

    def render_stage2_block(
        self,
        evidence: CaseEvidenceBundle,
        llm_response: Stage2LLMResponse,
        *,
        generated_at: str,
        assets_inspected: Sequence[str] = (),
        assets_metadata_inspected: Sequence[str] | None = None,
        assets_visually_inspected: Sequence[str] | None = None,
    ) -> str:
        """Render the canonical Stage 2 H2 block with audit metadata and validated H3 body."""
        case = evidence.case
        tool_counts: dict[str, int] = {}
        for entry in llm_response.tool_call_trace:
            tool_counts[entry.tool_name] = tool_counts.get(entry.tool_name, 0) + 1
        tool_summary = (
            ", ".join(f"{name}={count}" for name, count in sorted(tool_counts.items()))
            if tool_counts
            else "none"
        )
        trace_meta, trace_visual = summarize_asset_inspections(
            llm_response.tool_call_trace
        )
        if assets_metadata_inspected is not None:
            unique_meta = sorted(set(assets_metadata_inspected), key=natural_sort_key)
        elif trace_meta or trace_visual:
            unique_meta = list(trace_meta)
        else:
            unique_meta = sorted(set(assets_inspected), key=natural_sort_key)

        if assets_visually_inspected is not None:
            unique_visual = sorted(set(assets_visually_inspected), key=natural_sort_key)
        else:
            unique_visual = list(trace_visual)

        metadata_summary = ", ".join(unique_meta) if unique_meta else "none"
        visual_summary = ", ".join(unique_visual) if unique_visual else "none"

        header_lines: list[str] = [
            f"## {STAGE2_HEADING}",
            "",
            "- **Stage:** Stage 2 — Advertisement and Performance Analysis (Non-Decision Analytical Context)",
            f"- **Analysis Timestamp (UTC):** `{generated_at}`",
            f"- **Case ID:** `{case.case_id}`",
            f"- **Campaign ID:** `{evidence.campaign_id}`",
            f"- **As-Of Cutoff:** `{case.as_of}`",
            f"- **LLM Provider:** `{llm_response.provider_name}`",
            f"- **LLM Model:** `{llm_response.model_name}`",
            f"- **Tool Loop Rounds Completed:** `{llm_response.rounds_completed}`",
            f"- **Tool Calls Executed:** `{len(llm_response.tool_call_trace)}` (`{tool_summary}`)",
            f"- **Creative Assets Metadata-Inspected:** `{metadata_summary}`",
            f"- **Creative Assets Visually Inspected (Pixels Attached):** `{visual_summary}`",
        ]
        if llm_response.total_tokens is not None:
            header_lines.append(
                f"- **Token Usage:** input=`{llm_response.input_tokens}`, "
                f"output=`{llm_response.output_tokens}`, "
                f"thoughts=`{llm_response.thoughts_tokens}`, "
                f"tool_use_prompt=`{llm_response.tool_use_prompt_tokens}`, "
                f"total=`{llm_response.total_tokens}`"
            )

        body = _strip_optional_leading_stage2_heading(llm_response.text)
        return "\n".join(header_lines) + "\n\n" + body + "\n"

    def append_stage2(
        self,
        evidence: CaseEvidenceBundle,
        llm_response: Stage2LLMResponse,
        *,
        regenerate_stage2: bool = False,
        generated_at: str | None = None,
        assets_inspected: Sequence[str] | None = None,
        assets_metadata_inspected: Sequence[str] | None = None,
        assets_visually_inspected: Sequence[str] | None = None,
        dataset_dir: Path | str | None = None,
    ) -> Stage2AppendResult:
        """Validate Stage 1 & Stage 2 and atomically append (or replace) Stage 2 preserving Stage 1."""
        path = self.target_path(evidence.case.case_id)
        stage1_prefix, existing_stage2 = validate_stage1_context_file(
            path,
            expected_case_id=evidence.case.case_id,
            expected_as_of=evidence.case.as_of,
            valid_source_ids=evidence.valid_source_ids,
        )

        if existing_stage2 is not None and not regenerate_stage2:
            existing_result = self.inspect_existing_stage2(evidence)
            assert existing_result is not None
            return existing_result

        effective_dataset_dir = (
            dataset_dir if dataset_dir is not None else self.dataset_dir
        )

        # Validate Stage 2 output BEFORE touching disk.
        validation = self.validator.validate(
            llm_response.text,
            evidence,
            tool_call_trace=llm_response.tool_call_trace,
            dataset_dir=effective_dataset_dir,
        )

        effective_stage1 = (
            stage1_prefix if stage1_prefix.endswith("\n") else stage1_prefix + "\n"
        )
        stage1_sha_before = _sha256_text(effective_stage1)

        trace_meta, trace_visual = summarize_asset_inspections(
            llm_response.tool_call_trace
        )
        if assets_metadata_inspected is not None:
            effective_meta = tuple(
                sorted(set(assets_metadata_inspected), key=natural_sort_key)
            )
        elif trace_meta or trace_visual:
            effective_meta = trace_meta
        elif assets_inspected is not None:
            effective_meta = tuple(sorted(set(assets_inspected), key=natural_sort_key))
        else:
            effective_meta = ()

        if assets_visually_inspected is not None:
            effective_visual = tuple(
                sorted(set(assets_visually_inspected), key=natural_sort_key)
            )
        else:
            effective_visual = trace_visual

        if assets_inspected is None:
            collected_assets: set[str] = set(effective_meta) | set(effective_visual)
            for entry in llm_response.tool_call_trace:
                collected_assets.update(entry.assets_inspected)
            effective_assets: tuple[str, ...] = tuple(
                sorted(collected_assets, key=natural_sort_key)
            )
        else:
            effective_assets = tuple(sorted(set(assets_inspected), key=natural_sort_key))

        timestamp = generated_at if generated_at is not None else _utc_now_iso()
        stage2_block = self.render_stage2_block(
            evidence,
            llm_response,
            generated_at=timestamp,
            assets_inspected=effective_assets,
            assets_metadata_inspected=effective_meta,
            assets_visually_inspected=effective_visual,
        )
        combined = effective_stage1 + "\n" + stage2_block

        # Pre-replace in-memory integrity check: verify Stage 1 prefix SHA-256 BEFORE touching disk.
        preview_stage1, preview_stage2 = split_stage1_and_stage2(combined)
        preview_stage1_sha = _sha256_text(preview_stage1)
        if preview_stage1_sha != stage1_sha_before or preview_stage2 is None:
            raise Stage2ContextWriteError(
                f"Pre-write Stage 1 preservation check failed for '{path}': "
                f"before={stage1_sha_before}, preview={preview_stage1_sha}."
            )

        tmp_path: Path | None = None
        try:
            with tempfile.NamedTemporaryFile(
                mode="w",
                encoding="utf-8",
                newline="\n",
                dir=path.parent,
                prefix=f".{evidence.case.case_id}.",
                suffix=".stage2.tmp",
                delete=False,
            ) as tmp_file:
                tmp_path = Path(tmp_file.name)
                tmp_file.write(combined)
                tmp_file.flush()
                os.fsync(tmp_file.fileno())
            os.replace(tmp_path, path)
            tmp_path = None
        except OSError as exc:
            raise Stage2ContextWriteError(
                f"Failed to atomically append Stage 2 to '{path}': {exc}"
            ) from exc
        finally:
            if tmp_path is not None and tmp_path.exists():
                tmp_path.unlink(missing_ok=True)

        # Post-write integrity verification (defense-in-depth): confirm Stage 1 prefix SHA-256 is identical.
        persisted_stage1, persisted_stage2 = validate_stage1_context_file(
            path,
            expected_case_id=evidence.case.case_id,
            expected_as_of=evidence.case.as_of,
            valid_source_ids=evidence.valid_source_ids,
        )
        stage1_sha_after = _sha256_text(persisted_stage1)
        if stage1_sha_after != stage1_sha_before or persisted_stage2 is None:
            raise Stage2ContextWriteError(
                f"Stage 1 preservation check failed after writing '{path}': "
                f"before={stage1_sha_before}, after={stage1_sha_after}."
            )

        return Stage2AppendResult(
            case_id=evidence.case.case_id,
            campaign_id=evidence.campaign_id,
            output_path=path,
            already_present=False,
            replaced_existing_stage2=existing_stage2 is not None,
            cited_source_ids=validation.cited_source_ids,
            generated_at=timestamp,
            stage1_sha256_before=stage1_sha_before,
            stage1_sha256_after=stage1_sha_after,
        )


__all__ = [
    "summarize_asset_inspections",
    "is_ab_test_group_valid_controlled",
    "has_valid_direct_ab_test",
    "split_stage1_and_stage2",
    "validate_stage1_context_file",
    "Stage2ContextValidator",
    "Stage2ContextAppender",
]
