"""Stage 1+2+3 integrity checks, fence-safe Stage 4 splitting, and atomic append persistence."""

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
)
from stage2_ads.context_writer import validate_stage1_context_file
from stage3_experiments.context_writer import (
    split_stage1_stage2_stage3,
    validate_stage2_context_block,
)
from stage3_experiments.models import REQUIRED_STAGE3_SUBSECTIONS, STAGE3_HEADING
from stage4_decision.models import (
    REQUIRED_STAGE4_SUBSECTIONS,
    STAGE4_HEADING,
    Stage3ContextInvalidError,
    Stage3ContextMissingError,
    Stage4AppendResult,
    Stage4ContextWriteError,
)

_SAFE_CASE_ID_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_-]*$")
_FENCE_RE = re.compile(r"^```")
_H2_LINE_RE = re.compile(r"^##\s+(.+?)\s*$")
_H3_LINE_RE = re.compile(r"^###\s+(.+?)\s*$")
_META_CASE_ID_RE = re.compile(r"^\s*-\s+\*\*Case ID:\*\*\s+`([^`]+)`\s*$", re.MULTILINE)
_META_AS_OF_RE = re.compile(r"^\s*-\s+\*\*As-Of Cutoff:\*\*\s+`([^`]+)`\s*$", re.MULTILINE)
_META_TS_RE = re.compile(
    r"^\s*-\s+\*\*Decision Timestamp \(UTC\):\*\*\s+`([^`]+)`\s*$", re.MULTILINE
)


def _sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def _utc_now_iso() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def _validate_case_id_for_path(case_id: str) -> None:
    if not case_id or not _SAFE_CASE_ID_RE.match(case_id):
        raise Stage4ContextWriteError(
            f"Unsafe or invalid case_id for context file path: {case_id!r}"
        )
    if case_id.lower() in RESERVED_CONTEXT_STEMS:
        raise Stage4ContextWriteError(
            f"Reserved context filename stem cannot be used as case_id: {case_id!r}"
        )


def split_stage4(full_content: str) -> tuple[str, str | None]:
    """Fence-safely split a case context file into (prefix_before_stage4, stage4_block_or_None)."""
    lines = full_content.splitlines(keepends=True)
    in_fence = False
    stage4_start_idx: int | None = None

    for idx, line in enumerate(lines):
        stripped = line.strip()
        if _FENCE_RE.match(stripped):
            in_fence = not in_fence
            continue
        if in_fence:
            continue
        m = _H2_LINE_RE.match(line.rstrip("\r\n"))
        if m and m.group(1).strip() == STAGE4_HEADING:
            stage4_start_idx = idx
            break

    if stage4_start_idx is None:
        return full_content, None

    prefix = "".join(lines[:stage4_start_idx])
    stage4_block = "".join(lines[stage4_start_idx:])
    return prefix, stage4_block


def split_stages_1234(
    full_content: str,
) -> tuple[str, str | None, str | None, str | None]:
    """Fence-safely split a case context file into (stage1, stage2, stage3, stage4)."""
    prefix_123, stage4_block = split_stage4(full_content)
    stage1_block, stage2_block, stage3_block = split_stage1_stage2_stage3(prefix_123)
    return stage1_block, stage2_block, stage3_block, stage4_block


def validate_stage3_context_block(
    stage3_block: str | None,
    *,
    expected_case_id: str,
    expected_as_of: str,
) -> None:
    """Validate that an existing Stage 3 section is present and matches expected metadata."""
    if stage3_block is None or not stage3_block.strip():
        raise Stage3ContextMissingError(
            f"Stage 3 section ('## {STAGE3_HEADING}') is missing for case '{expected_case_id}'."
        )

    h2s: list[str] = []
    h3s: list[str] = []
    in_fence = False
    for line in stage3_block.splitlines():
        if _FENCE_RE.match(line.strip()):
            in_fence = not in_fence
            continue
        if in_fence:
            continue
        m2 = _H2_LINE_RE.match(line)
        if m2:
            h2s.append(m2.group(1).strip())
            continue
        m3 = _H3_LINE_RE.match(line)
        if m3:
            h3s.append(m3.group(1).strip())

    if h2s != [STAGE3_HEADING]:
        raise Stage3ContextInvalidError(
            f"Stage 3 section H2 heading invalid for '{expected_case_id}': got {h2s!r}."
        )
    if tuple(h3s) != REQUIRED_STAGE3_SUBSECTIONS:
        raise Stage3ContextInvalidError(
            f"Stage 3 section H3 subsections invalid for '{expected_case_id}': got {h3s!r}."
        )

    m_case = _META_CASE_ID_RE.search(stage3_block)
    if m_case and m_case.group(1).strip() != expected_case_id:
        raise Stage3ContextInvalidError(
            f"Stage 3 metadata Case ID mismatch: expected '{expected_case_id}', "
            f"found '{m_case.group(1).strip()}'."
        )
    m_as_of = _META_AS_OF_RE.search(stage3_block)
    if m_as_of and m_as_of.group(1).strip() != expected_as_of:
        raise Stage3ContextInvalidError(
            f"Stage 3 metadata As-Of mismatch: expected '{expected_as_of}', "
            f"found '{m_as_of.group(1).strip()}'."
        )


def _atomic_write_text(target_path: Path, content: str) -> None:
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
    except OSError as exc:
        raise Stage4ContextWriteError(
            f"Atomic write failed for '{target_path}': {exc}"
        ) from None
    finally:
        if tmp_path is not None and tmp_path.exists():
            try:
                tmp_path.unlink()
            except OSError:
                pass


class Stage4ContextAppender:
    """Atomically appends or writes Stage 4 Markdown with byte-for-byte prefix preservation."""

    def __init__(self, contexts_dir: Path | str = DEFAULT_CONTEXTS_DIR) -> None:
        self.contexts_dir: Path = Path(contexts_dir)

    def context_path(self, case_id: str) -> Path:
        _validate_case_id_for_path(case_id)
        return self.contexts_dir / f"{case_id}.md"

    def inspect_existing_stage4(
        self,
        *,
        case_id: str,
        expected_as_of: str | None = None,
    ) -> tuple[bool, str | None]:
        """Check whether a valid Stage 4 section already exists in the case context file."""
        path = self.context_path(case_id)
        if not path.is_file():
            return False, None
        content = path.read_text(encoding="utf-8")
        _, stage4_block = split_stage4(content)
        if stage4_block is None or not stage4_block.strip():
            return False, None
        h3s: list[str] = []
        in_fence = False
        for line in stage4_block.splitlines():
            if _FENCE_RE.match(line.strip()):
                in_fence = not in_fence
                continue
            if in_fence:
                continue
            m3 = _H3_LINE_RE.match(line)
            if m3:
                h3s.append(m3.group(1).strip())
        if tuple(h3s) != REQUIRED_STAGE4_SUBSECTIONS:
            return False, None
        if expected_as_of is not None:
            m_as = _META_AS_OF_RE.search(stage4_block)
            if m_as and m_as.group(1).strip() != expected_as_of:
                return False, None
        return True, stage4_block

    def append_stage4(
        self,
        *,
        case_id: str,
        campaign_id: str,
        expected_as_of: str,
        stage4_markdown: str,
        cited_source_ids: tuple[str, ...] = (),
        regenerate: bool = False,
        require_prior_stages: bool = True,
        generated_at: str | None = None,
    ) -> Stage4AppendResult:
        """Atomically persist Stage 4 Markdown, preserving Stage 1+2+3 byte-for-byte."""
        path = self.context_path(case_id)
        ts = generated_at or _utc_now_iso()
        normalized_s4 = stage4_markdown.strip() + "\n"

        if not path.is_file():
            if require_prior_stages:
                raise Stage3ContextMissingError(
                    f"Case context file not found for '{case_id}': {path}"
                )
            # Standalone fast_stage4 mode: write a clean standalone Stage 4 context file
            header = f"# Case Context: {case_id}\n\n"
            final_text = header + normalized_s4
            _atomic_write_text(path, final_text)
            prefix_hash = _sha256_text(header)
            return Stage4AppendResult(
                case_id=case_id,
                campaign_id=campaign_id,
                output_path=path,
                already_present=False,
                replaced_existing_stage4=False,
                standalone_mode=True,
                cited_source_ids=cited_source_ids,
                generated_at=ts,
                prefix_sha256_before=prefix_hash,
                prefix_sha256_after=prefix_hash,
            )

        existing_content = path.read_text(encoding="utf-8")
        prefix_123, existing_stage4 = split_stage4(existing_content)

        if existing_stage4 is not None and not regenerate:
            prefix_hash = _sha256_text(prefix_123)
            m_ts = _META_TS_RE.search(existing_stage4)
            return Stage4AppendResult(
                case_id=case_id,
                campaign_id=campaign_id,
                output_path=path,
                already_present=True,
                replaced_existing_stage4=False,
                standalone_mode=not require_prior_stages,
                cited_source_ids=cited_source_ids,
                generated_at=m_ts.group(1).strip() if m_ts else ts,
                prefix_sha256_before=prefix_hash,
                prefix_sha256_after=prefix_hash,
            )

        if require_prior_stages:
            stage1_block, stage2_block, stage3_block, _ = split_stages_1234(existing_content)
            validate_stage1_context_file(
                path,
                expected_case_id=case_id,
                expected_as_of=expected_as_of,
            )
            validate_stage2_context_block(
                stage2_block,
                expected_case_id=case_id,
                expected_as_of=expected_as_of,
            )
            validate_stage3_context_block(
                stage3_block,
                expected_case_id=case_id,
                expected_as_of=expected_as_of,
            )

        # Ensure clean separation without mutating Stage 1+2+3 prefix bytes
        prefix_before = prefix_123
        prefix_hash_before = _sha256_text(prefix_before)
        sep = "" if prefix_before.endswith("\n\n") else ("\n" if prefix_before.endswith("\n") else "\n\n")
        final_content = prefix_before + sep + normalized_s4

        _atomic_write_text(path, final_content)

        # Post-write byte-for-byte prefix verification
        written_content = path.read_text(encoding="utf-8")
        written_prefix, written_s4 = split_stage4(written_content)
        if written_s4 is None:
            raise Stage4ContextWriteError(
                f"Post-write verification failed: Stage 4 heading missing in '{path}'."
            )
        # Note: sep might have added 1-2 newlines right before ## Stage 4; verify exact prefix_before match
        if not written_prefix.startswith(prefix_before):
            raise Stage4ContextWriteError(
                f"Post-write verification failed: Stage 1+2+3 prefix altered in '{path}'."
            )
        prefix_hash_after = _sha256_text(written_prefix[: len(prefix_before)])
        if prefix_hash_after != prefix_hash_before:
            raise Stage4ContextWriteError(
                f"Post-write SHA-256 mismatch on Stage 1+2+3 prefix in '{path}'."
            )

        return Stage4AppendResult(
            case_id=case_id,
            campaign_id=campaign_id,
            output_path=path,
            already_present=False,
            replaced_existing_stage4=existing_stage4 is not None,
            standalone_mode=not require_prior_stages,
            cited_source_ids=cited_source_ids,
            generated_at=ts,
            prefix_sha256_before=prefix_hash_before,
            prefix_sha256_after=prefix_hash_after,
        )


__all__ = [
    "split_stage4",
    "split_stages_1234",
    "validate_stage3_context_block",
    "Stage4ContextAppender",
]
