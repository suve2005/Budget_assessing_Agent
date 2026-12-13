"""Deterministic initialization and validation of permanent agent foundation files."""

from __future__ import annotations

import os
from pathlib import Path
import re
import stat
import tempfile

from .models import (
    DEFAULT_CONTEXTS_DIR,
    GOAL_FILENAME,
    POLICIES_FILENAME,
    AgentFoundation,
    AgentInitializationError,
)

DEFAULT_GOAL_MARKDOWN: str = """# Agent Goal

The agent is an evidence-driven marketing budget allocation agent.

Its responsibility is to analyse marketing campaign requests and determine which advertisements deserve investment, where they should run, and how the available budget should be allocated.

For every case, it must understand the client's primary objective, secondary metric, success event, campaign requirements, eligible markets, audiences, placements, historical performance, advertisement creatives, and available experiments.

It must identify advertisements with promising evidence, assess risks and uncertainties, and ultimately support a defensible budget allocation decision.

The agent must not assume that the entire budget should be spent. Leaving budget unallocated is valid when the evidence does not justify further investment.

The agent must support its conclusions with traceable evidence.
"""

DEFAULT_POLICIES_MARKDOWN: str = """# Agent Policies

## Policy 1: Pending secondary evidence

Never fund an advertisement if its required secondary metric is unconfirmed by the case's `as_of` date. Identify pending evidence and whether the advertisement should be reconsidered after settlement.

## Policy 2: Budget priority

Allocate in strict primary-objective ranking order, subject to binding advertisement and scope caps.

A runner-up advertisement may receive funding in the same market when an advertisement-specific cap leaves eligible capacity and budget available.

Do not split budget proportionally.

## Policy 3: Rollout and proposed experiments

Only confirmed rollout evidence can support today's allocations.

Proposed A/B test spending must be treated separately. Assess whether a proposed experiment is feasible using the unallocated balance and its delivery and reporting timeline.

## Policy 4: Creative and peer comparisons

Only recommend creative changes or experiments when the request or evidence supports them.

Do not attribute improvements to one creative element when multiple variables changed.

Do not directly benchmark incomparable advertisements with different offers, audiences, or flight conditions.

## Policy 5: Stakeholder questions

Explicitly answer every stakeholder question in the request.

Use exact calculations and supporting evidence references where applicable.

Do not ignore questions about vanity metrics, ineligible scopes, boundary operators, or confounded claims.
"""

_ALNUM_RE = re.compile(r"[A-Za-z0-9]")
_HEADING_LINE_RE = re.compile(r"^#{1,6}\s+\S")
_FENCE_LINE_RE = re.compile(r"^```")
_MIN_FOUNDATION_ALNUM_CHARS: int = 40


def _has_markdown_heading(markdown: str) -> bool:
    """Return True if markdown contains at least one heading line outside code fences."""
    in_fence = False
    for line in markdown.splitlines():
        stripped = line.strip()
        if _FENCE_LINE_RE.match(stripped):
            in_fence = not in_fence
            continue
        if not in_fence and _HEADING_LINE_RE.match(line):
            return True
    return False


def _validate_foundation_markdown(
    label: str,
    content: str,
    *,
    source: str,
) -> None:
    """Validate that a GOAL or POLICIES Markdown document is substantive and structured."""
    if not isinstance(content, str):
        raise AgentInitializationError(
            f"{label} foundation content for {source} must be a string."
        )
    stripped = content.strip()
    if not stripped:
        raise AgentInitializationError(
            f"{label} foundation file is empty or whitespace-only: {source}"
        )
    alnum_count = len(_ALNUM_RE.findall(stripped))
    if alnum_count < _MIN_FOUNDATION_ALNUM_CHARS:
        raise AgentInitializationError(
            f"{label} foundation content in {source} is too short "
            f"(alphanumeric characters={alnum_count}, minimum={_MIN_FOUNDATION_ALNUM_CHARS})."
        )
    if not _has_markdown_heading(stripped):
        raise AgentInitializationError(
            f"{label} foundation content in {source} must include at least one Markdown '#' heading."
        )


class AgentInitializer:
    """Manages persistent GOAL.md and POLICIES.md agent foundation files without overwriting."""

    def __init__(self, contexts_dir: Path | str = DEFAULT_CONTEXTS_DIR) -> None:
        self.contexts_dir: Path = Path(contexts_dir)

    @property
    def goal_path(self) -> Path:
        """Return target path for GOAL.md."""
        return self.contexts_dir / GOAL_FILENAME

    @property
    def policies_path(self) -> Path:
        """Return target path for POLICIES.md."""
        return self.contexts_dir / POLICIES_FILENAME

    @staticmethod
    def default_foundation(
        contexts_dir: Path | str = DEFAULT_CONTEXTS_DIR,
    ) -> AgentFoundation:
        """Return an in-memory default AgentFoundation without performing disk I/O."""
        base_dir = Path(contexts_dir)
        return AgentFoundation(
            goal_path=base_dir / GOAL_FILENAME,
            policies_path=base_dir / POLICIES_FILENAME,
            goal_markdown=DEFAULT_GOAL_MARKDOWN,
            policies_markdown=DEFAULT_POLICIES_MARKDOWN,
            goal_created=False,
            policies_created=False,
        )

    def _ensure_contexts_dir(self) -> None:
        if os.path.lexists(self.contexts_dir) and not self.contexts_dir.is_dir():
            raise AgentInitializationError(
                f"Contexts path exists and is not a directory: {self.contexts_dir}"
            )
        try:
            self.contexts_dir.mkdir(parents=True, exist_ok=True)
        except OSError as exc:
            raise AgentInitializationError(
                f"Failed to create contexts directory '{self.contexts_dir}': {exc}"
            ) from exc

    def _write_if_missing(self, target_path: Path, default_content: str) -> bool:
        """Atomically create target_path iff no filesystem entry already exists at target_path."""
        if os.path.lexists(target_path):
            return False

        tmp_path: Path | None = None
        try:
            with tempfile.NamedTemporaryFile(
                mode="w",
                encoding="utf-8",
                newline="\n",
                dir=self.contexts_dir,
                prefix=f".{target_path.name}.",
                suffix=".tmp",
                delete=False,
            ) as tmp_file:
                tmp_path = Path(tmp_file.name)
                tmp_file.write(default_content)
                tmp_file.flush()
                os.fsync(tmp_file.fileno())

            try:
                os.link(tmp_path, target_path)
                tmp_path.unlink(missing_ok=True)
                tmp_path = None
                return True
            except FileExistsError:
                return False
            except OSError:
                if not os.path.lexists(target_path):
                    os.replace(tmp_path, target_path)
                    tmp_path = None
                    return True
                return False
        except OSError as exc:
            raise AgentInitializationError(
                f"Failed to initialize foundation file '{target_path}': {exc}"
            ) from exc
        finally:
            if tmp_path is not None and os.path.lexists(tmp_path):
                tmp_path.unlink(missing_ok=True)

    def _atomic_replace(self, target_path: Path, content: str) -> None:
        """Atomically write and replace target_path during explicit manual document updates."""
        if (
            os.path.lexists(target_path)
            and not target_path.is_symlink()
            and target_path.is_dir()
        ):
            raise AgentInitializationError(
                f"Cannot update foundation file because target path is a directory: {target_path}"
            )

        tmp_path: Path | None = None
        try:
            with tempfile.NamedTemporaryFile(
                mode="w",
                encoding="utf-8",
                newline="\n",
                dir=self.contexts_dir,
                prefix=f".{target_path.name}.",
                suffix=".tmp",
                delete=False,
            ) as tmp_file:
                tmp_path = Path(tmp_file.name)
                tmp_file.write(content)
                tmp_file.flush()
                os.fsync(tmp_file.fileno())
            os.replace(tmp_path, target_path)
            tmp_path = None
        except OSError as exc:
            raise AgentInitializationError(
                f"Failed to update foundation file '{target_path}': {exc}"
            ) from exc
        finally:
            if tmp_path is not None and os.path.lexists(tmp_path):
                tmp_path.unlink(missing_ok=True)

    def _read_and_validate_file(self, label: str, path: Path) -> str:
        if not os.path.lexists(path):
            raise AgentInitializationError(
                f"Missing required {label} foundation file: {path}"
            )
        if path.is_symlink() and not path.exists():
            raise AgentInitializationError(
                f"{label} foundation path is a broken symlink: {path}"
            )
        try:
            st = path.stat()
        except OSError as exc:
            raise AgentInitializationError(
                f"Unable to stat {label} foundation file '{path}': {exc}"
            ) from exc
        if not stat.S_ISREG(st.st_mode):
            raise AgentInitializationError(
                f"{label} foundation path is not a regular file: {path}"
            )
        try:
            content = path.read_text(encoding="utf-8")
        except (OSError, UnicodeDecodeError) as exc:
            raise AgentInitializationError(
                f"Unable to read {label} foundation file '{path}' as UTF-8: {exc}"
            ) from exc
        _validate_foundation_markdown(label, content, source=str(path))
        return content

    def initialize(self) -> AgentFoundation:
        """Create GOAL.md and POLICIES.md only if missing, never overwriting existing entries."""
        self._ensure_contexts_dir()
        goal_created = self._write_if_missing(self.goal_path, DEFAULT_GOAL_MARKDOWN)
        policies_created = self._write_if_missing(
            self.policies_path, DEFAULT_POLICIES_MARKDOWN
        )
        loaded = self.validate_and_load()
        return AgentFoundation(
            goal_path=loaded.goal_path,
            policies_path=loaded.policies_path,
            goal_markdown=loaded.goal_markdown,
            policies_markdown=loaded.policies_markdown,
            goal_created=goal_created,
            policies_created=policies_created,
        )

    def validate_and_load(self) -> AgentFoundation:
        """Validate existing GOAL.md and POLICIES.md on disk without creating or modifying files."""
        if not os.path.lexists(self.contexts_dir):
            raise AgentInitializationError(
                f"Contexts directory does not exist: {self.contexts_dir}"
            )
        if not self.contexts_dir.is_dir():
            raise AgentInitializationError(
                f"Contexts path is not a directory: {self.contexts_dir}"
            )
        goal_markdown = self._read_and_validate_file("GOAL", self.goal_path)
        policies_markdown = self._read_and_validate_file("POLICIES", self.policies_path)
        return AgentFoundation(
            goal_path=self.goal_path,
            policies_path=self.policies_path,
            goal_markdown=goal_markdown,
            policies_markdown=policies_markdown,
            goal_created=False,
            policies_created=False,
        )

    def update_documents(
        self,
        *,
        goal_markdown: str | None = None,
        policies_markdown: str | None = None,
        reset_to_defaults: bool = False,
    ) -> AgentFoundation:
        """Explicitly update GOAL.md and/or POLICIES.md atomically (never invoked automatically)."""
        if reset_to_defaults:
            if goal_markdown is not None or policies_markdown is not None:
                raise AgentInitializationError(
                    "Cannot combine reset_to_defaults=True with custom goal_markdown or policies_markdown."
                )
            next_goal: str | None = DEFAULT_GOAL_MARKDOWN
            next_policies: str | None = DEFAULT_POLICIES_MARKDOWN
        else:
            if goal_markdown is None and policies_markdown is None:
                raise AgentInitializationError(
                    "update_documents requires goal_markdown, policies_markdown, or reset_to_defaults=True."
                )
            next_goal = goal_markdown
            next_policies = policies_markdown

        if next_goal is not None:
            _validate_foundation_markdown("GOAL", next_goal, source=str(self.goal_path))
        if next_policies is not None:
            _validate_foundation_markdown(
                "POLICIES", next_policies, source=str(self.policies_path)
            )

        self._ensure_contexts_dir()
        if next_goal is not None:
            self._atomic_replace(self.goal_path, next_goal)
        if next_policies is not None:
            self._atomic_replace(self.policies_path, next_policies)

        return self.validate_and_load()


__all__ = [
    "DEFAULT_GOAL_MARKDOWN",
    "DEFAULT_POLICIES_MARKDOWN",
    "AgentInitializer",
]
