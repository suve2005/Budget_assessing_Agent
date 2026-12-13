"""Deterministic verbatim campaign brief extractor for Stage 1 case context."""

from __future__ import annotations

from contextlib import closing
from pathlib import Path
import re

from campaign_prep import (
    DEFAULT_WORKSPACE_DB_PATH,
    CaseRequest,
    connect_workspace,
)

from .models import (
    BriefSectionExcerpt,
    CaseEvidenceBundle,
    ExtractedBriefContext,
    WorkspaceNotPopulatedError,
)

_BULLET_LABEL_RE = re.compile(r"^-\s+\*\*(.+?)\*\*\s*(.*)$")
_TOTAL_BUDGET_QUESTION_RE = re.compile(
    r"\b(total budget|campaign budget|overall budget|full budget|entire budget)\b",
    re.IGNORECASE,
)
_EXPERIMENT_QUESTION_RE = re.compile(
    r"\b(test|tests|testing|testable|experiment|experiments|a/b|ab[- ]test|"
    r"follow-up|controlled|arm|arms|split)\b",
    re.IGNORECASE,
)
_OPERATIONAL_DEADLINE_RE = re.compile(
    r"\b(before|after|once|using settled|earlier if|settle|settled|closes|"
    r"refresh|promotion|window|stock|expires|release|change|changes)\b",
    re.IGNORECASE,
)


class CampaignBriefProcessor:
    """Extracts only case-relevant verbatim sections and bullets from a campaign brief."""

    def __init__(self, db_path: Path | str = DEFAULT_WORKSPACE_DB_PATH) -> None:
        self.db_path: Path = Path(db_path)

    def extract_for_case(
        self,
        case: CaseRequest,
        *,
        has_visible_ab_tests: bool = False,
    ) -> ExtractedBriefContext:
        """Read the campaign brief from SQLite and return case-relevant verbatim excerpts."""
        with closing(connect_workspace(self.db_path, read_only=True)) as conn:
            row = conn.execute(
                """
                SELECT
                    campaign_id, brand_slug, title, brief_path,
                    about_section, success_criteria_section, budget_section
                FROM campaigns
                WHERE campaign_id = ?
                """,
                (case.campaign_id,),
            ).fetchone()

        if row is None:
            raise WorkspaceNotPopulatedError(
                f"Campaign '{case.campaign_id}' brief was not found in workspace '{self.db_path}'."
            )

        about_section = str(row["about_section"]).strip()
        success_criteria_section = str(row["success_criteria_section"]).strip()
        budget_section = str(row["budget_section"]).strip()

        relevant_sections: list[BriefSectionExcerpt] = []
        omitted_items: list[str] = []

        if about_section:
            relevant_sections.append(
                BriefSectionExcerpt(
                    heading="What the campaign is about",
                    content=about_section,
                    selection_reason=(
                        "Defines the campaign offer, intended audience, and core goal."
                    ),
                )
            )
        else:
            omitted_items.append(
                "What the campaign is about: omitted because section was empty in the brief."
            )

        if success_criteria_section:
            relevant_sections.append(
                BriefSectionExcerpt(
                    heading="Success criteria",
                    content=success_criteria_section,
                    selection_reason=(
                        "Defines the campaign primary metric and qualifying outcome rule."
                    ),
                )
            )
        else:
            omitted_items.append(
                "Success criteria: omitted because section was empty in the brief."
            )

        kept_budget_lines: list[str] = []
        kept_budget_reasons: list[str] = []
        question_mentions_total_budget = bool(_TOTAL_BUDGET_QUESTION_RE.search(case.question))
        question_mentions_experiment = bool(_EXPERIMENT_QUESTION_RE.search(case.question))

        for raw_line in budget_section.splitlines():
            line = raw_line.strip()
            if not line:
                continue
            match = _BULLET_LABEL_RE.match(line)
            if match is None:
                kept_budget_lines.append(line)
                kept_budget_reasons.append("Retained non-standard brief budget note verbatim.")
                continue

            label = match.group(1).strip()
            label_lower = label.lower()
            value_text = match.group(2).strip()

            if label_lower == "total budget":
                if question_mentions_total_budget:
                    kept_budget_lines.append(line)
                    kept_budget_reasons.append(
                        "Retained Total budget because the case question references campaign-wide budget."
                    )
                else:
                    omitted_items.append(
                        f"Budget / {label}: omitted because case-level budget_usd "
                        f"(${case.budget_usd:.2f}) supersedes the campaign-wide total budget "
                        f"and the case question does not reference campaign-wide budget."
                    )
            elif label_lower == "testing allowance":
                if has_visible_ab_tests or question_mentions_experiment:
                    kept_budget_lines.append(line)
                    reason_detail = (
                        "visible A/B tests exist"
                        if has_visible_ab_tests
                        else "the case question references testing/experiments"
                    )
                    kept_budget_reasons.append(
                        f"Retained Testing allowance because {reason_detail}."
                    )
                else:
                    omitted_items.append(
                        f"Budget / {label}: omitted because no visible A/B tests exist at "
                        f"as_of '{case.as_of}' and the case question does not reference "
                        f"testing or experiments."
                    )
            elif label_lower == "decision deadline":
                if _OPERATIONAL_DEADLINE_RE.search(value_text):
                    kept_budget_lines.append(line)
                    kept_budget_reasons.append(
                        "Retained Decision deadline because it states an operational timing "
                        "or settlement trigger beyond the ISO date."
                    )
                else:
                    omitted_items.append(
                        f"Budget / {label}: omitted because the brief states only a generic "
                        f"relative window superseded by exact case decision_deadline "
                        f"'{case.decision_deadline}'."
                    )
            else:
                kept_budget_lines.append(line)
                kept_budget_reasons.append(
                    f"Retained additional budget bullet '{label}' verbatim."
                )

        if kept_budget_lines:
            relevant_sections.append(
                BriefSectionExcerpt(
                    heading="Budget",
                    content="\n".join(kept_budget_lines),
                    selection_reason=" ".join(dict.fromkeys(kept_budget_reasons)),
                )
            )

        return ExtractedBriefContext(
            campaign_id=str(row["campaign_id"]),
            brand_slug=str(row["brand_slug"]),
            title=str(row["title"]),
            brief_path=str(row["brief_path"]),
            relevant_sections=tuple(relevant_sections),
            omitted_items=tuple(omitted_items),
        )

    def extract_for_evidence(self, evidence: CaseEvidenceBundle) -> ExtractedBriefContext:
        """Convenience helper that extracts brief context using a CaseEvidenceBundle."""
        return self.extract_for_case(
            evidence.case,
            has_visible_ab_tests=bool(evidence.direct_ab_tests or evidence.peer_ab_tests),
        )


__all__ = ["CampaignBriefProcessor"]
