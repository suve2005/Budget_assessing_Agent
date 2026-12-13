"""Read-only case selector for the populated Current Campaign Workspace SQLite DB."""

from __future__ import annotations

from contextlib import closing
from pathlib import Path
import sqlite3

from campaign_prep import (
    DEFAULT_WORKSPACE_DB_PATH,
    CaseRequest,
    connect_workspace,
)

from .models import (
    CaseNotFoundError,
    WorkspaceConflictError,
    WorkspaceNotPopulatedError,
    natural_sort_key,
)


def _row_to_case_request(row: sqlite3.Row) -> CaseRequest:
    return CaseRequest(
        case_id=str(row["case_id"]),
        campaign_id=str(row["campaign_id"]),
        question=str(row["question"]),
        as_of=str(row["as_of"]),
        decision_deadline=str(row["decision_deadline"]),
        budget_usd=float(row["budget_usd"]),
        objective=str(row["objective"]),
        success_event=str(row["success_event"]),
        outcome_value_usd=(
            float(row["outcome_value_usd"])
            if row["outcome_value_usd"] is not None
            else None
        ),
        incentive_cost_usd=(
            float(row["incentive_cost_usd"])
            if row["incentive_cost_usd"] is not None
            else None
        ),
        secondary_metric=str(row["secondary_metric"]),
        secondary_operator=str(row["secondary_operator"]),
        secondary_limit_pct=float(row["secondary_limit_pct"]),
    )


class CaseSelector:
    """Deterministically selects cases from the active workspace SQLite database."""

    def __init__(self, db_path: Path | str = DEFAULT_WORKSPACE_DB_PATH) -> None:
        self.db_path: Path = Path(db_path)

    def get_active_campaign_id(self) -> str:
        """Return the single active campaign_id in the workspace database."""
        with closing(connect_workspace(self.db_path, read_only=True)) as conn:
            rows = conn.execute(
                "SELECT campaign_id FROM campaigns ORDER BY campaign_id"
            ).fetchall()

        if not rows:
            raise WorkspaceNotPopulatedError(
                f"Workspace database '{self.db_path}' has no populated campaign."
            )
        if len(rows) > 1:
            campaign_ids = [str(row["campaign_id"]) for row in rows]
            raise WorkspaceConflictError(
                f"Workspace database '{self.db_path}' contains multiple campaigns: {campaign_ids}."
            )
        return str(rows[0]["campaign_id"])

    def list_cases(self, campaign_id: str | None = None) -> tuple[CaseRequest, ...]:
        """Return naturally sorted cases for the active or specified campaign."""
        target_campaign_id = (
            campaign_id if campaign_id is not None else self.get_active_campaign_id()
        )
        with closing(connect_workspace(self.db_path, read_only=True)) as conn:
            rows = conn.execute(
                """
                SELECT
                    case_id, campaign_id, question, as_of, decision_deadline,
                    budget_usd, objective, success_event, outcome_value_usd,
                    incentive_cost_usd, secondary_metric, secondary_operator,
                    secondary_limit_pct
                FROM cases
                WHERE campaign_id = ?
                """,
                (target_campaign_id,),
            ).fetchall()

        cases = [_row_to_case_request(row) for row in rows]
        cases.sort(key=lambda c: natural_sort_key(c.case_id))
        return tuple(cases)

    def select_first_case(self, campaign_id: str | None = None) -> CaseRequest:
        """Return the first naturally sorted case for the active or specified campaign."""
        cases = self.list_cases(campaign_id=campaign_id)
        if not cases:
            raise CaseNotFoundError(
                f"No cases found in workspace '{self.db_path}'"
                + (f" for campaign '{campaign_id}'." if campaign_id else ".")
            )
        return cases[0]

    def select_case(self, case_id: str) -> CaseRequest:
        """Return a specific CaseRequest by case_id or raise CaseNotFoundError."""
        with closing(connect_workspace(self.db_path, read_only=True)) as conn:
            row = conn.execute(
                """
                SELECT
                    case_id, campaign_id, question, as_of, decision_deadline,
                    budget_usd, objective, success_event, outcome_value_usd,
                    incentive_cost_usd, secondary_metric, secondary_operator,
                    secondary_limit_pct
                FROM cases
                WHERE case_id = ?
                """,
                (case_id,),
            ).fetchone()

        if row is None:
            raise CaseNotFoundError(
                f"Case '{case_id}' was not found in workspace '{self.db_path}'."
            )
        return _row_to_case_request(row)

    def select_next_case(self, after_case_id: str | None = None) -> CaseRequest | None:
        """Return the first case if after_case_id is None, else the next naturally sorted case."""
        cases = self.list_cases()
        if after_case_id is None:
            return cases[0] if cases else None

        for idx, case in enumerate(cases):
            if case.case_id == after_case_id:
                return cases[idx + 1] if idx + 1 < len(cases) else None

        raise CaseNotFoundError(
            f"Case '{after_case_id}' was not found in active workspace '{self.db_path}'."
        )


__all__ = ["CaseSelector"]
