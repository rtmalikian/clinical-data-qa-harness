"""Investigation agent: a bounded tool-use loop over reconciliation anomalies.

For each failed check the agent plans a drill-down, calls SQL tools against
the warehouse, re-judges with the new evidence, and either closes the
anomaly (verdict clears the rubric + confidence thresholds) or escalates it
to the human review queue. The loop is capped, every step is recorded, and
the agent never mutates warehouse data: tools are read-only queries.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import duckdb

from .checks import CheckResult
from .judge import MockJudge, OpenAIJudge, Verdict

MAX_STEPS = 4


@dataclass
class Investigation:
    check_id: str
    steps: list[dict] = field(default_factory=list)
    verdict: Verdict | None = None
    disposition: str = "escalated"  # closed | escalated


def _tool_drill_duplicates(con: duckdb.DuckDBPyConnection) -> dict:
    rows = con.execute(
        """
        SELECT claim_id, count(*) AS copies FROM fct_claims
        GROUP BY claim_id HAVING count(*) > 1 ORDER BY copies DESC, claim_id LIMIT 10
        """
    ).fetchall()
    return {"duplicated_claims": [{"claim_id": r[0], "copies": int(r[1])} for r in rows]}


def _tool_drill_orphans(con: duckdb.DuckDBPyConnection) -> dict:
    rows = con.execute(
        """
        SELECT f.provider_id, count(*) AS claims FROM fct_claims f
        LEFT JOIN dim_providers d ON f.provider_id = d.provider_id
        WHERE d.provider_id IS NULL GROUP BY f.provider_id
        """
    ).fetchall()
    return {"orphan_providers": [{"provider_id": r[0], "claims": int(r[1])} for r in rows]}


def _tool_drill_drift(con: duckdb.DuckDBPyConnection) -> dict:
    rows = con.execute(
        """
        SELECT facility_id, diagnosis_code, count(*) AS n FROM fct_claims
        GROUP BY facility_id, diagnosis_code ORDER BY facility_id, n DESC
        """
    ).fetchall()
    top: dict[str, list] = {}
    for fac, dx, n in rows:
        top.setdefault(fac, []).append({"diagnosis": dx, "rows": int(n)})
    return {"warehouse_mix": {k: v[:3] for k, v in top.items()}}


def _tool_drill_partitions(con: duckdb.DuckDBPyConnection) -> dict:
    rows = con.execute(
        """
        SELECT month(service_date) AS m,
               (SELECT count(*) FROM src_claims s WHERE month(s.service_date) = m) AS src,
               (SELECT count(*) FROM fct_claims f WHERE month(f.service_date) = m) AS fct
        FROM (SELECT DISTINCT month(service_date) AS m FROM src_claims)
        ORDER BY m
        """
    ).fetchall()
    return {
        "partitions": [
            {"month": int(r[0]), "source_rows": int(r[1]), "warehouse_rows": int(r[2])}
            for r in rows
        ]
    }


def _tool_drill_nulls(con: duckdb.DuckDBPyConnection) -> dict:
    rows = con.execute(
        """
        SELECT facility_id, count(*) AS nulls FROM fct_claims
        WHERE billed_amount IS NULL GROUP BY facility_id ORDER BY nulls DESC
        """
    ).fetchall()
    return {"nulls_by_facility": [{"facility": r[0], "nulls": int(r[1])} for r in rows]}


TOOLS = {
    "duplicates": _tool_drill_duplicates,
    "referential_integrity": _tool_drill_orphans,
    "distribution_drift": _tool_drill_drift,
    "partition_freshness": _tool_drill_partitions,
    "null_rate": _tool_drill_nulls,
    "row_count": _tool_drill_partitions,
    "checksum": _tool_drill_duplicates,
}


class InvestigationAgent:
    def __init__(self, judge: MockJudge | OpenAIJudge, max_steps: int = MAX_STEPS):
        self.judge = judge
        self.max_steps = max_steps

    def investigate(
        self, con: duckdb.DuckDBPyConnection, result: CheckResult
    ) -> Investigation:
        inv = Investigation(check_id=result.check_id)
        current = result
        for step in range(1, self.max_steps + 1):
            verdict = self.judge.judge(current)
            inv.verdict = verdict
            inv.steps.append(
                {
                    "step": step,
                    "action": "judge",
                    "rubric_mean": round(verdict.rubric_mean, 2),
                    "confidence": verdict.confidence,
                    "grounded": verdict.grounded,
                }
            )
            if verdict.auto_close:
                inv.disposition = "closed"
                return inv
            tool = TOOLS.get(current.check_id)
            if tool is None:
                break
            evidence = tool(con)
            inv.steps.append(
                {"step": step, "action": f"tool:{tool.__name__}", "evidence": evidence}
            )
            # Self-check: enrich the check detail with tool evidence and re-judge.
            current = CheckResult(
                check_id=current.check_id,
                name=current.name,
                passed=current.passed,
                observed=current.observed,
                threshold=current.threshold,
                detail=f"{current.detail} | drill-down: {evidence}",
                evidence={**current.evidence, **evidence},
            )
        inv.disposition = "escalated"
        return inv
