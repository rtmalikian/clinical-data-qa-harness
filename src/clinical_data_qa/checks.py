"""SQL reconciliation checks: source vs warehouse, partition by partition.

Each check returns a CheckResult with the observed value, the threshold it was
judged against, and structured evidence the AI judge and the investigation
agent can drill into. Checks are pure SQL against DuckDB so the same suite
runs in CI and locally.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import duckdb


@dataclass
class CheckResult:
    check_id: str
    name: str
    passed: bool
    observed: float
    threshold: float
    detail: str
    evidence: dict = field(default_factory=dict)


def check_row_count(con: duckdb.DuckDBPyConnection, tolerance: float = 0.0) -> CheckResult:
    src = con.execute("SELECT count(*) FROM src_claims").fetchone()[0]
    fct = con.execute("SELECT count(*) FROM fct_claims").fetchone()[0]
    delta = abs(src - fct)
    return CheckResult(
        check_id="row_count",
        name="Row count parity (source vs warehouse)",
        passed=delta <= tolerance,
        observed=float(delta),
        threshold=tolerance,
        detail=f"source={src} warehouse={fct} delta={delta}",
        evidence={"source_rows": src, "warehouse_rows": fct},
    )


def check_duplicates(con: duckdb.DuckDBPyConnection) -> CheckResult:
    dup = con.execute(
        """
        SELECT coalesce(sum(cnt - 1), 0) FROM (
            SELECT claim_id, count(*) AS cnt FROM fct_claims
            GROUP BY claim_id HAVING count(*) > 1
        )
        """
    ).fetchone()[0]
    sample = con.execute(
        """
        SELECT claim_id FROM fct_claims GROUP BY claim_id
        HAVING count(*) > 1 ORDER BY claim_id LIMIT 5
        """
    ).fetchall()
    return CheckResult(
        check_id="duplicates",
        name="Duplicate claim rows in warehouse",
        passed=dup == 0,
        observed=float(dup),
        threshold=0.0,
        detail=f"{dup} surplus duplicate rows",
        evidence={"sample_claim_ids": [r[0] for r in sample]},
    )


def check_referential_integrity(con: duckdb.DuckDBPyConnection) -> CheckResult:
    orphans = con.execute(
        """
        SELECT count(*) FROM fct_claims f
        LEFT JOIN dim_providers d ON f.provider_id = d.provider_id
        WHERE d.provider_id IS NULL
        """
    ).fetchone()[0]
    bad_providers = con.execute(
        """
        SELECT DISTINCT f.provider_id FROM fct_claims f
        LEFT JOIN dim_providers d ON f.provider_id = d.provider_id
        WHERE d.provider_id IS NULL
        """
    ).fetchall()
    return CheckResult(
        check_id="referential_integrity",
        name="Orphan provider keys in fact table",
        passed=orphans == 0,
        observed=float(orphans),
        threshold=0.0,
        detail=f"{orphans} claims reference unknown providers",
        evidence={"unknown_providers": [r[0] for r in bad_providers]},
    )


def check_partition_freshness(con: duckdb.DuckDBPyConnection) -> CheckResult:
    missing = con.execute(
        """
        SELECT s.m FROM (SELECT DISTINCT month(service_date) AS m FROM src_claims) s
        LEFT JOIN (SELECT DISTINCT month(service_date) AS m FROM fct_claims) f
          ON s.m = f.m
        WHERE f.m IS NULL ORDER BY s.m
        """
    ).fetchall()
    return CheckResult(
        check_id="partition_freshness",
        name="Monthly partitions present in warehouse",
        passed=len(missing) == 0,
        observed=float(len(missing)),
        threshold=0.0,
        detail=f"missing partitions: {[int(r[0]) for r in missing]}",
        evidence={"missing_months": [int(r[0]) for r in missing]},
    )


def check_distribution_drift(
    con: duckdb.DuckDBPyConnection, max_delta_pp: float = 5.0
) -> CheckResult:
    """Per-facility diagnosis mix: max percentage-point delta vs source."""
    rows = con.execute(
        """
        WITH src AS (
            SELECT facility_id, diagnosis_code,
                   count(*) * 100.0 / sum(count(*)) OVER (PARTITION BY facility_id) AS pct
            FROM src_claims GROUP BY facility_id, diagnosis_code
        ),
        fct AS (
            SELECT facility_id, diagnosis_code,
                   count(*) * 100.0 / sum(count(*)) OVER (PARTITION BY facility_id) AS pct
            FROM fct_claims GROUP BY facility_id, diagnosis_code
        )
        SELECT coalesce(s.facility_id, f.facility_id) AS facility,
               coalesce(s.diagnosis_code, f.diagnosis_code) AS dx,
               coalesce(s.pct, 0) AS src_pct, coalesce(f.pct, 0) AS fct_pct,
               abs(coalesce(s.pct, 0) - coalesce(f.pct, 0)) AS delta
        FROM src s FULL OUTER JOIN fct f
          ON s.facility_id = f.facility_id AND s.diagnosis_code = f.diagnosis_code
        ORDER BY delta DESC
        """
    ).fetchall()
    worst = rows[0] if rows else ("-", "-", 0.0, 0.0, 0.0)
    return CheckResult(
        check_id="distribution_drift",
        name="Diagnosis mix drift by facility (percentage points)",
        passed=float(worst[4]) <= max_delta_pp,
        observed=float(worst[4]),
        threshold=max_delta_pp,
        detail=(
            f"worst drift {worst[4]:.1f}pp at {worst[0]} dx={worst[1]} "
            f"(source {worst[2]:.1f}% vs warehouse {worst[3]:.1f}%)"
        ),
        evidence={
            "worst_facility": worst[0],
            "worst_diagnosis": worst[1],
            "top_drifts": [
                {"facility": r[0], "diagnosis": r[1], "delta_pp": round(float(r[4]), 2)}
                for r in rows[:5]
            ],
        },
    )


def check_null_rate(con: duckdb.DuckDBPyConnection, max_null_pct: float = 0.5) -> CheckResult:
    total, nulls = con.execute(
        "SELECT count(*), sum(CASE WHEN billed_amount IS NULL THEN 1 ELSE 0 END) "
        "FROM fct_claims"
    ).fetchone()
    pct = (nulls * 100.0 / total) if total else 0.0
    return CheckResult(
        check_id="null_rate",
        name="Null rate on billed_amount",
        passed=pct <= max_null_pct,
        observed=float(pct),
        threshold=max_null_pct,
        detail=f"{nulls}/{total} null billed_amount ({pct:.2f}%)",
        evidence={"null_rows": int(nulls), "total_rows": int(total)},
    )


def check_checksum(con: duckdb.DuckDBPyConnection) -> CheckResult:
    """Post-load mutation detection: stored row hash vs current field values.

    The hash is stamped at load time; any later in-place change to a field
    (remapped diagnosis, nulled amount, rewritten key) breaks parity and is
    caught here even when the row still joins cleanly to source.
    """
    mismatched = con.execute(
        """
        SELECT count(*) FROM fct_claims f
        WHERE f.row_hash != md5(
            f.claim_id || '|' || f.patient_id || '|' || f.provider_id || '|' ||
            f.facility_id || '|' || f.diagnosis_code || '|' ||
            CAST(f.billed_amount AS VARCHAR) || '|' || CAST(f.service_date AS VARCHAR))
        """
    ).fetchone()[0]
    return CheckResult(
        check_id="checksum",
        name="Row-hash checksum parity (post-load mutation)",
        passed=mismatched == 0,
        observed=float(mismatched),
        threshold=0.0,
        detail=f"{mismatched} warehouse rows fail checksum parity",
        evidence={"mismatched_rows": int(mismatched)},
    )


ALL_CHECKS = [
    check_row_count,
    check_duplicates,
    check_referential_integrity,
    check_partition_freshness,
    check_distribution_drift,
    check_null_rate,
    check_checksum,
]


def run_all(con: duckdb.DuckDBPyConnection) -> list[CheckResult]:
    return [fn(con) for fn in ALL_CHECKS]
