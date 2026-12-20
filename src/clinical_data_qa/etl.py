"""Synthetic healthcare ETL: source claims/encounters -> warehouse tables.

The pipeline deliberately injects a small, labelled set of defects (duplicate
rows, orphan foreign keys, distribution drift, stale partitions, null spikes)
so the reconciliation layer and the eval harness have ground truth to score
against. All data is synthetic; no PHI is generated.
"""

from __future__ import annotations

import hashlib
import random
from dataclasses import dataclass, field

import duckdb

DIAGNOSES = ["E11.9", "I10", "J45.909", "M54.5", "F41.1", "Z00.00", "K21.9", "N39.0"]
FACILITIES = ["FAC-01", "FAC-02", "FAC-03", "FAC-04"]
PROVIDERS = [f"PRV-{i:02d}" for i in range(1, 13)]


@dataclass
class DefectLog:
    """Ground-truth record of injected defects, used by the eval harness."""

    duplicates: int = 0
    orphans: int = 0
    drifted_rows: int = 0
    stale_partition: str | None = None
    null_spike_rows: int = 0
    notes: list[str] = field(default_factory=list)


def _row_hash(values: tuple) -> str:
    return hashlib.md5("|".join(str(v) for v in values).encode()).hexdigest()


def generate_source(n_claims: int = 2000, seed: int = 42) -> list[tuple]:
    """Generate clean source claim rows (the system of record)."""
    rng = random.Random(seed)
    rows = []
    for i in range(1, n_claims + 1):
        month = rng.randint(1, 6)
        day = rng.randint(1, 28)
        rows.append(
            (
                f"CLM-{i:06d}",
                f"PAT-{rng.randint(1, 400):04d}",
                rng.choice(PROVIDERS),
                rng.choice(FACILITIES),
                rng.choice(DIAGNOSES),
                round(rng.uniform(40, 2400), 2),
                f"2026-{month:02d}-{day:02d}",
            )
        )
    return rows


def load_warehouse(
    con: duckdb.DuckDBPyConnection,
    source_rows: list[tuple],
    inject_defects: bool = True,
    seed: int = 7,
) -> DefectLog:
    """Load source rows into warehouse tables, injecting labelled defects."""
    rng = random.Random(seed)
    defects = DefectLog()

    con.execute(
        """
        CREATE OR REPLACE TABLE src_claims (
            claim_id VARCHAR, patient_id VARCHAR, provider_id VARCHAR,
            facility_id VARCHAR, diagnosis_code VARCHAR,
            billed_amount DOUBLE, service_date DATE
        )
        """
    )
    con.executemany("INSERT INTO src_claims VALUES (?, ?, ?, ?, ?, ?, ?)", source_rows)

    con.execute(
        """
        CREATE OR REPLACE TABLE dim_providers (
            provider_id VARCHAR PRIMARY KEY, facility_id VARCHAR
        )
        """
    )
    con.executemany(
        "INSERT INTO dim_providers VALUES (?, ?)",
        [(p, FACILITIES[i % len(FACILITIES)]) for i, p in enumerate(PROVIDERS)],
    )

    # Warehouse fact table: copy of source, then defects applied in place.
    con.execute("CREATE OR REPLACE TABLE fct_claims AS SELECT * FROM src_claims")
    con.execute("ALTER TABLE fct_claims ADD COLUMN row_hash VARCHAR")
    con.execute(
        """
        UPDATE fct_claims SET row_hash = md5(
            claim_id || '|' || patient_id || '|' || provider_id || '|' ||
            facility_id || '|' || diagnosis_code || '|' ||
            CAST(billed_amount AS VARCHAR) || '|' || CAST(service_date AS VARCHAR))
        """
    )

    if inject_defects:
        # Defect targets exclude June claims so the stale-partition drop
        # below cannot erase other defects' evidence.
        pool = [r[0] for r in source_rows if not r[6].startswith("2026-06")]

        # 1. Duplicate rows (same claim loaded twice by a retried batch).
        dup_ids = rng.sample(pool, 12)
        for cid in dup_ids:
            con.execute(
                "INSERT INTO fct_claims SELECT * FROM fct_claims WHERE claim_id = ? LIMIT 1",
                [cid],
            )
        defects.duplicates = len(dup_ids)
        defects.notes.append(f"duplicated {len(dup_ids)} claims")

        # 2. Orphan foreign keys (provider retired from dim but claims remain).
        orphan_ids = rng.sample(pool, 9)
        for cid in orphan_ids:
            con.execute(
                "UPDATE fct_claims SET provider_id = 'PRV-99' WHERE claim_id = ?", [cid]
            )
        defects.orphans = len(orphan_ids)
        defects.notes.append(f"orphaned {len(orphan_ids)} claims to PRV-99")

        # 3. Distribution drift: one facility's diagnoses silently remapped.
        drifted = con.execute(
            "SELECT count(*) FROM fct_claims WHERE facility_id = 'FAC-03' "
            "AND diagnosis_code = 'E11.9'"
        ).fetchone()[0]
        con.execute(
            "UPDATE fct_claims SET diagnosis_code = 'Z00.00' "
            "WHERE facility_id = 'FAC-03' AND diagnosis_code = 'E11.9'"
        )
        defects.drifted_rows = int(drifted)
        defects.notes.append(f"remapped {drifted} E11.9 rows at FAC-03 to Z00.00")

        # 4. Stale partition: June claims never landed.
        stale = con.execute(
            "SELECT count(*) FROM fct_claims WHERE month(service_date) = 6"
        ).fetchone()[0]
        con.execute("DELETE FROM fct_claims WHERE month(service_date) = 6")
        defects.stale_partition = "2026-06"
        defects.notes.append(f"dropped {stale} June claims (stale partition)")

        # 5. Null spike: billed_amount nulls from a broken upstream feed.
        null_ids = rng.sample(pool, 15)
        for cid in null_ids:
            con.execute(
                "UPDATE fct_claims SET billed_amount = NULL WHERE claim_id = ?", [cid]
            )
        defects.null_spike_rows = len(null_ids)
        defects.notes.append(f"nulled billed_amount on {len(null_ids)} claims")

    return defects


def open_warehouse(path: str = ":memory:") -> duckdb.DuckDBPyConnection:
    return duckdb.connect(path)
