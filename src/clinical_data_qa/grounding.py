"""Rulebook grounding: judge verdicts must cite a retrieved data-quality rule.

A small TF-IDF retriever over the harness rulebook keeps grounding fully
offline and deterministic. The judge receives the top-k rules for each
anomaly and must cite rule ids in its verdict; verdicts citing no retrieved
rule are treated as ungrounded and routed to human review instead of being
presented as fact.
"""

from __future__ import annotations

import math
import re
from collections import Counter
from dataclasses import dataclass

_TOKEN = re.compile(r"[a-z0-9]+")


def _tokens(text: str) -> list[str]:
    return _TOKEN.findall(text.lower())


@dataclass(frozen=True)
class Rule:
    rule_id: str
    title: str
    text: str


RULEBOOK: list[Rule] = [
    Rule(
        "DQ-001",
        "Row count parity",
        "Warehouse row counts must equal source row counts per load window. "
        "Any delta is a load defect until proven otherwise; duplicates and "
        "dropped partitions are the usual causes.",
    ),
    Rule(
        "DQ-002",
        "Duplicate keys",
        "Fact tables are keyed by claim_id. Surplus rows for one claim_id mean "
        "a retried batch double-loaded; deduplicate on claim_id and replay "
        "the batch idempotently.",
    ),
    Rule(
        "DQ-003",
        "Referential integrity",
        "Every provider_id in the fact table must resolve in dim_providers. "
        "Orphan keys indicate a retired or mistyped dimension member; "
        "quarantine affected claims rather than dropping them silently.",
    ),
    Rule(
        "DQ-004",
        "Partition freshness",
        "Every monthly partition present in source must be present in the "
        "warehouse. A missing partition is a stale load and blocks "
        "downstream reporting for that month.",
    ),
    Rule(
        "DQ-005",
        "Distribution drift",
        "Diagnosis mix per facility must stay within 5 percentage points of "
        "source. Larger drift suggests a code remapping or feed change and "
        "needs clinical review before the data is trusted.",
    ),
    Rule(
        "DQ-006",
        "Null-rate ceiling",
        "billed_amount null rate must stay under 0.5 percent. A null spike "
        "usually traces to an upstream feed change; amounts must never be "
        "imputed silently.",
    ),
    Rule(
        "DQ-007",
        "Checksum parity",
        "Row hashes on matched claim ids must agree between source and "
        "warehouse. A checksum mismatch means a field changed in transit; "
        "diff the row before trusting either copy.",
    ),
    Rule(
        "DQ-008",
        "Severity policy",
        "Missing partitions and referential breaks are high severity. "
        "Duplicates and checksum mismatches are medium. Drift and null "
        "spikes are medium unless they affect reporting totals, then high.",
    ),
]


class RulebookRetriever:
    """TF-IDF cosine retrieval over the rulebook (offline, deterministic)."""

    def __init__(self, rules: list[Rule] = RULEBOOK):
        self.rules = rules
        self._df: Counter = Counter()
        self._docs: list[Counter] = []
        for rule in rules:
            counts = Counter(_tokens(f"{rule.title} {rule.text}"))
            self._docs.append(counts)
            for tok in counts:
                self._df[tok] += 1
        self._n = len(rules)

    def _idf(self, tok: str) -> float:
        return math.log((self._n + 1) / (self._df.get(tok, 0) + 1)) + 1.0

    def _vector(self, counts: Counter) -> dict[str, float]:
        return {t: c * self._idf(t) for t, c in counts.items()}

    @staticmethod
    def _cosine(a: dict[str, float], b: dict[str, float]) -> float:
        dot = sum(a[t] * b.get(t, 0.0) for t in a)
        na = math.sqrt(sum(v * v for v in a.values())) or 1.0
        nb = math.sqrt(sum(v * v for v in b.values())) or 1.0
        return dot / (na * nb)

    def retrieve(self, query: str, k: int = 3) -> list[Rule]:
        qvec = self._vector(Counter(_tokens(query)))
        scored = [
            (self._cosine(qvec, self._vector(doc)), rule)
            for doc, rule in zip(self._docs, self.rules)
        ]
        scored.sort(key=lambda x: x[0], reverse=True)
        return [rule for score, rule in scored[:k] if score > 0]
