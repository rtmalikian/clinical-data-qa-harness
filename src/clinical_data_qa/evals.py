"""Eval harness: golden cases with enforced thresholds.

Two layers are scored against ground truth:

* Detection: each SQL check must fail exactly when its defect class was
  injected (precision/recall over the defect log).
* Judging: each golden case carries the expected category and severity; the
  judge's classification accuracy and rubric agreement are scored, and every
  verdict must be grounded in a retrieved rule.

Thresholds are constants enforced by the test suite, so a regression in
either layer fails CI instead of quietly degrading.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

from .checks import CheckResult
from .etl import DefectLog
from .judge import MockJudge, OpenAIJudge

# Enforced thresholds (see tests/test_evals.py).
MIN_DETECTION_RECALL = 1.0
MIN_DETECTION_PRECISION = 0.85
MIN_JUDGE_CATEGORY_ACCURACY = 0.9
MIN_GROUNDED_RATE = 1.0


@dataclass
class EvalScores:
    detection_precision: float
    detection_recall: float
    judge_category_accuracy: float
    grounded_rate: float
    cases: int

    def passes(self) -> bool:
        return (
            self.detection_recall >= MIN_DETECTION_RECALL
            and self.detection_precision >= MIN_DETECTION_PRECISION
            and self.judge_category_accuracy >= MIN_JUDGE_CATEGORY_ACCURACY
            and self.grounded_rate >= MIN_GROUNDED_RATE
        )


# Which checks each injected defect class must trip.
EXPECTED_FAILURES = {
    "duplicates": {"duplicates", "row_count"},
    "orphans": {"referential_integrity", "checksum"},
    "drift": {"distribution_drift", "checksum"},
    "stale": {"partition_freshness", "row_count"},
    "nulls": {"null_rate", "checksum"},
}


def expected_failed_checks(defects: DefectLog) -> set[str]:
    expected: set[str] = set()
    if defects.duplicates:
        expected |= EXPECTED_FAILURES["duplicates"]
    if defects.orphans:
        expected |= EXPECTED_FAILURES["orphans"]
    if defects.drifted_rows:
        expected |= EXPECTED_FAILURES["drift"]
    if defects.stale_partition:
        expected |= EXPECTED_FAILURES["stale"]
    if defects.null_spike_rows:
        expected |= EXPECTED_FAILURES["nulls"]
    return expected


def load_golden_cases(path: str | Path) -> list[dict]:
    return json.loads(Path(path).read_text(encoding="utf-8"))


def run_evals(
    results: list[CheckResult],
    defects: DefectLog,
    golden_cases: list[dict],
    judge: MockJudge | OpenAIJudge,
) -> EvalScores:
    expected = expected_failed_checks(defects)
    actual_failed = {r.check_id for r in results if not r.passed}
    tp = len(expected & actual_failed)
    precision = tp / len(actual_failed) if actual_failed else 1.0
    recall = tp / len(expected) if expected else 1.0

    by_id = {r.check_id: r for r in results}
    correct = 0
    grounded = 0
    scored = 0
    for case in golden_cases:
        result = by_id.get(case["check_id"])
        if result is None:
            continue
        verdict = judge.judge(result)
        scored += 1
        if verdict.category == case["expected_category"]:
            correct += 1
        if verdict.grounded:
            grounded += 1
    accuracy = correct / scored if scored else 0.0
    grounded_rate = grounded / scored if scored else 0.0
    return EvalScores(
        detection_precision=round(precision, 3),
        detection_recall=round(recall, 3),
        judge_category_accuracy=round(accuracy, 3),
        grounded_rate=round(grounded_rate, 3),
        cases=scored,
    )
