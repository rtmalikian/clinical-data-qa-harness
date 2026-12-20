from pathlib import Path

from clinical_data_qa.checks import run_all
from clinical_data_qa.evals import (
    MIN_DETECTION_PRECISION,
    MIN_DETECTION_RECALL,
    MIN_GROUNDED_RATE,
    MIN_JUDGE_CATEGORY_ACCURACY,
    load_golden_cases,
    run_evals,
)
from clinical_data_qa.judge import MockJudge

GOLDEN = Path(__file__).resolve().parents[1] / "data" / "golden_cases.json"


def test_eval_thresholds_hold_on_defected_warehouse(defected):
    con, defects = defected
    scores = run_evals(run_all(con), defects, load_golden_cases(GOLDEN), MockJudge())
    assert scores.detection_recall >= MIN_DETECTION_RECALL
    assert scores.detection_precision >= MIN_DETECTION_PRECISION
    assert scores.judge_category_accuracy >= MIN_JUDGE_CATEGORY_ACCURACY
    assert scores.grounded_rate >= MIN_GROUNDED_RATE
    assert scores.passes()


def test_golden_cases_cover_every_check():
    cases = load_golden_cases(GOLDEN)
    assert {c["check_id"] for c in cases} == {
        "row_count",
        "duplicates",
        "referential_integrity",
        "partition_freshness",
        "distribution_drift",
        "null_rate",
        "checksum",
    }
