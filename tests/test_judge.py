import pytest

from clinical_data_qa.checks import CheckResult
from clinical_data_qa.judge import (
    JudgeRefusal,
    MockJudge,
    validate_verdict_payload,
)


def _failed(check_id="duplicates", detail="12 surplus duplicate rows"):
    return CheckResult(
        check_id=check_id,
        name="Duplicate claim rows in warehouse",
        passed=False,
        observed=12.0,
        threshold=0.0,
        detail=detail,
        evidence={"sample_claim_ids": ["CLM-000001"]},
    )


def test_mock_judge_verdict_is_grounded_and_schema_valid():
    verdict = MockJudge().judge(_failed())
    assert verdict.grounded
    assert verdict.cited_rules
    ok, errors = validate_verdict_payload(verdict.raw)
    assert ok, errors


def test_mock_judge_classifies_each_check_family():
    judge = MockJudge()
    cases = {
        "duplicates": "load_defect",
        "referential_integrity": "dimension_defect",
        "distribution_drift": "mapping_defect",
        "null_rate": "feed_defect",
    }
    for check_id, expected in cases.items():
        verdict = judge.judge(_failed(check_id=check_id))
        assert verdict.category == expected


def test_judge_refuses_phi_like_payloads():
    with pytest.raises(JudgeRefusal):
        MockJudge().judge(_failed(detail="patient 123-45-6789 duplicated"))


def test_schema_validation_rejects_bad_payloads():
    ok, errors = validate_verdict_payload(
        {
            "category": "vibes",
            "severity": "spicy",
            "confidence": 7,
            "rubric": {},
            "cited_rules": "DQ-001",
            "rationale": "",
        }
    )
    assert not ok
    assert len(errors) >= 4


def test_auto_close_requires_grounding_and_thresholds():
    verdict = MockJudge().judge(_failed())
    assert verdict.rubric_mean >= 3.5
    assert verdict.auto_close
