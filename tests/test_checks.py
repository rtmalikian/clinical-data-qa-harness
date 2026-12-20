from clinical_data_qa.checks import run_all
from clinical_data_qa.evals import expected_failed_checks


def test_clean_warehouse_passes_everything(clean):
    con, _ = clean
    results = run_all(con)
    assert all(r.passed for r in results), [r.detail for r in results if not r.passed]


def test_defected_warehouse_fails_exactly_the_expected_checks(defected):
    con, defects = defected
    results = run_all(con)
    failed = {r.check_id for r in results if not r.passed}
    assert failed == expected_failed_checks(defects)


def test_duplicate_check_reports_surplus_count(defected):
    con, defects = defected
    by_id = {r.check_id: r for r in run_all(con)}
    assert by_id["duplicates"].observed == defects.duplicates


def test_orphan_check_names_the_unknown_provider(defected):
    con, _ = defected
    by_id = {r.check_id: r for r in run_all(con)}
    assert by_id["referential_integrity"].evidence["unknown_providers"] == ["PRV-99"]


def test_drift_check_localizes_facility_and_diagnosis(defected):
    con, _ = defected
    by_id = {r.check_id: r for r in run_all(con)}
    drift = by_id["distribution_drift"]
    assert drift.evidence["worst_facility"] == "FAC-03"
    assert drift.observed > drift.threshold
