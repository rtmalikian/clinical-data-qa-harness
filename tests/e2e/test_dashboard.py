"""Playwright end-to-end tests for the results dashboard.

These tests boot the real dashboard server over a real harness run and drive
it with Chromium. If no browser is available in the environment they skip
with a clear reason; the SQL/AI core suite (tests/test_*.py) has no browser
dependency and always runs. Set CDQA_CHROMIUM to a Chromium executable path
to use a specific build.
"""

import os
import sys
import threading
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))

from clinical_data_qa.cli import run_harness  # noqa: E402
from clinical_data_qa.dashboard import serve  # noqa: E402

playwright = pytest.importorskip("playwright.sync_api")


@pytest.fixture(scope="module")
def dashboard_url(tmp_path_factory):
    out = tmp_path_factory.mktemp("harness")
    run_harness(out, inject_defects=True)
    server = serve(out / "report.json", port=0, queue_path=out / "review_queue.jsonl")
    port = server.server_address[1]
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    yield f"http://127.0.0.1:{port}"
    server.shutdown()


@pytest.fixture(scope="module")
def page(dashboard_url):
    with playwright.sync_playwright() as pw:
        launch_kwargs = {"args": ["--no-sandbox"]}
        exe = os.environ.get("CDQA_CHROMIUM")
        if exe:
            launch_kwargs["executable_path"] = exe
        try:
            browser = pw.chromium.launch(**launch_kwargs)
        except Exception as exc:  # browser build unavailable in this env
            pytest.skip(f"Chromium unavailable for Playwright e2e: {exc}")
        page = browser.new_page()
        page.goto(dashboard_url)
        yield page
        browser.close()


def test_summary_counts_render(page):
    assert page.get_by_test_id("checks-total").inner_text() == "7"
    assert int(page.get_by_test_id("checks-failed").inner_text()) >= 5


def test_every_check_row_renders_with_status(page):
    rows = page.get_by_test_id("check-row")
    assert rows.count() == 7
    assert page.get_by_test_id("status-duplicates").inner_text() == "FAIL"
    assert page.get_by_test_id("status-partition_freshness").inner_text() == "FAIL"


def test_eval_scores_render(page):
    assert page.get_by_test_id("eval-recall").inner_text() == "1.0"
    assert page.get_by_test_id("eval-grounded").inner_text() == "1.0"


def test_api_report_matches_dashboard(page, dashboard_url):
    response = page.request.get(f"{dashboard_url}/api/report")
    assert response.ok
    payload = response.json()
    assert payload["summary"]["checks_total"] == 7
    failed_ids = {c["check_id"] for c in payload["checks"] if not c["passed"]}
    assert "duplicates" in failed_ids
    assert "distribution_drift" in failed_ids
