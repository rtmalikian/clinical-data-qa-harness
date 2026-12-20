"""Results dashboard: a tiny stdlib HTTP server over the run report.

The dashboard is the UI surface the Playwright suite exercises: summary
counts, per-check status badges, verdict details, and the review-queue
state. Elements carry data-testid hooks so browser tests assert on meaning,
not layout.
"""

from __future__ import annotations

import html
import json
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path


def render_html(report: dict, pending_reviews: int = 0) -> str:
    summary = report["summary"]
    rows = []
    for check in report["checks"]:
        status = "PASS" if check["passed"] else "FAIL"
        verdict = check.get("verdict") or {}
        rows.append(
            "<tr data-testid='check-row' data-check-id='{cid}'>"
            "<td>{name}</td>"
            "<td><span data-testid='status-{cid}'>{status}</span></td>"
            "<td>{detail}</td>"
            "<td>{category}</td>"
            "<td>{severity}</td>"
            "<td data-testid='disposition-{cid}'>{disposition}</td>"
            "</tr>".format(
                cid=html.escape(check["check_id"]),
                name=html.escape(check["name"]),
                status=status,
                detail=html.escape(check["detail"]),
                category=html.escape(str(verdict.get("category", "-"))),
                severity=html.escape(str(verdict.get("severity", "-"))),
                disposition=html.escape(check["disposition"]),
            )
        )
    evals = report.get("evals") or {}
    return f"""<!DOCTYPE html>
<html lang="en">
<head><meta charset="utf-8"><title>Clinical Data QA Harness</title></head>
<body>
<h1>Clinical Data QA Harness</h1>
<p data-testid="generated-at">Generated {html.escape(report["generated_at"])}</p>
<section data-testid="summary">
  <p>Checks: <span data-testid="checks-total">{summary["checks_total"]}</span></p>
  <p>Failed: <span data-testid="checks-failed">{summary["checks_failed"]}</span></p>
  <p>Auto-closed: <span data-testid="auto-closed">{summary["auto_closed"]}</span></p>
  <p>Escalated: <span data-testid="escalated">{summary["escalated"]}</span></p>
  <p>Pending human reviews: <span data-testid="pending-reviews">{pending_reviews}</span></p>
</section>
<section data-testid="evals">
  <p>Detection precision: <span data-testid="eval-precision">{evals.get("detection_precision", "-")}</span></p>
  <p>Detection recall: <span data-testid="eval-recall">{evals.get("detection_recall", "-")}</span></p>
  <p>Judge category accuracy: <span data-testid="eval-accuracy">{evals.get("judge_category_accuracy", "-")}</span></p>
  <p>Grounded rate: <span data-testid="eval-grounded">{evals.get("grounded_rate", "-")}</span></p>
</section>
<table>
<thead><tr><th>Check</th><th>Status</th><th>Detail</th><th>Category</th><th>Severity</th><th>Disposition</th></tr></thead>
<tbody>{''.join(rows)}</tbody>
</table>
</body>
</html>"""


def make_handler(report_path: Path, queue_path: Path | None = None):
    class Handler(BaseHTTPRequestHandler):
        def do_GET(self):  # noqa: N802 - stdlib handler API
            report = json.loads(report_path.read_text(encoding="utf-8"))
            pending = 0
            if queue_path and queue_path.exists():
                pending = sum(
                    1
                    for line in queue_path.read_text().splitlines()
                    if line and not json.loads(line).get("decision")
                )
            if self.path == "/api/report":
                body = json.dumps(report).encode()
                ctype = "application/json"
            else:
                body = render_html(report, pending).encode()
                ctype = "text/html; charset=utf-8"
            self.send_response(200)
            self.send_header("Content-Type", ctype)
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def log_message(self, *args):  # keep test output clean
            pass

    return Handler


def serve(report_path: str | Path, port: int = 8765, queue_path: str | Path | None = None):
    server = ThreadingHTTPServer(
        ("127.0.0.1", port),
        make_handler(Path(report_path), Path(queue_path) if queue_path else None),
    )
    return server
