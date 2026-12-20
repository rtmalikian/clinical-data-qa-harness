"""Structured run reports: the observability layer.

Every harness run emits one JSON report carrying check outcomes, verdicts
(with backend, latency, and token counts), agent steps, dispositions, and
eval scores. The dashboard and the Playwright suite read this artifact, and
it doubles as the audit trail for what the AI layer decided and why.
"""

from __future__ import annotations

import hashlib
import json
import time
from pathlib import Path

from .agent import Investigation
from .checks import CheckResult
from .evals import EvalScores


def build_report(
    results: list[CheckResult],
    investigations: list[Investigation],
    scores: EvalScores | None = None,
) -> dict:
    inv_by_id = {inv.check_id: inv for inv in investigations}
    checks = []
    for r in results:
        inv = inv_by_id.get(r.check_id)
        verdict = inv.verdict if inv else None
        checks.append(
            {
                "check_id": r.check_id,
                "name": r.name,
                "passed": r.passed,
                "observed": r.observed,
                "threshold": r.threshold,
                "detail": r.detail,
                "evidence": r.evidence,
                "disposition": inv.disposition if inv else "not_investigated",
                "agent_steps": inv.steps if inv else [],
                "verdict": None
                if verdict is None
                else {
                    "category": verdict.category,
                    "severity": verdict.severity,
                    "confidence": verdict.confidence,
                    "rubric": verdict.rubric,
                    "rubric_mean": round(verdict.rubric_mean, 2),
                    "cited_rules": verdict.cited_rules,
                    "grounded": verdict.grounded,
                    "backend": verdict.backend,
                    "latency_ms": round(verdict.latency_ms, 1),
                    "tokens": verdict.tokens,
                    "rationale": verdict.rationale,
                    "rationale_sha256": hashlib.sha256(
                        verdict.rationale.encode()
                    ).hexdigest(),
                },
            }
        )
    failed = [c for c in checks if not c["passed"]]
    return {
        "generated_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "summary": {
            "checks_total": len(checks),
            "checks_failed": len(failed),
            "auto_closed": sum(1 for c in failed if c["disposition"] == "closed"),
            "escalated": sum(1 for c in failed if c["disposition"] == "escalated"),
        },
        "checks": checks,
        "evals": None
        if scores is None
        else {
            "detection_precision": scores.detection_precision,
            "detection_recall": scores.detection_recall,
            "judge_category_accuracy": scores.judge_category_accuracy,
            "grounded_rate": scores.grounded_rate,
            "golden_cases": scores.cases,
            "passes": scores.passes(),
        },
    }


def write_report(report: dict, path: str | Path) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    return path
