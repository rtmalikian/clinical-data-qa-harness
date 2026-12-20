"""Human-in-the-loop review queue.

Anomalies the agent cannot auto-close land in a JSONL queue. Reviewer
decisions are appended back to the same file, and confirmed decisions are
exported as golden cases so human feedback measurably changes later eval
runs instead of evaporating.
"""

from __future__ import annotations

import json
import time
from pathlib import Path

from .agent import Investigation
from .checks import CheckResult


class ReviewQueue:
    def __init__(self, path: str | Path):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)

    def enqueue(self, result: CheckResult, investigation: Investigation) -> dict:
        verdict = investigation.verdict
        entry = {
            "ts": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
            "check_id": result.check_id,
            "check_name": result.name,
            "detail": result.detail,
            "evidence": result.evidence,
            "agent_steps": investigation.steps,
            "verdict": None
            if verdict is None
            else {
                "category": verdict.category,
                "severity": verdict.severity,
                "confidence": verdict.confidence,
                "rubric_mean": round(verdict.rubric_mean, 2),
                "cited_rules": verdict.cited_rules,
                "grounded": verdict.grounded,
            },
            "decision": None,
        }
        with self.path.open("a", encoding="utf-8") as fh:
            fh.write(json.dumps(entry) + "\n")
        return entry

    def pending(self) -> list[dict]:
        if not self.path.exists():
            return []
        entries = [json.loads(line) for line in self.path.read_text().splitlines() if line]
        decided = {
            (e["check_id"], e["ts"]) for e in entries if e.get("decision")
        }
        return [
            e for e in entries if not e.get("decision") and (e["check_id"], e["ts"]) not in decided
        ]

    def decide(self, check_id: str, decision: str, reviewer: str = "human") -> dict:
        """Record a reviewer decision; returns the golden case it produces."""
        if decision not in {"confirmed_defect", "false_alarm", "accepted_risk"}:
            raise ValueError(f"unknown decision: {decision}")
        entry = {
            "ts": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
            "check_id": check_id,
            "decision": decision,
            "reviewer": reviewer,
        }
        with self.path.open("a", encoding="utf-8") as fh:
            fh.write(json.dumps(entry) + "\n")
        return {
            "check_id": check_id,
            "expected_category": None,
            "human_decision": decision,
            "source": "review_queue",
        }
