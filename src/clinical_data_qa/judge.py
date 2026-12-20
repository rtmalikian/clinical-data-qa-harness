"""LLM-as-judge triage of reconciliation anomalies.

The judge scores each failed check against a rubric, classifies the anomaly
into a validated JSON schema, and must cite retrieved rulebook rules. Two
backends implement the same contract:

* ``OpenAIJudge`` talks to any OpenAI-compatible chat endpoint (model routing
  via env vars) and validates the model's JSON before accepting it.
* ``MockJudge`` is a deterministic local fallback so CI and offline runs
  exercise the full pipeline without a key. It applies the same rubric
  thresholds and the same schema validation.

Guardrails: payloads are synthetic aggregates only (counts, rates, ids of
synthetic claims); any payload matching a PHI-like pattern is refused before
it reaches a model, and ungrounded or schema-invalid verdicts are escalated
to human review rather than trusted.
"""

from __future__ import annotations

import json
import os
import re
import time
import urllib.request
from dataclasses import dataclass, field

from .checks import CheckResult
from .grounding import Rule, RulebookRetriever

CATEGORIES = {"load_defect", "dimension_defect", "mapping_defect", "feed_defect", "unknown"}
SEVERITIES = {"low", "medium", "high"}

# Rubric: four 0-5 criteria; a verdict needs mean >= PASS_MEAN to auto-close.
RUBRIC_CRITERIA = ["evidence_strength", "rule_fit", "impact_clarity", "actionability"]
PASS_MEAN = 3.5
AUTO_CLOSE_CONFIDENCE = 0.8

_PHI_LIKE = re.compile(r"\b\d{3}-\d{2}-\d{4}\b|\bMRN[- ]?\d+\b", re.IGNORECASE)


class JudgeRefusal(Exception):
    """Raised when a payload trips a guardrail and must not reach a model."""


@dataclass
class Verdict:
    check_id: str
    category: str
    severity: str
    confidence: float
    rubric: dict[str, float]
    cited_rules: list[str]
    rationale: str
    grounded: bool
    backend: str
    latency_ms: float = 0.0
    tokens: int = 0
    raw: dict = field(default_factory=dict)

    @property
    def rubric_mean(self) -> float:
        return sum(self.rubric.values()) / max(len(self.rubric), 1)

    @property
    def auto_close(self) -> bool:
        return (
            self.grounded
            and self.rubric_mean >= PASS_MEAN
            and self.confidence >= AUTO_CLOSE_CONFIDENCE
        )


def validate_verdict_payload(payload: dict) -> tuple[bool, list[str]]:
    """Schema validation with explicit failure states (no silent coercion)."""
    errors: list[str] = []
    if payload.get("category") not in CATEGORIES:
        errors.append(f"category not in {sorted(CATEGORIES)}")
    if payload.get("severity") not in SEVERITIES:
        errors.append(f"severity not in {sorted(SEVERITIES)}")
    conf = payload.get("confidence")
    if not isinstance(conf, (int, float)) or not 0.0 <= float(conf) <= 1.0:
        errors.append("confidence must be a number in [0, 1]")
    rubric = payload.get("rubric")
    if not isinstance(rubric, dict) or set(rubric) != set(RUBRIC_CRITERIA):
        errors.append(f"rubric must carry exactly {RUBRIC_CRITERIA}")
    elif any(not isinstance(v, (int, float)) or not 0 <= float(v) <= 5 for v in rubric.values()):
        errors.append("rubric scores must be numbers in [0, 5]")
    if not isinstance(payload.get("cited_rules"), list):
        errors.append("cited_rules must be a list")
    if not str(payload.get("rationale", "")).strip():
        errors.append("rationale must be non-empty")
    return (not errors), errors


def _guard_payload(text: str) -> None:
    if _PHI_LIKE.search(text):
        raise JudgeRefusal("payload matches a PHI-like pattern; refusing to judge")


_CATEGORY_BY_CHECK = {
    "row_count": "load_defect",
    "duplicates": "load_defect",
    "referential_integrity": "dimension_defect",
    "partition_freshness": "load_defect",
    "distribution_drift": "mapping_defect",
    "null_rate": "feed_defect",
    "checksum": "load_defect",
}

_SEVERITY_BY_CHECK = {
    "row_count": "high",
    "duplicates": "medium",
    "referential_integrity": "high",
    "partition_freshness": "high",
    "distribution_drift": "medium",
    "null_rate": "medium",
    "checksum": "medium",
}


class MockJudge:
    """Deterministic rubric judge: same contract, no network, no key."""

    backend = "mock"

    def __init__(self, retriever: RulebookRetriever | None = None):
        self.retriever = retriever or RulebookRetriever()

    def judge(self, result: CheckResult) -> Verdict:
        start = time.perf_counter()
        query = f"{result.name} {result.detail}"
        _guard_payload(query)
        rules = self.retriever.retrieve(query, k=3)
        cited = [r.rule_id for r in rules]
        category = _CATEGORY_BY_CHECK.get(result.check_id, "unknown")
        severity = _SEVERITY_BY_CHECK.get(result.check_id, "medium")
        # Evidence strength scales with how far past threshold the check sits.
        over = 1.0
        if result.threshold > 0:
            over = min(result.observed / result.threshold, 4.0)
        evidence = round(min(5.0, 3.0 + 0.5 * over), 2)
        rubric = {
            "evidence_strength": evidence,
            "rule_fit": 5.0 if cited else 1.0,
            "impact_clarity": 4.0 if severity == "high" else 3.5,
            "actionability": 4.5 if category != "unknown" else 2.0,
        }
        payload = {
            "category": category,
            "severity": severity,
            "confidence": 0.9 if cited and category != "unknown" else 0.4,
            "rubric": rubric,
            "cited_rules": cited,
            "rationale": (
                f"{result.name}: {result.detail}. Classified {category} per "
                f"{', '.join(cited) if cited else 'no retrieved rule'}."
            ),
        }
        ok, errors = validate_verdict_payload(payload)
        if not ok:  # mock must satisfy its own schema; fail loudly if not
            raise RuntimeError(f"mock judge produced invalid verdict: {errors}")
        return Verdict(
            check_id=result.check_id,
            category=payload["category"],
            severity=payload["severity"],
            confidence=float(payload["confidence"]),
            rubric={k: float(v) for k, v in payload["rubric"].items()},
            cited_rules=cited,
            rationale=payload["rationale"],
            grounded=bool(cited),
            backend=self.backend,
            latency_ms=(time.perf_counter() - start) * 1000,
            tokens=0,
            raw=payload,
        )


class OpenAIJudge:
    """Judge backed by an OpenAI-compatible chat endpoint."""

    backend = "openai-compatible"

    def __init__(
        self,
        base_url: str | None = None,
        model: str | None = None,
        api_key: str | None = None,
        retriever: RulebookRetriever | None = None,
        timeout: float = 30.0,
    ):
        self.base_url = (base_url or os.environ.get("CDQA_LLM_BASE_URL", "")).rstrip("/")
        self.model = model or os.environ.get("CDQA_LLM_MODEL", "")
        self.api_key = api_key or os.environ.get("CDQA_LLM_API_KEY", "")
        self.retriever = retriever or RulebookRetriever()
        self.timeout = timeout
        if not self.base_url or not self.model:
            raise ValueError("CDQA_LLM_BASE_URL and CDQA_LLM_MODEL are required")

    def _prompt(self, result: CheckResult, rules: list[Rule]) -> str:
        rules_text = "\n".join(f"[{r.rule_id}] {r.title}: {r.text}" for r in rules)
        return (
            "You triage healthcare data-reconciliation anomalies. Reply with JSON only, "
            "matching this schema: {category, severity, confidence, rubric, cited_rules, "
            "rationale}. category in load_defect|dimension_defect|mapping_defect|"
            "feed_defect|unknown; severity in low|medium|high; confidence in [0,1]; "
            f"rubric scores 0-5 for {RUBRIC_CRITERIA}; cited_rules must list rule ids "
            "from the rules below that support your verdict.\n\n"
            f"Rules:\n{rules_text}\n\n"
            f"Failed check: {result.name}\nDetail: {result.detail}\n"
            f"Evidence: {json.dumps(result.evidence)}"
        )

    def judge(self, result: CheckResult) -> Verdict:
        start = time.perf_counter()
        rules = self.retriever.retrieve(f"{result.name} {result.detail}", k=3)
        prompt = self._prompt(result, rules)
        _guard_payload(prompt)
        body = json.dumps(
            {
                "model": self.model,
                "messages": [{"role": "user", "content": prompt}],
                "temperature": 0,
            }
        ).encode()
        req = urllib.request.Request(
            f"{self.base_url}/chat/completions",
            data=body,
            headers={
                "Content-Type": "application/json",
                "Authorization": f"Bearer {self.api_key}",
            },
        )
        with urllib.request.urlopen(req, timeout=self.timeout) as resp:
            data = json.loads(resp.read())
        content = data["choices"][0]["message"]["content"]
        payload = json.loads(content)
        ok, errors = validate_verdict_payload(payload)
        retrieved_ids = {r.rule_id for r in rules}
        cited = [c for c in payload.get("cited_rules", []) if c in retrieved_ids]
        grounded = ok and bool(cited)
        if not ok:
            # Schema-invalid model output is never trusted; escalate with the errors.
            payload = {
                "category": "unknown",
                "severity": "medium",
                "confidence": 0.0,
                "rubric": {c: 0.0 for c in RUBRIC_CRITERIA},
                "cited_rules": cited,
                "rationale": f"model output failed schema validation: {errors}",
            }
        usage = data.get("usage", {})
        return Verdict(
            check_id=result.check_id,
            category=payload["category"],
            severity=payload["severity"],
            confidence=float(payload["confidence"]),
            rubric={k: float(v) for k, v in payload["rubric"].items()},
            cited_rules=cited,
            rationale=str(payload["rationale"]),
            grounded=grounded,
            backend=self.backend,
            latency_ms=(time.perf_counter() - start) * 1000,
            tokens=int(usage.get("total_tokens", 0)),
            raw=payload,
        )


def default_judge() -> MockJudge | OpenAIJudge:
    """Route to the hosted endpoint when configured, else the local mock."""
    if os.environ.get("CDQA_LLM_BASE_URL") and os.environ.get("CDQA_LLM_MODEL"):
        return OpenAIJudge()
    return MockJudge()
