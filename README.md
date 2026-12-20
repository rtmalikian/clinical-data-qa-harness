# Clinical Data QA Harness

A Playwright + SQL data-reconciliation QA harness for healthcare analytics
pipelines, with an AI triage layer that judges, investigates, and escalates
reconciliation anomalies under enforced eval thresholds.

The harness seeds a synthetic claims warehouse (DuckDB standing in for a
Snowflake-style store), injects a labelled set of ETL defects, runs seven SQL
reconciliation checks source-to-target, and then puts every failure through
an AI pipeline: rulebook-grounded LLM judging, a tool-using investigation
agent, and a human review queue for anything that does not clear the bar.
A results dashboard is exercised end to end by Playwright browser tests.

All data is synthetic. No PHI is generated, stored, or sent anywhere.

## Architecture

```
                 ┌──────────────────────────────────────────────┐
 source claims   │  etl.py        synthetic ETL + labelled      │
 ───────────────►│                defect injection (ground      │
                 │                truth for evals)              │
                 └──────────────┬───────────────────────────────┘
                                ▼
                 ┌──────────────────────────────────────────────┐
                 │  checks.py     7 SQL reconciliation checks:  │
                 │                row-count parity, duplicates, │
                 │                referential integrity,        │
                 │                partition freshness,          │
                 │                distribution drift,           │
                 │                null rate, checksum parity    │
                 └──────────────┬───────────────────────────────┘
                                ▼  failed checks
                 ┌──────────────────────────────────────────────┐
                 │  grounding.py  TF-IDF retrieval over an      │
                 │                8-rule data-quality rulebook  │
                 │  judge.py      LLM-as-judge: rubric scoring, │
                 │                schema-validated JSON         │
                 │                classification, cited rules   │
                 │  agent.py      bounded tool-use loop: judge  │
                 │                → SQL drill-down → re-judge   │
                 │                → close or escalate           │
                 │  review.py     human review queue; decisions │
                 │                export as golden cases        │
                 └──────────────┬───────────────────────────────┘
                                ▼
                 ┌──────────────────────────────────────────────┐
                 │  report.py     structured JSON run report    │
                 │                (audit trail: backend,        │
                 │                latency, tokens, verdicts)    │
                 │  dashboard.py  results UI + /api/report      │
                 │  tests/e2e     Playwright browser tests      │
                 └──────────────────────────────────────────────┘
```

### How the AI layer works

- **Grounding before judging.** Each anomaly retrieves the top-3 rules from
  the data-quality rulebook (TF-IDF cosine, fully offline). The judge must
  cite retrieved rule ids; a verdict citing none is *ungrounded* and is
  escalated to human review instead of being presented as fact.
- **Structured verdicts, validated.** The judge classifies each anomaly into
  a fixed schema (category, severity, confidence, four-criterion rubric,
  cited rules, rationale). Payloads are schema-validated with explicit
  failure states — invalid model output is never coerced or trusted.
- **Rubric thresholds.** Four 0–5 criteria (evidence strength, rule fit,
  impact clarity, actionability). Auto-close requires rubric mean ≥ 3.5,
  confidence ≥ 0.8, and a grounded verdict.
- **Investigation agent.** A bounded loop (max 4 steps) judges, calls
  read-only SQL drill-down tools (duplicated claims, orphan providers,
  per-partition counts, drift mix, nulls by facility), re-judges with the
  new evidence, and closes or escalates. Every step is recorded.
- **Human-in-the-loop.** Escalations land in a JSONL review queue.
  Reviewer decisions are appended to the same file and exported as golden
  cases, so human feedback changes later eval runs.
- **Model routing with a local fallback.** Set `CDQA_LLM_BASE_URL`,
  `CDQA_LLM_MODEL`, and `CDQA_LLM_API_KEY` to judge with any
  OpenAI-compatible endpoint. Without them, a deterministic local mock judge
  implements the same rubric and schema contract, so CI exercises the full
  pipeline with no key and no network.
- **Guardrails.** Judge payloads are aggregates only (counts, rates,
  synthetic ids). A PHI-pattern screen refuses payloads that look like real
  identifiers before they reach a model.
- **Observability.** Every run emits `report.json`: check outcomes,
  verdicts with backend/latency/token counts and rationale hashes, agent
  steps, dispositions, and eval scores.

### Eval harness and thresholds

`evals.py` scores two layers against ground truth, with thresholds enforced
in tests:

| Metric | Threshold | Latest run |
| --- | --- | --- |
| Detection recall (injected defects caught) | ≥ 1.00 | **1.00** |
| Detection precision (failures that are real) | ≥ 0.85 | **1.00** |
| Judge category accuracy (7 golden cases) | ≥ 0.90 | **1.00** |
| Grounded verdict rate | ≥ 1.00 | **1.00** |

The defected-warehouse run fails all seven checks — row-count delta 336
(June partition dropped), 12 surplus duplicates, 9 orphan-provider claims,
missing June partition, 14.5pp diagnosis drift at FAC-03, 0.96% null
billed amounts, 66 checksum-parity breaks — and the agent auto-closes all
seven with grounded, rule-cited verdicts. A clean warehouse passes all
seven checks with no judge involvement.

## Quickstart

```bash
pip install -e ".[dev]"
playwright install chromium   # for the browser suite

# Seed, reconcile, judge, investigate, and report
python -m clinical_data_qa.cli run --out out

# Browse the results dashboard
python -m clinical_data_qa.cli serve --report out/report.json
# → http://127.0.0.1:8765  (JSON at /api/report)

# Tests: SQL/AI core suite, then the Playwright browser suite
pytest tests/test_checks.py tests/test_judge.py \
       tests/test_agent_and_review.py tests/test_evals.py -q
pytest tests/e2e -q
```

`--clean` runs the same pipeline without defect injection (all checks pass).
Set `CDQA_CHROMIUM=/path/to/chrome` to point Playwright at a specific
Chromium build; if no browser is available the e2e suite skips with a clear
reason while the core suite still runs.

## Layout

```
src/clinical_data_qa/
  etl.py         synthetic ETL + labelled defect injection
  checks.py      7 SQL reconciliation checks
  grounding.py   rulebook + TF-IDF retrieval
  judge.py       LLM-as-judge (hosted or local mock), schema validation
  agent.py       bounded investigation loop with SQL tools
  review.py      human review queue (JSONL) → golden cases
  evals.py       golden-case scoring, enforced thresholds
  report.py      structured run report / audit trail
  dashboard.py   results UI + JSON API
  cli.py         run / serve commands
data/golden_cases.json   expected category + severity per check
tests/                   core suite (no browser needed)
tests/e2e/               Playwright dashboard tests
```

## License

MIT
