"""Command line: seed a warehouse, run the harness, serve the dashboard."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from .agent import InvestigationAgent
from .checks import run_all
from .dashboard import serve
from .etl import generate_source, load_warehouse, open_warehouse
from .evals import load_golden_cases, run_evals
from .judge import default_judge
from .report import build_report, write_report
from .review import ReviewQueue

ROOT = Path(__file__).resolve().parents[2]
DEFAULT_GOLDEN = ROOT / "data" / "golden_cases.json"


def run_harness(
    out_dir: Path,
    inject_defects: bool = True,
    golden_path: Path = DEFAULT_GOLDEN,
) -> dict:
    con = open_warehouse()
    defects = load_warehouse(con, generate_source(), inject_defects=inject_defects)
    results = run_all(con)

    judge = default_judge()
    agent = InvestigationAgent(judge)
    queue = ReviewQueue(out_dir / "review_queue.jsonl")
    investigations = []
    for result in results:
        if result.passed:
            continue
        inv = agent.investigate(con, result)
        investigations.append(inv)
        if inv.disposition == "escalated":
            queue.enqueue(result, inv)

    scores = run_evals(results, defects, load_golden_cases(golden_path), judge)
    report = build_report(results, investigations, scores)
    write_report(report, out_dir / "report.json")
    return report


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="clinical-data-qa")
    sub = parser.add_subparsers(dest="cmd", required=True)

    run_p = sub.add_parser("run", help="seed, reconcile, judge, and report")
    run_p.add_argument("--out", default="out", help="output directory")
    run_p.add_argument("--clean", action="store_true", help="skip defect injection")

    serve_p = sub.add_parser("serve", help="serve the results dashboard")
    serve_p.add_argument("--report", default="out/report.json")
    serve_p.add_argument("--queue", default="out/review_queue.jsonl")
    serve_p.add_argument("--port", type=int, default=8765)

    args = parser.parse_args(argv)
    if args.cmd == "run":
        report = run_harness(Path(args.out), inject_defects=not args.clean)
        print(json.dumps(report["summary"], indent=2))
        print(json.dumps(report["evals"], indent=2))
        return 0 if report["evals"]["passes"] else 1
    if args.cmd == "serve":
        server = serve(args.report, port=args.port, queue_path=args.queue)
        print(f"dashboard on http://127.0.0.1:{args.port}")
        server.serve_forever()
        return 0
    return 2


if __name__ == "__main__":
    sys.exit(main())
