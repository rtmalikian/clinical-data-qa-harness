from clinical_data_qa.agent import InvestigationAgent
from clinical_data_qa.checks import run_all
from clinical_data_qa.judge import MockJudge
from clinical_data_qa.review import ReviewQueue


def test_agent_closes_grounded_anomalies_with_tool_evidence(defected):
    con, _ = defected
    agent = InvestigationAgent(MockJudge())
    failed = [r for r in run_all(con) if not r.passed]
    assert failed
    for result in failed:
        inv = agent.investigate(con, result)
        assert inv.verdict is not None
        assert inv.steps, "agent must record its steps"
        assert inv.disposition in {"closed", "escalated"}


def test_agent_records_drill_down_steps(defected):
    con, _ = defected
    agent = InvestigationAgent(MockJudge())
    dup = next(r for r in run_all(con) if r.check_id == "duplicates")
    inv = agent.investigate(con, dup)
    actions = [s["action"] for s in inv.steps]
    assert "judge" in actions


def test_review_queue_round_trip(tmp_path, defected):
    con, _ = defected
    agent = InvestigationAgent(MockJudge())
    result = next(r for r in run_all(con) if r.check_id == "partition_freshness")
    inv = agent.investigate(con, result)
    queue = ReviewQueue(tmp_path / "queue.jsonl")
    queue.enqueue(result, inv)
    assert len(queue.pending()) == 1
    golden = queue.decide("partition_freshness", "confirmed_defect")
    assert golden["human_decision"] == "confirmed_defect"
    assert queue.pending() == []
