from __future__ import annotations

from finagent.memory import FinancialMemory
from finagent.schemas import RiskTolerance, UserProfile


def test_memory_keeps_users_isolated(tmp_path) -> None:
    memory = FinancialMemory(tmp_path / "memory.db")
    memory.save_profile(
        UserProfile(
            user_id="alice",
            monthly_income=5000,
            risk_tolerance=RiskTolerance.CONSERVATIVE,
        )
    )
    memory.remember_fact("alice", "goal", "Buy a home")
    memory.remember_fact("bob", "goal", "Start a business")

    alice = memory.get_context("alice")
    bob = memory.get_context("bob")

    assert alice["profile"]["monthly_income"] == 5000
    assert alice["remembered_facts"][0]["fact"] == "Buy a home"
    assert bob["profile"] is None
    assert bob["remembered_facts"][0]["fact"] == "Start a business"


def test_decision_log_round_trip(tmp_path) -> None:
    memory = FinancialMemory(tmp_path / "memory.db")
    memory.log("alice", "calculation", {"answer": 42})

    records = memory.recent_log("alice")

    assert records[0]["event_type"] == "calculation"
    assert records[0]["payload"] == {"answer": 42}

