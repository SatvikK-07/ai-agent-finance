from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from finagent.analytics import analyze_portfolio, build_savings_plan, project_goal
from finagent.schemas import GoalProjectionInput, Holding, SavingsPlanInput


def test_goal_projection_with_zero_growth() -> None:
    result = project_goal(
        GoalProjectionInput(
            goal_name="Goal",
            target_amount=12000,
            years=1,
            expected_annual_return=0,
            annual_inflation=0,
        )
    )

    assert result["required_monthly_contribution"] == 1000
    assert result["inflation_adjusted_target"] == 12000


def test_goal_projection_recognizes_already_funded_goal() -> None:
    result = project_goal(
        GoalProjectionInput(
            goal_name="Goal",
            target_amount=10000,
            current_savings=12000,
            years=2,
            expected_annual_return=0.04,
            annual_inflation=0.02,
        )
    )

    assert result["required_monthly_contribution"] == 0


def test_savings_plan_prioritizes_expensive_debt_after_starter_fund() -> None:
    result = build_savings_plan(
        SavingsPlanInput(
            monthly_income=6000,
            monthly_expenses=4000,
            liquid_savings=5000,
            high_interest_debt=10000,
            debt_apr=0.20,
        )
    )

    assert result["status"] == "eliminate_high_interest_debt"
    assert result["allocation"]["high_interest_debt"] == 1400
    assert result["allocation"]["emergency_fund"] == 400
    assert result["allocation"]["long_term_investing"] == 200


def test_savings_plan_handles_deficit_before_investing() -> None:
    result = build_savings_plan(
        SavingsPlanInput(monthly_income=3000, monthly_expenses=3500)
    )

    assert result["status"] == "cash_flow_deficit"
    assert result["allocation"]["new_investing"] == 0


def test_portfolio_analysis_flags_concentration() -> None:
    dates = pd.bdate_range("2024-01-01", periods=300)
    daily_returns = np.where(np.arange(300) % 17 == 0, -0.02, 0.001)
    prices = pd.DataFrame({"AAA": 100 * np.cumprod(1 + daily_returns)}, index=dates)

    result = analyze_portfolio([Holding(ticker="AAA", value=10000)], prices)

    assert result["metrics"]["effective_holdings"] == pytest.approx(1)
    assert result["weights"]["AAA"] == pytest.approx(1)
    assert any("concentration" in finding.lower() for finding in result["recommendations"])
    assert result["metrics"]["maximum_drawdown_pct"] < 0


def test_portfolio_analysis_rejects_short_history() -> None:
    prices = pd.DataFrame({"AAA": [100, 101, 102]})

    with pytest.raises(ValueError, match="30 price observations"):
        analyze_portfolio([Holding(ticker="AAA", value=1000)], prices)

