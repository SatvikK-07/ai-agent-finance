"""LangChain tools backed by deterministic finance services."""

from __future__ import annotations

from typing import Any

from langchain_core.tools import BaseTool, tool

from finagent.analytics import analyze_portfolio, build_savings_plan, project_goal
from finagent.config import Settings
from finagent.market import YahooMarketData
from finagent.memory import FinancialMemory
from finagent.schemas import GoalProjectionInput, Holding, SavingsPlanInput


def _period_for_days(days: int) -> str:
    if days <= 35:
        return "1mo"
    if days <= 100:
        return "3mo"
    if days <= 190:
        return "6mo"
    if days <= 370:
        return "1y"
    if days <= 740:
        return "2y"
    return "5y"


def build_financial_tools(
    *,
    user_id: str,
    settings: Settings,
    memory: FinancialMemory,
    market: YahooMarketData,
) -> list[BaseTool]:
    """Create tools scoped to one user so the model cannot cross memory boundaries."""

    @tool
    def get_market_snapshot(tickers: list[str]) -> dict[str, Any]:
        """Get current prices, daily moves, ranges, and volatility for public market tickers."""
        normalized = [ticker.strip().upper() for ticker in tickers[:10]]
        result = market.snapshots(normalized)
        memory.log(user_id, "market_snapshot", {"tickers": normalized})
        return result

    @tool
    def analyze_portfolio_risk(
        holdings: list[dict[str, Any]], lookback_days: int = 365
    ) -> dict[str, Any]:
        """Analyze portfolio concentration, volatility, drawdown, VaR, and risk-adjusted return.

        Each holding must contain a ticker and its current monetary value. Use this tool before
        making claims about a user's portfolio risk.
        """
        parsed = [Holding.model_validate(holding) for holding in holdings]
        tickers = tuple(holding.ticker for holding in parsed)
        prices = market.price_history(tickers, _period_for_days(lookback_days))
        result = analyze_portfolio(parsed, prices, settings.risk_free_rate)
        memory.log(
            user_id,
            "portfolio_analysis",
            {"holdings": [holding.model_dump() for holding in parsed], "result": result},
        )
        return result

    @tool
    def create_savings_plan(
        monthly_income: float,
        monthly_expenses: float,
        liquid_savings: float = 0,
        high_interest_debt: float = 0,
        debt_apr_pct: float = 0,
    ) -> dict[str, Any]:
        """Create a monthly allocation plan across reserves, expensive debt, and investing."""
        request = SavingsPlanInput(
            monthly_income=monthly_income,
            monthly_expenses=monthly_expenses,
            liquid_savings=liquid_savings,
            high_interest_debt=high_interest_debt,
            debt_apr=debt_apr_pct / 100,
        )
        result = build_savings_plan(request)
        memory.log(user_id, "savings_plan", {"input": request.model_dump(), "result": result})
        return result

    @tool
    def calculate_goal_plan(
        goal_name: str,
        target_amount_today: float,
        years: float,
        current_savings: float = 0,
        expected_annual_return_pct: float = 5,
        annual_inflation_pct: float = 2.5,
    ) -> dict[str, Any]:
        """Calculate the inflation-adjusted monthly contribution needed for a financial goal."""
        request = GoalProjectionInput(
            goal_name=goal_name,
            target_amount=target_amount_today,
            current_savings=current_savings,
            years=years,
            expected_annual_return=expected_annual_return_pct / 100,
            annual_inflation=annual_inflation_pct / 100,
        )
        result = project_goal(request)
        memory.log(user_id, "goal_projection", {"input": request.model_dump(), "result": result})
        return result

    @tool
    def analyze_financial_news(tickers: list[str], articles_per_ticker: int = 5) -> dict[str, Any]:
        """Get recent ticker news with transparent headline sentiment and source links."""
        normalized = [ticker.strip().upper() for ticker in tickers[:5]]
        result = market.news(normalized, max(1, min(articles_per_ticker, 10)))
        memory.log(user_id, "news_analysis", {"tickers": normalized})
        return result

    @tool
    def recall_financial_context() -> dict[str, Any]:
        """Recall this user's saved profile, goals, constraints, and preferences."""
        return memory.get_context(user_id)

    @tool
    def remember_financial_fact(category: str, fact: str) -> str:
        """Remember a stable user goal, constraint, preference, or decision for future sessions."""
        memory.remember_fact(user_id, category, fact)
        return "The financial context was saved."

    return [
        get_market_snapshot,
        analyze_portfolio_risk,
        create_savings_plan,
        calculate_goal_plan,
        analyze_financial_news,
        recall_financial_context,
        remember_financial_fact,
    ]

