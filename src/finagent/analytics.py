"""Deterministic financial calculations used by agent tools.

The LLM explains these results; it does not calculate them.
"""

from __future__ import annotations

import math
from typing import Any

import pandas as pd

from finagent.schemas import GoalProjectionInput, Holding, SavingsPlanInput

TRADING_DAYS = 252


def _money(value: float) -> float:
    return round(float(value), 2)


def project_goal(request: GoalProjectionInput) -> dict[str, Any]:
    """Calculate the monthly contribution required to reach a future goal."""
    months = max(1, round(request.years * 12))
    monthly_rate = (1 + request.expected_annual_return) ** (1 / 12) - 1
    inflation_adjusted_target = (
        request.target_amount * (1 + request.annual_inflation) ** request.years
    )
    current_future_value = request.current_savings * (1 + monthly_rate) ** months
    remaining = max(0.0, inflation_adjusted_target - current_future_value)

    if remaining == 0:
        required_monthly = 0.0
    elif abs(monthly_rate) < 1e-10:
        required_monthly = remaining / months
    else:
        annuity_factor = ((1 + monthly_rate) ** months - 1) / monthly_rate
        required_monthly = remaining / annuity_factor

    total_contributions = request.current_savings + required_monthly * months
    projected_growth = max(0.0, inflation_adjusted_target - total_contributions)

    return {
        "goal": request.goal_name,
        "target_in_today_dollars": _money(request.target_amount),
        "inflation_adjusted_target": _money(inflation_adjusted_target),
        "required_monthly_contribution": _money(required_monthly),
        "current_savings_future_value": _money(current_future_value),
        "estimated_investment_growth": _money(projected_growth),
        "months": months,
        "assumptions": {
            "expected_annual_return_pct": round(request.expected_annual_return * 100, 2),
            "annual_inflation_pct": round(request.annual_inflation * 100, 2),
            "contributions": "end of each month",
        },
        "warning": "Returns and inflation are estimates, not guarantees.",
    }


def build_savings_plan(request: SavingsPlanInput) -> dict[str, Any]:
    """Allocate monthly surplus using debt APR and emergency-fund guardrails."""
    surplus = request.monthly_income - request.monthly_expenses
    savings_rate = surplus / request.monthly_income if request.monthly_income else 0
    emergency_months = (
        request.liquid_savings / request.monthly_expenses if request.monthly_expenses else math.inf
    )
    starter_fund_target = request.monthly_expenses
    full_fund_target = request.monthly_expenses * 6

    if surplus <= 0:
        gap = abs(surplus)
        return {
            "monthly_surplus": _money(surplus),
            "savings_rate_pct": round(savings_rate * 100, 1),
            "emergency_fund_months": round(emergency_months, 1),
            "status": "cash_flow_deficit",
            "allocation": {"essential_expense_reduction": _money(gap), "new_investing": 0},
            "actions": [
                f"Close the monthly deficit of {_money(gap)} before taking investment risk.",
                "Review the three largest discretionary expenses and debt minimums.",
                "Contact lenders early if minimum payments are at risk.",
            ],
            "rationale": (
                "A persistent deficit compounds debt and makes market losses harder to absorb."
            ),
        }

    debt_is_expensive = request.high_interest_debt > 0 and request.debt_apr >= 0.08
    below_starter_fund = request.liquid_savings < starter_fund_target
    below_full_fund = request.liquid_savings < full_fund_target

    if below_starter_fund:
        emergency_pct = 0.70
        debt_pct = 0.30 if debt_is_expensive else 0.0
        invest_pct = 0.0 if debt_is_expensive else 0.30
        status = "build_starter_emergency_fund"
    elif debt_is_expensive:
        emergency_pct = 0.20 if below_full_fund else 0.0
        debt_pct = 0.70
        invest_pct = 1 - emergency_pct - debt_pct
        status = "eliminate_high_interest_debt"
    elif below_full_fund:
        emergency_pct = 0.50
        debt_pct = 0.0
        invest_pct = 0.50
        status = "build_full_emergency_fund"
    else:
        emergency_pct = 0.0
        debt_pct = 0.0
        invest_pct = 1.0
        status = "invest_surplus"

    allocation = {
        "emergency_fund": _money(surplus * emergency_pct),
        "high_interest_debt": _money(surplus * debt_pct),
        "long_term_investing": _money(surplus * invest_pct),
    }
    actions = [
        f"Automate {_money(allocation['emergency_fund'])}/month to liquid reserves.",
        (
            f"Direct {_money(allocation['high_interest_debt'])}/month above minimums to "
            "expensive debt."
        ),
        f"Invest {_money(allocation['long_term_investing'])}/month for long-term goals.",
    ]
    actions = [
        action for action, amount in zip(actions, allocation.values(), strict=True) if amount > 0
    ]

    return {
        "monthly_surplus": _money(surplus),
        "savings_rate_pct": round(savings_rate * 100, 1),
        "emergency_fund_months": round(emergency_months, 1),
        "emergency_fund_gap": _money(max(0, full_fund_target - request.liquid_savings)),
        "status": status,
        "allocation": allocation,
        "actions": actions,
        "rationale": (
            "The allocation protects near-term liquidity, prioritizes guaranteed savings from "
            "expensive debt, then directs remaining capacity to compounding."
        ),
    }


def analyze_portfolio(
    holdings: list[Holding],
    prices: pd.DataFrame,
    risk_free_rate: float = 0.045,
) -> dict[str, Any]:
    """Analyze historical portfolio risk using adjusted daily close prices."""
    if len(holdings) == 0:
        raise ValueError("At least one holding is required")
    if prices.empty or len(prices.index) < 30:
        raise ValueError("At least 30 price observations are required")

    values = pd.Series({holding.ticker: holding.value for holding in holdings}, dtype=float)
    weights = values / values.sum()
    available = [ticker for ticker in weights.index if ticker in prices.columns]
    missing = sorted(set(weights.index) - set(available))
    if not available:
        raise ValueError("No price history was returned for the supplied tickers")

    weights = weights[available]
    weights = weights / weights.sum()
    clean_prices = prices[available].dropna(how="all").ffill().dropna()
    returns = clean_prices.pct_change().dropna()
    if len(returns.index) < 20:
        raise ValueError("Insufficient overlapping price history for portfolio analysis")

    portfolio_returns = returns.mul(weights, axis=1).sum(axis=1)
    annual_return = float(portfolio_returns.mean() * TRADING_DAYS)
    annual_volatility = float(portfolio_returns.std(ddof=1) * math.sqrt(TRADING_DAYS))
    sharpe = (annual_return - risk_free_rate) / annual_volatility if annual_volatility else 0.0
    wealth = (1 + portfolio_returns).cumprod()
    drawdown = wealth / wealth.cummax() - 1
    max_drawdown = float(drawdown.min())
    var_95 = float(portfolio_returns.quantile(0.05))
    tail = portfolio_returns[portfolio_returns <= var_95]
    cvar_95 = float(tail.mean()) if not tail.empty else var_95
    hhi = float((weights**2).sum())
    effective_holdings = 1 / hhi
    max_ticker = str(weights.idxmax())
    max_weight = float(weights.max())

    contributions = (
        returns.mean().mul(weights).mul(TRADING_DAYS).sort_values(ascending=False).to_dict()
    )
    recommendations: list[str] = []
    if max_weight > 0.35:
        recommendations.append(
            f"Reduce concentration risk: {max_ticker} is {max_weight:.1%} of the portfolio."
        )
    if effective_holdings < 4:
        recommendations.append(
            "Diversify across more independent exposures; the portfolio behaves like fewer than "
            f"{effective_holdings:.1f} equally weighted holdings."
        )
    if annual_volatility > 0.25:
        recommendations.append(
            "Volatility is high. Verify that the time horizon and emergency reserves can absorb a "
            "large drawdown."
        )
    if sharpe < 0:
        recommendations.append(
            "Historical risk-adjusted return was below the configured risk-free rate; reassess "
            "whether each holding earns its risk budget."
        )
    if not recommendations:
        recommendations.append(
            "No major rule-based risk flags were found; rebalance periodically and monitor costs."
        )

    risk_score = min(
        100.0,
        annual_volatility * 140
        + abs(min(max_drawdown, 0)) * 60
        + max(0, max_weight - 0.25) * 60,
    )
    risk_label = "low" if risk_score < 30 else "moderate" if risk_score < 60 else "high"

    return {
        "weights": {ticker: round(float(weight), 4) for ticker, weight in weights.items()},
        "metrics": {
            "annualized_return_pct": round(annual_return * 100, 2),
            "annualized_volatility_pct": round(annual_volatility * 100, 2),
            "sharpe_ratio": round(sharpe, 2),
            "maximum_drawdown_pct": round(max_drawdown * 100, 2),
            "daily_value_at_risk_95_pct": round(var_95 * 100, 2),
            "daily_expected_shortfall_95_pct": round(cvar_95 * 100, 2),
            "effective_holdings": round(effective_holdings, 2),
        },
        "risk_score": round(risk_score, 1),
        "risk_label": risk_label,
        "annual_return_contribution_pct": {
            ticker: round(float(value) * 100, 2) for ticker, value in contributions.items()
        },
        "missing_tickers": missing,
        "recommendations": recommendations,
        "methodology": (
            "Historical adjusted-close daily returns; 252 trading days; historical 95% VaR and "
            "expected shortfall. Past performance is not predictive."
        ),
    }
