"""Streamlit interface for the FinSight financial agent."""

from __future__ import annotations

import json

import pandas as pd
import streamlit as st

from finagent.agent import FinancialAgent
from finagent.analytics import analyze_portfolio, build_savings_plan, project_goal
from finagent.config import Settings
from finagent.market import YahooMarketData
from finagent.memory import FinancialMemory
from finagent.schemas import (
    GoalProjectionInput,
    Holding,
    RiskTolerance,
    SavingsPlanInput,
    UserProfile,
)

st.set_page_config(page_title="FinSight", page_icon=":chart_with_upwards_trend:", layout="wide")

st.markdown(
    """
    <style>
    .block-container {padding-top: 2rem; padding-bottom: 3rem;}
    [data-testid="stMetric"] {border: 1px solid #e5e7eb; border-radius: 12px; padding: 12px;}
    .small-note {color: #64748b; font-size: 0.85rem;}
    </style>
    """,
    unsafe_allow_html=True,
)


@st.cache_resource
def services() -> tuple[Settings, FinancialMemory, YahooMarketData]:
    settings = Settings()
    return settings, FinancialMemory(settings.db_path), YahooMarketData()


@st.cache_resource
def conversational_agent(user_id: str) -> FinancialAgent:
    settings, memory, market = services()
    return FinancialAgent(settings, user_id, memory, market)


settings, memory, market = services()

with st.sidebar:
    st.title("FinSight")
    st.caption("Evidence-first financial decision support")
    user_id = st.text_input("User ID", value="demo-user", help="Scopes profile and memory")
    existing = memory.get_profile(user_id)
    defaults = existing or UserProfile(user_id=user_id)

    st.subheader("Financial profile")
    income = st.number_input(
        "Monthly income", min_value=0.0, value=float(defaults.monthly_income), step=100.0
    )
    expenses = st.number_input(
        "Monthly expenses", min_value=0.0, value=float(defaults.monthly_expenses), step=100.0
    )
    liquid_savings = st.number_input(
        "Liquid savings", min_value=0.0, value=float(defaults.liquid_savings), step=500.0
    )
    debt = st.number_input(
        "High-interest debt", min_value=0.0, value=float(defaults.high_interest_debt), step=500.0
    )
    debt_apr_pct = st.number_input(
        "Debt APR (%)",
        min_value=0.0,
        max_value=100.0,
        value=float(defaults.debt_apr * 100),
        step=0.5,
    )
    risk_values = [risk.value for risk in RiskTolerance]
    risk = st.selectbox(
        "Risk tolerance",
        risk_values,
        index=risk_values.index(defaults.risk_tolerance.value),
    )
    horizon = st.slider("Investment horizon (years)", 1, 50, defaults.horizon_years)
    if st.button("Save profile", width="stretch"):
        memory.save_profile(
            UserProfile(
                user_id=user_id,
                monthly_income=income,
                monthly_expenses=expenses,
                liquid_savings=liquid_savings,
                high_interest_debt=debt,
                debt_apr=debt_apr_pct / 100,
                risk_tolerance=risk,
                horizon_years=horizon,
            )
        )
        st.success("Profile saved")

    st.divider()
    if settings.llm_enabled:
        st.success(f"Conversational agent: {settings.model}")
    else:
        st.warning(
            "Add OPENAI_API_KEY to enable conversational advice. Calculators remain available."
        )

st.title("Your financial decisions, with the math visible")
st.caption(
    "Live market evidence + deterministic analysis + persistent context. "
    "Educational decision support, not individualized fiduciary advice."
)

advisor_tab, portfolio_tab, plan_tab, log_tab = st.tabs(
    ["AI Advisor", "Portfolio Lab", "Savings & Goals", "Decision Log"]
)

with advisor_tab:
    st.subheader("Ask a decision, not just a question")
    quick_prompts = [
        "Using my profile, what should my next $1,000 do?",
        "Help me compare paying debt versus investing.",
        "What information do you need to assess my portfolio?",
    ]
    quick_columns = st.columns(len(quick_prompts))
    selected_prompt = None
    for column, prompt in zip(quick_columns, quick_prompts, strict=True):
        if column.button(prompt, width="stretch"):
            selected_prompt = prompt

    message_key = f"messages:{user_id}"
    if message_key not in st.session_state:
        st.session_state[message_key] = []
    for message in st.session_state[message_key]:
        with st.chat_message(message["role"]):
            st.markdown(message["content"])

    prompt = selected_prompt or st.chat_input(
        "Ask about savings, goals, portfolio risk, or markets"
    )
    if prompt:
        st.session_state[message_key].append({"role": "user", "content": prompt})
        with st.chat_message("user"):
            st.markdown(prompt)
        with st.chat_message("assistant"):
            if not settings.llm_enabled:
                response = (
                    "Set `OPENAI_API_KEY` to use conversational advice. "
                    "The planning tabs work without it."
                )
                st.warning(response)
            else:
                try:
                    with st.spinner("Checking context and evidence..."):
                        response = conversational_agent(user_id).chat(prompt)
                    st.markdown(response)
                except Exception as exc:
                    response = f"The advisor could not complete this request: {exc}"
                    st.error(response)
        st.session_state[message_key].append({"role": "assistant", "content": response})

with portfolio_tab:
    st.subheader("Portfolio risk diagnostic")
    st.caption(
        "Enter current values, not share counts. "
        "Live adjusted-close history is fetched on analysis."
    )
    default_holdings = pd.DataFrame(
        [{"ticker": "SPY", "value": 7000.0}, {"ticker": "QQQ", "value": 3000.0}]
    )
    holdings_frame = st.data_editor(
        default_holdings,
        num_rows="dynamic",
        width="stretch",
        column_config={
            "ticker": st.column_config.TextColumn("Ticker"),
            "value": st.column_config.NumberColumn("Current value", min_value=0, format="$%.2f"),
        },
    )
    lookback = st.select_slider("Historical lookback", options=[90, 180, 365, 730, 1825], value=365)
    if st.button("Analyze portfolio", type="primary"):
        try:
            holdings = [
                Holding(ticker=str(row["ticker"]), value=float(row["value"]))
                for _, row in holdings_frame.dropna().iterrows()
                if float(row["value"]) > 0
            ]
            with st.spinner("Fetching market history and calculating risk..."):
                period_by_days = {90: "3mo", 180: "6mo", 365: "1y", 730: "2y", 1825: "5y"}
                period = period_by_days[lookback]
                prices = market.price_history(tuple(item.ticker for item in holdings), period)
                result = analyze_portfolio(holdings, prices, settings.risk_free_rate)
            memory.log(
                user_id,
                "portfolio_analysis",
                {"holdings": [holding.model_dump() for holding in holdings], "result": result},
            )
            metrics = result["metrics"]
            metric_columns = st.columns(5)
            metric_columns[0].metric(
                "Risk score", f"{result['risk_score']}/100", result["risk_label"]
            )
            metric_columns[1].metric("Annual return", f"{metrics['annualized_return_pct']}%")
            metric_columns[2].metric("Volatility", f"{metrics['annualized_volatility_pct']}%")
            metric_columns[3].metric("Max drawdown", f"{metrics['maximum_drawdown_pct']}%")
            metric_columns[4].metric("Sharpe ratio", metrics["sharpe_ratio"])
            st.markdown("**Exposure weights**")
            st.bar_chart(pd.Series(result["weights"], name="weight"))
            st.markdown("**Risk findings**")
            for recommendation in result["recommendations"]:
                st.write(f"- {recommendation}")
            with st.expander("Methodology and full audit output"):
                st.json(result)
        except Exception as exc:
            st.error(f"Portfolio analysis failed: {exc}")

with plan_tab:
    savings_column, goal_column = st.columns(2)
    with savings_column:
        st.subheader("Monthly decision plan")
        st.caption("Prioritizes liquidity and high-cost debt before market risk.")
        if income > 0 and st.button("Build plan from saved profile", width="stretch"):
            plan = build_savings_plan(
                SavingsPlanInput(
                    monthly_income=income,
                    monthly_expenses=expenses,
                    liquid_savings=liquid_savings,
                    high_interest_debt=debt,
                    debt_apr=debt_apr_pct / 100,
                )
            )
            memory.log(user_id, "savings_plan", {"result": plan})
            st.metric("Monthly surplus", f"${plan['monthly_surplus']:,.2f}")
            st.metric("Savings rate", f"{plan['savings_rate_pct']}%")
            st.write(f"**Priority:** `{plan['status']}`")
            st.json(plan["allocation"])
            for action in plan["actions"]:
                st.write(f"- {action}")
        elif income <= 0:
            st.info("Add monthly income in the sidebar to build a savings plan.")

    with goal_column:
        st.subheader("Goal feasibility")
        goal_name = st.text_input("Goal", value="Home down payment")
        target = st.number_input(
            "Target in today's money", min_value=1.0, value=50000.0, step=1000.0
        )
        current = st.number_input("Already saved for goal", min_value=0.0, value=5000.0, step=500.0)
        years = st.number_input(
            "Years until goal", min_value=0.25, max_value=80.0, value=5.0, step=0.25
        )
        expected_return = st.slider("Expected annual return (%)", -10.0, 20.0, 5.0, 0.5)
        inflation = st.slider("Expected inflation (%)", 0.0, 15.0, 2.5, 0.25)
        if st.button("Calculate goal", type="primary", width="stretch"):
            result = project_goal(
                GoalProjectionInput(
                    goal_name=goal_name,
                    target_amount=target,
                    current_savings=current,
                    years=years,
                    expected_annual_return=expected_return / 100,
                    annual_inflation=inflation / 100,
                )
            )
            memory.log(user_id, "goal_projection", {"result": result})
            st.metric(
                "Required monthly contribution",
                f"${result['required_monthly_contribution']:,.2f}",
            )
            st.metric("Inflation-adjusted target", f"${result['inflation_adjusted_target']:,.2f}")
            with st.expander("Assumptions and full calculation"):
                st.json(result)

with log_tab:
    st.subheader("Inspectable decision history")
    st.caption(
        "The audit log records tool-driven calculations and recommendations for later review."
    )
    records = memory.recent_log(user_id)
    if records:
        st.dataframe(
            pd.DataFrame(
                [
                    {
                        "time": record["created_at"],
                        "event": record["event_type"],
                        "details": json.dumps(record["payload"], default=str)[:500],
                    }
                    for record in records
                ]
            ),
            width="stretch",
            hide_index=True,
        )
    else:
        st.info("No decisions recorded for this user yet.")
