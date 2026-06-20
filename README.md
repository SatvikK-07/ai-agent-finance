# FinSight: AI Financial Decision Agent

FinSight is an evidence-first financial agent built with LangChain and LangGraph. It helps a user
answer a practical question:

> **What is the highest-impact next action I can take with my money, given my goals, risks, and
> current market context?**

Instead of acting as an unconstrained finance chatbot, FinSight separates financial calculation
from language-model reasoning. Deterministic tools calculate portfolio risk, savings allocations,
and goal feasibility. The LLM gathers context, selects tools, compares tradeoffs, and turns the
evidence into an actionable plan.

## Why this is different

Most finance assistants focus on stock picks or generic budgeting. FinSight focuses on **decision
allocation**: should the user's next available dollar increase cash reserves, pay expensive debt,
fund a goal, or take investment risk?

It combines:

- **Whole-financial-life context:** cash flow, reserves, debt, goals, horizon, and risk tolerance.
- **Live external evidence:** market prices, historical returns, and financial news from Yahoo
  Finance through `yfinance`.
- **Auditable reasoning:** calculations are performed by typed tools and recorded in SQLite.
- **Persistent memory:** profile, stable preferences, goals, and prior decisions survive sessions.
- **Risk-aware recommendations:** concentration, volatility, drawdown, historical VaR, expected
  shortfall, liquidity, and debt APR are evaluated before upside.
- **Graceful no-LLM mode:** portfolio and planning calculators work without an API key.

## Architecture

```mermaid
flowchart LR
    U["User / Streamlit UI"] --> G["LangGraph Agent"]
    G --> L["OpenAI LLM<br/>reasoning + tool selection"]
    L --> T["LangChain Tools"]
    T --> M["Yahoo Finance<br/>market + news"]
    T --> A["Deterministic Analytics<br/>risk + savings + goals"]
    T --> D["SQLite Memory<br/>profile + facts + audit log"]
    A --> T
    M --> T
    D --> G
    T --> L
    L --> U
```

The LangGraph workflow cycles between an advisor node and a tool node until the model has enough
evidence to answer. Tool access is scoped to one user, preventing the model from reading another
user's memory.

## Agent tools

| Tool | Purpose | Key output |
|---|---|---|
| `recall_financial_context` | Load persistent user context | Profile, goals, preferences |
| `create_savings_plan` | Allocate monthly surplus | Reserve, debt, investment amounts |
| `calculate_goal_plan` | Test goal feasibility | Inflation-adjusted target and monthly need |
| `analyze_portfolio_risk` | Diagnose portfolio risk | Drawdown, VaR, CVaR, Sharpe, concentration |
| `get_market_snapshot` | Fetch current market context | Price, daily move, range, volatility |
| `analyze_financial_news` | Triage recent market news | Linked articles and transparent sentiment |
| `remember_financial_fact` | Save stable context | Goal, constraint, preference, or decision |

## Reasoning and safety design

FinSight's system policy requires the agent to:

1. Use tools for every live fact, metric, or financial calculation.
2. Separate facts, assumptions, scenarios, and recommendations.
3. Explain the highest-impact action and the tradeoffs behind it.
4. Avoid guaranteed outcomes and blanket buy/sell commands.
5. State what new information could change the recommendation.
6. Flag when tax, legal, insurance, or licensed professional advice is appropriate.

Portfolio metrics use adjusted-close daily returns and include:

- Annualized return and volatility
- Sharpe ratio using a configurable risk-free rate
- Maximum drawdown
- Historical 95% daily value at risk and expected shortfall
- Concentration and effective number of holdings
- Per-holding historical return contribution

News sentiment uses a deliberately transparent keyword score. It is presented as a triage signal,
not a price forecast.

## Quick start

Requires Python 3.11 or newer.

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -e ".[dev]"
cp .env.example .env
```

Add an OpenAI API key to `.env` to enable the conversational agent:

```dotenv
OPENAI_API_KEY=your-key
OPENAI_MODEL=gpt-4.1-mini
```

Start the application:

```bash
streamlit run app.py
```

The Savings & Goals and Portfolio Lab tabs work without an LLM key. Market analysis requires
network access.

For the CLI:

```bash
finsight --user demo-user
```

## Deploy to Streamlit Cloud

1. Push this repository to GitHub.
2. Open [Streamlit Community Cloud](https://share.streamlit.io/).
3. Create a new app from the GitHub repository.
4. Set the main file path to `app.py`.
5. Add secrets or environment variables:

```toml
OPENAI_API_KEY = "your-key"
OPENAI_MODEL = "gpt-4.1-mini"
FINAGENT_RISK_FREE_RATE = "0.045"
```

The app can still launch without `OPENAI_API_KEY`, but conversational advice will be disabled.

## High-value demo prompts

- `Using my profile, what should my next $1,000 do?`
- `I hold $18,000 of NVDA and $4,000 of SPY. Diagnose my risk before discussing upside.`
- `Can I reach a $70,000 home down payment in five years? Show the assumptions.`
- `Summarize recent AAPL and MSFT news, then explain what would actually matter to my portfolio.`
- `Remember that I need $20,000 of accessible cash within 18 months.`

## Test and lint

```bash
pytest
ruff check .
```

Tests use deterministic synthetic data and do not require network access or an API key.

## Project structure

```text
app.py                    Streamlit application
src/finagent/agent.py     LangGraph workflow and reasoning policy
src/finagent/tools.py     User-scoped LangChain tools
src/finagent/analytics.py Deterministic financial calculations
src/finagent/market.py    External market/news adapter
src/finagent/memory.py    Persistent profile, facts, and decision log
src/finagent/schemas.py   Validated financial input models
tests/                    Calculation and memory tests
```

## Limitations

- Yahoo Finance data can be delayed, unavailable, or revised.
- Historical risk statistics are not forecasts.
- Keyword sentiment does not understand every nuance in financial reporting.
- The app does not execute trades, access bank accounts, or provide regulated financial advice.
- Tax and legal consequences are jurisdiction-specific and require professional review.
