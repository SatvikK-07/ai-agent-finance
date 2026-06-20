"""LangGraph financial agent workflow."""

from __future__ import annotations

from typing import Annotated, Literal, TypedDict

from langchain_core.messages import AnyMessage, HumanMessage, SystemMessage
from langchain_openai import ChatOpenAI
from langgraph.checkpoint.memory import MemorySaver
from langgraph.graph import END, START, StateGraph
from langgraph.graph.message import add_messages
from langgraph.prebuilt import ToolNode

from finagent.config import Settings
from finagent.market import YahooMarketData
from finagent.memory import FinancialMemory
from finagent.tools import build_financial_tools

SYSTEM_PROMPT = """You are FinSight, an evidence-first financial decision-support agent.

Your job is to improve the user's decisions, not to produce confident-sounding market predictions.

Operating rules:
- Recall financial context when personalization would improve the answer.
- Use a tool for every live price, news claim, portfolio metric, or financial calculation.
- Never invent tool results. If data is unavailable, say what is missing and provide a conditional
  framework instead.
- Clearly separate facts, assumptions, scenarios, and recommendations.
- Explain important tradeoffs and identify the highest-impact next action.
- Express uncertain market outcomes as scenarios, never guarantees.
- Do not give blanket buy/sell commands. Relate options to horizon, liquidity, diversification,
  costs, taxes, and risk capacity.
- For debt, emergency-fund, insurance, tax, or legal decisions, flag when a licensed professional
  or jurisdiction-specific advice is appropriate.
- When using news sentiment, state that it is a triage signal rather than a forecast.
- End substantive recommendations with a compact "Action plan" and "What could change this".

You are educational decision support, not a fiduciary, broker, accountant, or attorney.
"""


class AgentState(TypedDict):
    messages: Annotated[list[AnyMessage], add_messages]
    user_id: str


class FinancialAgent:
    """Tool-calling conversational workflow with user-scoped memory."""

    def __init__(
        self,
        settings: Settings,
        user_id: str,
        memory: FinancialMemory | None = None,
        market: YahooMarketData | None = None,
    ) -> None:
        if not settings.openai_api_key:
            raise ValueError("OPENAI_API_KEY is required to initialize the conversational agent")
        self.settings = settings
        self.user_id = user_id
        self.memory = memory or FinancialMemory(settings.db_path)
        self.market = market or YahooMarketData()
        self.tools = build_financial_tools(
            user_id=user_id,
            settings=settings,
            memory=self.memory,
            market=self.market,
        )
        self.tool_node = ToolNode(self.tools)
        self.llm = ChatOpenAI(
            model=settings.model,
            api_key=settings.openai_api_key,
            temperature=0,
        ).bind_tools(self.tools)
        self.graph = self._build_graph()

    def _build_graph(self):
        workflow = StateGraph(AgentState)
        workflow.add_node("advisor", self._call_model)
        workflow.add_node("tools", self.tool_node)
        workflow.add_edge(START, "advisor")
        workflow.add_conditional_edges(
            "advisor",
            self._route_after_model,
            {"tools": "tools", "end": END},
        )
        workflow.add_edge("tools", "advisor")
        return workflow.compile(checkpointer=MemorySaver())

    def _call_model(self, state: AgentState) -> dict[str, list[AnyMessage]]:
        context = self.memory.get_context(self.user_id)
        context_prompt = (
            f"\nCurrent user-scoped context: {context}\n"
            "Treat this context as private to the current user and use it only when relevant."
        )
        response = self.llm.invoke(
            [SystemMessage(content=SYSTEM_PROMPT + context_prompt)] + state["messages"]
        )
        return {"messages": [response]}

    @staticmethod
    def _route_after_model(state: AgentState) -> Literal["tools", "end"]:
        last_message = state["messages"][-1]
        return "tools" if getattr(last_message, "tool_calls", None) else "end"

    def chat(self, message: str, thread_id: str = "default") -> str:
        """Send one message through the graph and return the final response."""
        result = self.graph.invoke(
            {"messages": [HumanMessage(content=message)], "user_id": self.user_id},
            config={"configurable": {"thread_id": f"{self.user_id}:{thread_id}"}},
        )
        response = result["messages"][-1].content
        if isinstance(response, list):
            response = "\n".join(
                item.get("text", str(item)) if isinstance(item, dict) else str(item)
                for item in response
            )
        self.memory.log(
            self.user_id,
            "advisor_response",
            {"question": message[:2000], "response": str(response)[:5000]},
        )
        return str(response)
