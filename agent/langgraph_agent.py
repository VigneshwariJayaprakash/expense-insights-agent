"""
LangGraph agentic workflow — 3 tools: RAG retrieval, anomaly flagging, summary generation.
"""

import os
import json
from typing import Annotated, TypedDict

from langchain_core.messages import HumanMessage, AIMessage, ToolMessage
from langchain_openai import ChatOpenAI
from langchain_core.tools import tool
from langgraph.graph import StateGraph, END
from langgraph.graph.message import add_messages
from langgraph.prebuilt import ToolNode

from agent.vector_store import semantic_search
from agent.schemas import AgentQuery, AgentResponse


# ─── State ────────────────────────────────────────────────────────────────────

class AgentState(TypedDict):
    messages: Annotated[list, add_messages]
    query_metadata: dict  # carries account_id, date filters, etc.


# ─── Tools ────────────────────────────────────────────────────────────────────

@tool
def rag_retrieval(query: str, top_k: int = 10) -> str:
    """
    Retrieve the most semantically relevant transactions from ChromaDB
    for a given natural language query. Use for spend trend questions,
    top merchants, category breakdowns, and general lookup.
    """
    hits = semantic_search(query, top_k=top_k)
    if not hits:
        return "No relevant transactions found."

    lines = [f"Found {len(hits)} relevant transactions:\n"]
    for i, hit in enumerate(hits, 1):
        m = hit["metadata"]
        lines.append(
            f"{i}. [{m.get('date')}] {m.get('merchant')} ({m.get('category')}) "
            f"— ${m.get('amount'):.2f} | {m.get('cardholder')} "
            f"{'⚠️ FLAGGED' if m.get('flagged') else ''}"
        )

    lines.append(f"\nTotal shown: {len(hits)} records")
    return "\n".join(lines)


@tool
def anomaly_flagging(query: str, threshold_multiplier: float = 2.5) -> str:
    """
    Detect and surface unusual or anomalous spend patterns from transaction data.
    Use when the user asks about suspicious charges, outliers, spikes, or flagged transactions.
    Retrieves flagged transactions and computes deviation from category averages.
    """
    # Retrieve flagged transactions specifically
    hits = semantic_search(
        f"unusual anomalous flagged suspicious spike {query}",
        top_k=20,
    )

    flagged = [h for h in hits if h["metadata"].get("flagged")]
    normal = [h for h in hits if not h["metadata"].get("flagged")]

    if not flagged:
        return "No anomalous transactions detected in the retrieved results for this query."

    # Compute category averages from normal transactions
    cat_amounts: dict[str, list[float]] = {}
    for h in normal:
        cat = h["metadata"].get("category", "Unknown")
        amt = h["metadata"].get("amount", 0)
        cat_amounts.setdefault(cat, []).append(amt)

    cat_avg = {cat: sum(amts) / len(amts) for cat, amts in cat_amounts.items()}

    lines = [f"⚠️  Anomaly Report — {len(flagged)} flagged transaction(s):\n"]
    for i, h in enumerate(flagged, 1):
        m = h["metadata"]
        cat = m.get("category", "Unknown")
        amt = m.get("amount", 0)
        avg = cat_avg.get(cat)
        deviation = f" ({amt / avg:.1f}x above category avg)" if avg else ""
        lines.append(
            f"{i}. [{m.get('date')}] {m.get('merchant')} ({cat}) "
            f"— ${amt:.2f}{deviation}\n"
            f"   Cardholder: {m.get('cardholder')} | Similarity: {h['similarity']}"
        )

    return "\n".join(lines)


@tool
def summary_generator(query: str, top_k: int = 30) -> str:
    """
    Generate a structured plain-English summary of spend patterns,
    category totals, or month-over-month trends. Use for high-level
    reporting questions like 'What is our top expense category?' or
    'Summarize Q2 spending'.
    """
    hits = semantic_search(query, top_k=top_k)
    if not hits:
        return "Not enough data to generate a summary."

    # Aggregate by category
    cat_totals: dict[str, float] = {}
    cat_counts: dict[str, int] = {}
    cardholders: set[str] = set()
    flagged_count = 0

    for h in hits:
        m = h["metadata"]
        cat = m.get("category", "Unknown")
        amt = float(m.get("amount", 0))
        if amt > 0:
            cat_totals[cat] = round(cat_totals.get(cat, 0) + amt, 2)
            cat_counts[cat] = cat_counts.get(cat, 0) + 1
        cardholders.add(m.get("cardholder", ""))
        if m.get("flagged"):
            flagged_count += 1

    sorted_cats = sorted(cat_totals.items(), key=lambda x: x[1], reverse=True)
    total_spend = sum(cat_totals.values())

    lines = [
        f"📊 Spend Summary — {len(hits)} transactions analyzed\n",
        f"Total Spend: ${total_spend:,.2f}",
        f"Cardholders: {len(cardholders)}",
        f"Flagged Anomalies: {flagged_count}\n",
        "Top Categories:",
    ]
    for cat, total in sorted_cats[:5]:
        pct = (total / total_spend * 100) if total_spend else 0
        count = cat_counts.get(cat, 0)
        lines.append(f"  • {cat}: ${total:,.2f} ({pct:.1f}%) — {count} transactions")

    return "\n".join(lines)


# ─── Graph ────────────────────────────────────────────────────────────────────

TOOLS = [rag_retrieval, anomaly_flagging, summary_generator]


def build_agent():
    llm = ChatOpenAI(
        model=os.getenv("LLM_MODEL", "gpt-4o-mini"),
        temperature=0,
        api_key=os.getenv("OPENAI_API_KEY"),
    ).bind_tools(TOOLS)

    tool_node = ToolNode(TOOLS)

    def should_continue(state: AgentState):
        last = state["messages"][-1]
        if hasattr(last, "tool_calls") and last.tool_calls:
            return "tools"
        return END

    def call_model(state: AgentState):
        system = (
            "You are an Expense Insights Agent for Amex corporate cards. "
            "You help finance teams analyze transaction data, detect anomalies, "
            "and understand spend patterns. Always cite specific amounts and dates. "
            "Use the available tools to answer questions — prefer rag_retrieval for "
            "specific lookups, anomaly_flagging for suspicious activity, and "
            "summary_generator for high-level overviews. Be concise and data-driven."
        )
        messages = [{"role": "system", "content": system}] + state["messages"]
        response = llm.invoke(messages)
        return {"messages": [response]}

    graph = StateGraph(AgentState)
    graph.add_node("agent", call_model)
    graph.add_node("tools", tool_node)
    graph.set_entry_point("agent")
    graph.add_conditional_edges("agent", should_continue)
    graph.add_edge("tools", "agent")

    return graph.compile()


# Singleton
_agent = None


def get_agent():
    global _agent
    if _agent is None:
        _agent = build_agent()
    return _agent


def run_agent(query: AgentQuery) -> AgentResponse:
    """Run the agent and return a structured response."""
    agent = get_agent()
    result = agent.invoke({
        "messages": [HumanMessage(content=query.question)],
        "query_metadata": {
            "account_id": query.account_id,
            "date_from": str(query.date_from) if query.date_from else None,
            "date_to": str(query.date_to) if query.date_to else None,
        },
    })

    last_message = result["messages"][-1]
    answer = last_message.content if hasattr(last_message, "content") else str(last_message)

    # Extract tool used from message history
    tool_used = "none"
    for msg in result["messages"]:
        if hasattr(msg, "tool_calls") and msg.tool_calls:
            tool_used = msg.tool_calls[0]["name"]
            break

    return AgentResponse(
        answer=answer,
        tool_used=tool_used,
        sources=[],
    )
