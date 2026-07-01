"""
graph.py
--------
The core agent logic, built as a LangGraph StateGraph with 3 nodes:

    plan_queries  -> the LLM breaks the topic into 3-4 focused search queries
    collect_info  -> we run each query through DuckDuckGo and gather results
    summarize     -> the LLM reads everything collected and writes a report

State flows through the graph as a single dict (ResearchState), with each
node reading what it needs and adding new keys for the next node.

    topic ──▶ [plan_queries] ──▶ queries ──▶ [collect_info] ──▶ raw_results
                                                                    │
                                                                    ▼
                                                            [summarize]
                                                                    │
                                                                    ▼
                                                                report
"""

from typing import TypedDict, Annotated
import operator

from langgraph.graph import StateGraph, END
from langchain_core.messages import HumanMessage, SystemMessage

from src.tools import search_web, format_results_for_llm


class ResearchState(TypedDict):
    topic: str
    queries: list[str]
    raw_results: Annotated[list[str], operator.add]  # accumulates across queries
    report: str
    log: Annotated[list[str], operator.add]  # progress messages for the UI


def build_graph(llm):
    """
    Construct and compile the LangGraph app for a given LLM instance.
    Passing the llm in (rather than importing it globally) means the same
    graph-building code works whether you picked Groq or Google Gemini.
    """

    def plan_queries(state: ResearchState) -> dict:
        """Ask the LLM to turn a broad topic into specific search queries."""
        prompt = (
            "You are a research planning assistant. Given a topic, produce "
            "3 to 4 specific, diverse web search queries that together would "
            "give a thorough understanding of the topic. "
            "Return ONLY the queries, one per line, no numbering, no extra text."
        )
        response = llm.invoke(
            [
                SystemMessage(content=prompt),
                HumanMessage(content=f"Topic: {state['topic']}"),
            ]
        )
        queries = [q.strip("-* \t") for q in response.content.splitlines() if q.strip()]
        queries = queries[:4] if queries else [state["topic"]]
        return {
            "queries": queries,
            "log": [f"Planned {len(queries)} search queries."],
        }

    def collect_info(state: ResearchState) -> dict:
        """Run every planned query through the search tool and collect results."""
        formatted_blocks = []
        log_lines = []
        for query in state["queries"]:
            results = search_web(query, max_results=5)
            formatted_blocks.append(format_results_for_llm(query, results))
            log_lines.append(f"Searched: \"{query}\" ({len(results)} results)")
        return {"raw_results": formatted_blocks, "log": log_lines}

    def summarize(state: ResearchState) -> dict:
        """Feed all collected search content back to the LLM to synthesize a report."""
        combined_sources = "\n\n".join(state["raw_results"])
        prompt = (
            "You are a research analyst. Using ONLY the search results provided "
            "below, write a clear, well-organized summary report on the topic. "
            "Structure it with:\n"
            "1. A short 2-3 sentence overview\n"
            "2. Key findings as bullet points\n"
            "3. A brief 'Sources' section listing the URLs used\n"
            "If the search results are insufficient, say so honestly instead "
            "of making things up."
        )
        response = llm.invoke(
            [
                SystemMessage(content=prompt),
                HumanMessage(
                    content=(
                        f"Topic: {state['topic']}\n\n"
                        f"Search results:\n{combined_sources}"
                    )
                ),
            ]
        )
        return {"report": response.content, "log": ["Report generated."]}

    graph = StateGraph(ResearchState)
    graph.add_node("plan_queries", plan_queries)
    graph.add_node("collect_info", collect_info)
    graph.add_node("summarize", summarize)

    graph.set_entry_point("plan_queries")
    graph.add_edge("plan_queries", "collect_info")
    graph.add_edge("collect_info", "summarize")
    graph.add_edge("summarize", END)

    return graph.compile()


def run_research(topic: str, llm) -> ResearchState:
    """Convenience wrapper: build the graph and run it end-to-end for a topic."""
    app = build_graph(llm)
    initial_state: ResearchState = {
        "topic": topic,
        "queries": [],
        "raw_results": [],
        "report": "",
        "log": [],
    }
    return app.invoke(initial_state)