"""
tools.py
--------
Defines the tools the agent can use to "collect" information.

We use DuckDuckGo Search because it is completely free and needs NO API
key at all (unlike Google Programmable Search, which needs both an API
key and a Search Engine ID). This keeps the project runnable with just
the Google + Groq keys you already have, which are used purely for the
LLM reasoning/summarization steps.
"""

from ddgs import DDGS


def search_web(query: str, max_results: int = 5) -> list[dict]:
    """
    Run a web search and return a clean list of results.

    Each result dict has: title, href (url), body (snippet).
    We call DDGS directly (rather than only the LangChain wrapper) so we
    get structured fields we can format nicely in the UI and pass to the
    summarizer with clear source attribution.
    """
    try:
        with DDGS() as ddgs:
            results = list(ddgs.text(query, max_results=max_results))
        return results
    except Exception as exc:  # noqa: BLE001 - surface any search failure to caller
        return [{"title": "Search error", "href": "", "body": str(exc)}]


def format_results_for_llm(query: str, results: list[dict]) -> str:
    """Turn raw search results into a readable text block for the LLM prompt."""
    if not results:
        return f"### Query: {query}\nNo results found.\n"

    lines = [f"### Query: {query}"]
    for i, r in enumerate(results, start=1):
        title = r.get("title", "Untitled")
        href = r.get("href", "")
        body = r.get("body", "")
        lines.append(f"{i}. **{title}**\n   Source: {href}\n   {body}")
    return "\n".join(lines)