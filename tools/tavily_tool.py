import logging
import os

from dotenv import load_dotenv
from tavily import TavilyClient

load_dotenv(override=False)

logger = logging.getLogger(__name__)

_client: TavilyClient | None = None
_client_api_key: str | None = None


def _get_client() -> TavilyClient | None:
    """Lazily initialize and reuse the Tavily client without import-time failures."""
    global _client, _client_api_key

    api_key = os.getenv("TAVILY_API_KEY", "").strip()
    if not api_key:
        return None

    if _client is None or _client_api_key != api_key:
        _client = TavilyClient(api_key=api_key)
        _client_api_key = api_key

    return _client


def tavily_search(query: str) -> str:
    client = _get_client()
    if client is None:
        return (
            "Hotel search error: TAVILY_API_KEY is missing. "
            "Please add it to your environment variables or .env file."
        )

    try:
        response = client.search(
            query=query,
            max_results=5,
        )
    except Exception as exc:
        logger.error("Tavily search failed (%s).", type(exc).__name__)
        return (
            "Hotel search is temporarily unavailable due to an external search error. "
            "Please try again later."
        )

    raw_results = response.get("results", []) if isinstance(response, dict) else []
    if not raw_results:
        return "No hotel search results found for this request."

    results = []

    for i, r in enumerate(raw_results, 1):
        title = r.get("title", "Unknown")
        url = r.get("url", "")
        snippet = r.get("content", "").strip()

        if len(snippet) > 300:
            snippet = snippet[:300].rsplit(" ", 1)[0] + "..."

        results.append(
            f"{i}. **{title}**\n   {url}\n   {snippet}"
        )

    return "\n\n".join(results)
