"""Fallback evidence: Tavily web search when configured, else a second offline corpus."""
import requests

from .models import Chunk, Hit

TAVILY_URL = "https://api.tavily.com/search"


def tavily_search(query: str, k: int, api_key: str, timeout: int = 15) -> list[Hit]:
    response = requests.post(
        TAVILY_URL,
        headers={"Authorization": f"Bearer {api_key}"},
        json={"query": query, "max_results": k, "search_depth": "basic"},
        timeout=timeout,
    )
    response.raise_for_status()
    hits = []
    for number, item in enumerate(response.json().get("results", [])[:k]):
        content = (item.get("content") or "").strip()
        if not content:
            continue
        url = item.get("url", "")
        hits.append(Hit(Chunk(chunk_id=f"web-{number}", doc_id=url, title=item.get("title") or url,
                              source=url, text=content, origin="web"),
                        float(item.get("score") or 0.0)))
    return hits


class FallbackSearch:
    def __init__(self, offline_index=None, tavily_key: str | None = None, use_web: bool = True):
        self.offline_index = offline_index
        self.tavily_key = tavily_key if use_web else None
        self.last_error = ""

    def search(self, query: str, k: int = 4):
        """Return (hits, provider) with provider in tavily | offline | none."""
        self.last_error = ""
        if self.tavily_key:
            try:
                hits = tavily_search(query, k, self.tavily_key)
                if hits:
                    return hits, "tavily"
            except Exception as error:  # no network, bad key, quota: drop to offline
                self.last_error = f"{type(error).__name__}: {error}"
        if self.offline_index is not None:
            return self.offline_index.search(query, k), "offline"
        return [], "none"
