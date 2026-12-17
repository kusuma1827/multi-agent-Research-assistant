from concurrent.futures import ThreadPoolExecutor
import os
from html import unescape
import re
from urllib.parse import parse_qs, quote, urlparse

from bs4 import BeautifulSoup
from dotenv import load_dotenv
from langchain.tools import tool
import requests
from tavily import TavilyClient
from tavily.errors import (
    BadRequestError,
    ForbiddenError,
    InvalidAPIKeyError,
    MissingAPIKeyError,
    UsageLimitExceededError,
)

load_dotenv()

_PLACEHOLDER_KEYS = {
    "",
    "configured",
    "none",
    "null",
    "undefined",
    "your_tavily_api_key",
    "your_mistral_api_key",
    "your_groq_api_key",
    "your_gemini_api_key",
}
_REQUEST_HEADERS = {
    "User-Agent": (
        "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
        "AppleWebKit/537.36 (KHTML, like Gecko) Chrome/124.0.0.0 Safari/537.36"
    )
}


def clean_api_key(value: str | None) -> str:
    """Normalize an API key and drop surrounding quotes, Bearer prefix, or placeholders."""
    if not value:
        return ""
    cleaned = str(value).strip()
    while len(cleaned) >= 2 and cleaned[0] == cleaned[-1] and cleaned[0] in ('"', "'"):
        cleaned = cleaned[1:-1].strip()
    if cleaned.lower().startswith("bearer "):
        cleaned = cleaned[7:].strip()
    lowered = cleaned.lower()
    if lowered in _PLACEHOLDER_KEYS or lowered.startswith("enter "):
        return ""
    return cleaned


def is_tavily_error(exc: Exception) -> bool:
    """Return True when exc originated from the Tavily client or API."""
    seen: set[int] = set()
    cur: BaseException | None = exc
    while cur is not None and id(cur) not in seen:
        seen.add(id(cur))
        if isinstance(
            cur,
            (
                InvalidAPIKeyError,
                MissingAPIKeyError,
                ForbiddenError,
                UsageLimitExceededError,
                BadRequestError,
            ),
        ):
            return True
        if type(cur).__module__.startswith("tavily"):
            return True
        cur = cur.__cause__ or cur.__context__
    return False


def _search_tavily_client(query: str, max_results: int, api_key: str) -> list[dict]:
    """Call TavilyClient explicitly; empty string enters keyless mode without reading env."""
    tavily = TavilyClient(api_key=api_key)
    results = tavily.search(query=query, max_results=max_results)
    return results.get("results", [])


def _unwrap_ddg_url(href: str) -> str:
    """Extract the target URL from DuckDuckGo redirect links."""
    if href.startswith("//"):
        href = "https:" + href
    parsed = urlparse(href)
    if "duckduckgo.com" in parsed.netloc and parsed.path.startswith("/l/"):
        target = parse_qs(parsed.query).get("uddg", [])
        if target:
            return target[0]
    return href


def _search_duckduckgo_html(query: str, max_results: int = 5) -> list[dict]:
    """Fallback public web search via DuckDuckGo HTML endpoint."""
    response = requests.post(
        "https://html.duckduckgo.com/html/",
        data={"q": query},
        headers=_REQUEST_HEADERS,
        timeout=10,
    )
    response.raise_for_status()
    soup = BeautifulSoup(response.text, "html.parser")
    results: list[dict] = []
    for item in soup.select(".result"):
        link = item.select_one(".result__a")
        if not link:
            continue
        href = _unwrap_ddg_url(str(link.get("href", "")).strip())
        if not href.startswith(("http://", "https://")):
            continue
        snippet_el = item.select_one(".result__snippet")
        snippet = snippet_el.get_text(" ", strip=True) if snippet_el else ""
        results.append(
            {
                "title": link.get_text(" ", strip=True) or "Untitled",
                "url": href,
                "content": snippet,
            }
        )
        if len(results) >= max_results:
            break
    if not results:
        raise RuntimeError("DuckDuckGo HTML search returned no usable results.")
    return results


def _search_wikipedia(query: str, max_results: int = 5) -> list[dict]:
    """Fallback reference search via Wikipedia OpenSearch/Query API."""
    response = requests.get(
        "https://en.wikipedia.org/w/api.php",
        params={
            "action": "query",
            "list": "search",
            "srsearch": query,
            "srlimit": max_results,
            "format": "json",
            "utf8": 1,
        },
        headers={"User-Agent": "MultiAgentResearchAssistant/1.0"},
        timeout=10,
    )
    response.raise_for_status()
    hits = response.json().get("query", {}).get("search", [])
    results: list[dict] = []
    for hit in hits[:max_results]:
        title = str(hit.get("title", "Untitled"))
        raw_snippet = unescape(str(hit.get("snippet", "")))
        clean_snippet = re.sub(r"<[^>]+>", "", raw_snippet).strip()
        results.append(
            {
                "title": title,
                "url": f"https://en.wikipedia.org/wiki/{quote(title.replace(' ', '_'))}",
                "content": clean_snippet,
            }
        )
    if not results:
        raise RuntimeError("Wikipedia search returned no results.")
    return results


def search_tavily_raw(
    query: str,
    max_results: int = 5,
    api_key: str | None = None,
) -> list[dict]:
    """Run a Tavily search and return the raw result dictionaries."""
    resolved_key = clean_api_key(
        api_key if api_key is not None else os.getenv("TAVILY_API_KEY")
    )
    if not resolved_key:
        raise ValueError("TAVILY_API_KEY is not set.")
    return _search_tavily_client(query=query, max_results=max_results, api_key=resolved_key)


def search_web_with_details(
    query: str,
    max_results: int = 5,
    api_key: str | None = None,
) -> tuple[list[dict], str | None, str]:
    """Search with Tavily first, then public fallbacks, returning (results, warning, backend)."""
    resolved_key = clean_api_key(
        api_key if api_key is not None else os.getenv("TAVILY_API_KEY")
    )
    warning: str | None = None

    if resolved_key:
        try:
            results = _search_tavily_client(query, max_results, resolved_key)
            if results:
                return results, None, "Tavily Search"
            warning = (
                "Tavily search returned no results for the configured key; "
                "using fallback public web search."
            )
        except Exception as exc:
            warning = (
                f"Configured TAVILY_API_KEY was rejected or unavailable ({exc}). "
                "Please update TAVILY_API_KEY in the sidebar or Streamlit Secrets. "
                "Using fallback public web search."
            )
    else:
        warning = (
            "TAVILY_API_KEY is not configured; using fallback public web search."
        )

    fallback_errors: list[str] = []
    for name, fn in (
        ("Tavily keyless", lambda: _search_tavily_client(query, max_results, "")),
        ("DuckDuckGo", lambda: _search_duckduckgo_html(query, max_results)),
        ("Wikipedia", lambda: _search_wikipedia(query, max_results)),
    ):
        try:
            results = fn()
            if results:
                return results, warning, name
        except Exception as fb_exc:
            fallback_errors.append(f"{name}: {fb_exc}")

    detail = "; ".join(fallback_errors) or "no search backends succeeded"
    raise RuntimeError(f"{warning} Fallback search also failed ({detail}).")


def search_web_with_fallback(
    query: str,
    max_results: int = 5,
    api_key: str | None = None,
) -> tuple[list[dict], str | None]:
    """Search with configured Tavily key first, then fall back to public/keyless search."""
    results, warning, _ = search_web_with_details(
        query=query,
        max_results=max_results,
        api_key=api_key,
    )
    return results, warning


def validate_tavily_key(api_key: str | None) -> tuple[bool, str]:
    """Verify a Tavily API key against the read-only /usage endpoint."""
    resolved = clean_api_key(api_key)
    if not resolved:
        return False, "TAVILY_API_KEY is not configured."
    try:
        response = requests.get(
            "https://api.tavily.com/usage",
            headers={"Authorization": f"Bearer {resolved}"},
            timeout=8,
        )
        if response.status_code == 200:
            return True, "Tavily API key is valid."
        detail = ""
        try:
            payload = response.json()
            if isinstance(payload, dict):
                detail = str(
                    (payload.get("detail") or {}).get("error")
                    or payload.get("error")
                    or payload.get("detail")
                    or ""
                )
        except Exception:
            detail = response.text.strip()[:200]
        reason = f": {detail}" if detail else ""
        return False, f"Tavily rejected the key (HTTP {response.status_code}{reason})."
    except Exception as exc:
        return False, f"Could not verify Tavily key: {exc}"


def format_search_results(results: list[dict]) -> str:
    """Format search results into readable text blocks."""
    out = []
    for r in results:
        out.append(
            f"TITLE: {r.get('title', 'Untitled')}\n\n"
            f"URL: {r.get('url', '')}\n\n"
            f"SNIPPET:\n{str(r.get('content', ''))[:300]}\n"
            f"{'-'*60}"
        )
    return "\n\n".join(out)


def create_web_search_tool(
    api_key: str | None = None,
    warnings_out: list[str] | None = None,
    results_out: list[dict] | None = None,
    backend_out: list[str] | None = None,
    max_results: int = 5,
):
    """Create a per-run web_search tool bound to an explicit key, warnings, and metadata."""

    @tool("web_search")
    def _bound_web_search(query: str) -> str:
        """Searches the most recent and reliable information about a topic and returns the urls, title and snippets"""
        results, warning, backend = search_web_with_details(
            query=query,
            max_results=max_results,
            api_key=api_key,
        )
        if warning and warnings_out is not None and warning not in warnings_out:
            warnings_out.append(warning)
        if results_out is not None:
            existing_urls = {str(item.get("url", "")) for item in results_out}
            for item in results:
                if str(item.get("url", "")) not in existing_urls:
                    results_out.append(item)
                    existing_urls.add(str(item.get("url", "")))
        if backend_out is not None and backend not in backend_out:
            backend_out.append(backend)
        return format_search_results(results)

    return _bound_web_search


@tool
def web_search(query: str) -> str:
    """Searches the most recent and reliable information about a topic and returns the urls, title and snippets"""
    results, _ = search_web_with_fallback(query=query, max_results=5)
    return format_search_results(results)


def _scrape_wikipedia_summary(url: str) -> str:
    """Fetch a clean summary from Wikipedia's REST API when HTML scraping is blocked."""
    parsed = urlparse(url)
    if "wikipedia.org" not in parsed.netloc or not parsed.path.startswith("/wiki/"):
        return ""
    title = parsed.path[len("/wiki/"):].strip("/")
    if not title:
        return ""
    summary_url = f"https://{parsed.netloc}/api/rest_v1/page/summary/{title}"
    resp = requests.get(
        summary_url,
        timeout=8,
        headers={"User-Agent": "MultiAgentResearchAssistant/1.0"},
    )
    resp.raise_for_status()
    data = resp.json()
    return str(data.get("extract") or "").strip()


@tool
def web_scrape(url: str) -> str:
    """Scrapes the urls and extract the information in reading format for deeper reading"""
    try:
        response = requests.get(url, timeout=8, headers=_REQUEST_HEADERS)
        response.raise_for_status()
        soup = BeautifulSoup(response.text, "html.parser")
        for tag in soup(["nav", "header", "footer", "script", "style", "noscript", "aside", "form", "svg"]):
            tag.decompose()
        text = soup.get_text(separator=" ", strip=True)[:3000]
        if text:
            return text
        wiki_text = _scrape_wikipedia_summary(url)
        if wiki_text:
            return wiki_text[:3000]
        return f"Error scraping {url}: empty page content"
    except Exception as err:
        try:
            wiki_text = _scrape_wikipedia_summary(url)
            if wiki_text:
                return wiki_text[:3000]
        except Exception:
            pass
        return f"Error scraping {url}: {err}"


def scrape_urls_concurrent(urls: list[str], max_workers: int = 4) -> dict[str, str]:
    """Scrape a list of URLs concurrently while preserving order and error resilience."""
    clean_urls = [u for u in urls if u]
    if not clean_urls:
        return {}
    worker_count = max(1, min(max_workers, len(clean_urls)))
    with ThreadPoolExecutor(max_workers=worker_count) as pool:
        results = list(pool.map(web_scrape.invoke, clean_urls))
    return dict(zip(clean_urls, results))

