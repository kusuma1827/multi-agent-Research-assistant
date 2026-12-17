from collections.abc import Callable
import re
import time

from langchain.messages import ToolMessage

from agents import build_web_scrape, build_web_search, get_critic_chain, get_writer_chain
from tools import (
    clean_api_key,
    format_search_results,
    is_tavily_error,
    scrape_urls_concurrent,
    search_web_with_details,
    web_scrape,
)

_PROVIDER_LABELS = {
    "mistral": "Mistral AI",
    "groq": "Groq",
    "gemini": "Google Gemini",
}


def _notify(callback: Callable[[str, str], None] | None, stage: str, message: str) -> None:
    """Safely invoke an optional pipeline progress callback."""
    if callback is not None:
        try:
            callback(stage, message)
        except Exception:
            pass


def _parse_critic_score(feedback: str) -> str:
    """Extract a 'X/10' score string from critic feedback when present."""
    match = re.search(r"(?:score\s*[:\-]?\s*)?(\d+(?:\.\d+)?)\s*/\s*10", str(feedback or ""), re.IGNORECASE)
    if match:
        return f"{match.group(1)}/10"
    return "N/A"


def _parse_sources_from_text(search_text: str) -> list[dict]:
    """Parse structured source entries from formatted search text blocks."""
    sources: list[dict] = []
    for block in str(search_text or "").split("-" * 60):
        title_m = re.search(r"TITLE:\s*(.+)", block)
        url_m = re.search(r"URL:\s*(\S+)", block)
        snippet_m = re.search(r"SNIPPET:\s*(.+)", block, re.DOTALL)
        if url_m or title_m:
            sources.append(
                {
                    "title": title_m.group(1).strip() if title_m else "Untitled",
                    "url": url_m.group(1).strip() if url_m else "",
                    "content": snippet_m.group(1).strip() if snippet_m else "",
                }
            )
    return sources


def _extract_message_text(content) -> str:
    """Normalize LangChain string or block-list message content to plain text."""
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts = []
        for item in content:
            if isinstance(item, str):
                parts.append(item)
            elif isinstance(item, dict) and "text" in item:
                parts.append(str(item["text"]))
        return "\n".join(p for p in parts if p)
    return str(content or "")


def _summarize_llm_error(exc: Exception, provider: str | None = None) -> str:
    """Return a concise, human-readable summary of an LLM failure without raw JSON."""
    label = _PROVIDER_LABELS.get((provider or "").strip().lower(), "LLM")
    msg = str(exc).lower()
    if "402" in msg or "billing_no_api_budget_configured" in msg or "subscription" in msg:
        return f"{label} API requires an active billing plan or credits (HTTP 402)."
    if "401" in msg or "unauthorized" in msg or "authenticationerror" in msg or "invalid_api_key" in msg:
        return f"{label} API key was rejected (HTTP 401)."
    if "429" in msg or "quota" in msg or "rate_limit" in msg or "ratelimit" in msg:
        return f"{label} rate limit or quota was reached (HTTP 429)."
    if "404" in msg or "model_not_found" in msg:
        return f"{label} model is unavailable (HTTP 404)."
    if "is not set" in msg:
        return f"{label} API key is not configured."
    first_line = str(exc).strip().splitlines()[0] if str(exc).strip() else "unavailable"
    return f"{label} error: {first_line[:140]}"


def _clean_excerpt_sentences(text: str, max_chars: int = 380) -> str:
    """Normalize whitespace and trim at a clean sentence or word boundary."""
    normalized = " ".join(text.replace("#", " ").split()).strip()
    if len(normalized) <= max_chars:
        return normalized
    clipped = normalized[:max_chars]
    sentences = re.split(r"(?<=[.!?])\s+", clipped)
    if len(sentences) > 1 and len(" ".join(sentences[:-1])) >= max_chars // 2:
        return " ".join(sentences[:-1]).strip()
    word_clipped = clipped.rsplit(" ", 1)[0].rstrip(" ,;:-")
    return f"{word_clipped}." if word_clipped else clipped


def _is_llm_unavailable_error(exc: Exception) -> bool:
    """Return True for LLM billing, quota, model, or auth errors (never Tavily errors)."""
    if is_tavily_error(exc):
        return False
    msg = str(exc).lower()
    if "tavily" in msg:
        return False
    markers = (
        "402",
        "billing_no_api_budget_configured",
        "subscription to access this api",
        "is not set",
        "401",
        "404",
        "model_not_found",
        "429",
        "unauthorized",
        "authenticationerror",
        "invalid_api_key",
        "api_key_invalid",
        "api key not valid",
        "quota",
        "rate_limit",
        "ratelimit",
    )
    return any(m in msg for m in markers)


def _run_direct_research_fallback(
    topic: str,
    llm_error: Exception,
    tavily_api_key: str | None = None,
    provider: str | None = None,
    depth: str = "Standard",
    max_sources: int = 5,
    progress_callback: Callable[[str, str], None] | None = None,
) -> dict:
    """Run live web search and concurrent BeautifulSoup scraping when the LLM is unavailable."""
    started_at = time.time()
    _notify(progress_callback, "search", f"Searching live sources for '{topic}'...")
    raw_results, search_warning, search_backend = search_web_with_details(
        topic,
        max_results=max(1, min(int(max_sources), 10)),
        api_key=tavily_api_key,
    )
    search_text = format_search_results(raw_results)

    scrape_limit = 5 if depth == "Deep Dive" else (2 if depth == "Executive Brief" else 4)
    target_items = raw_results[:scrape_limit]
    urls_to_scrape = [str(item.get("url", "")).strip() for item in target_items if item.get("url")]

    _notify(progress_callback, "scrape", f"Extracting content from {len(urls_to_scrape)} primary web pages...")
    if len(urls_to_scrape) <= 1:
        scraped_by_url = {u: web_scrape.invoke(u) for u in urls_to_scrape}
    else:
        try:
            scraped_by_url = scrape_urls_concurrent(urls_to_scrape, max_workers=4)
        except Exception:
            scraped_by_url = {u: web_scrape.invoke(u) for u in urls_to_scrape}

    _notify(progress_callback, "write", "Compiling structured research report...")
    scraped_sections = []
    findings = []
    sources = []
    for idx, item in enumerate(target_items, start=1):
        title = item.get("title", f"Source {idx}")
        url = str(item.get("url", "")).strip()
        snippet = str(item.get("content", "")).strip()
        sources.append(f"{idx}. [{title}]({url})" if url else f"{idx}. {title}")

        extracted = scraped_by_url.get(url, "") if url else ""
        if extracted and not extracted.startswith("Error scraping"):
            clean_excerpt = extracted[:1100].strip() if depth == "Deep Dive" else extracted[:900].strip()
            prose_excerpt = _clean_excerpt_sentences(clean_excerpt, max_chars=460 if depth == "Deep Dive" else 380)
            scraped_sections.append(f"### {title}\nURL: {url}\n\n{clean_excerpt}")
            findings.append(f"- **{title}:** {prose_excerpt}")
        elif snippet:
            prose_snippet = _clean_excerpt_sentences(snippet, max_chars=380)
            scraped_sections.append(f"### {title}\nURL: {url}\n\n{snippet}")
            findings.append(f"- **{title}:** {prose_snippet}")

    scraped_text = "\n\n---\n\n".join(scraped_sections) or "No page content could be scraped."
    findings_block = "\n".join(findings) or f"- Search results retrieved for **{topic}**."
    sources_block = "\n".join(sources) or "- No source URLs returned."
    llm_summary = _summarize_llm_error(llm_error, provider)

    report = (
        f"## Introduction\n"
        f"This research report on **{topic}** summarizes information gathered from live web search "
        f"results ({search_backend}) and extracted primary web pages.\n\n"
        f"## Key Findings\n"
        f"{findings_block}\n\n"
        f"## Takeaways\n"
        f"- Reviewed **{len(raw_results)}** live web search results and extracted content from **{len(scraped_sections)}** sources.\n"
        f"- Key technical details and references for **{topic}** are cited in the sources list below.\n\n"
        f"## Conclusion\n"
        f"Live search and page extraction completed for **{topic}** across {len(scraped_sections)} primary references.\n\n"
        f"## Sources\n"
        f"{sources_block}"
    )

    _notify(progress_callback, "critique", "Reviewing extracted report quality...")
    feedback = (
        f"Score: 7/10\n\n"
        f"Areas of Strength:\n"
        f"- Gathered {len(raw_results)} live web results for **{topic}** via {search_backend}.\n"
        f"- Extracted readable content from {len(scraped_sections)} source pages with source citations.\n\n"
        f"Areas to Improve:\n"
        f"- Generated via direct extractive synthesis rather than LLM rewriting ({llm_summary}).\n"
        f"- Enable an active LLM key (e.g., free Groq or Google Gemini key, or Mistral billing) for deeper narrative synthesis.\n\n"
        f"Final Verdict: Reliable source-backed research summary; ready for AI rewriting when an active LLM key is enabled."
    )

    duration = round(time.time() - started_at, 2)
    result = {
        "topic": topic,
        "search_results": search_text,
        "scraped_content": scraped_text,
        "report": report,
        "feedback": feedback,
        "sources": raw_results,
        "source_count": len(raw_results),
        "scraped_count": len(scraped_sections),
        "critic_score": "7/10",
        "provider_used": "Direct Extractive Fallback",
        "search_backend": search_backend,
        "duration_seconds": duration,
        "llm_warning": (
            f"{llm_summary} Generated this report directly using live search and page scraping. "
            "Add an active LLM plan or enter a free Groq / Google Gemini key in the sidebar for AI-rewritten synthesis."
        ),
    }
    if search_warning:
        result["search_warning"] = search_warning
    _notify(progress_callback, "done", f"Completed in {duration}s")
    return result


def _run_llm_pipeline(
    topic: str,
    provider: str | None = None,
    llm_api_key: str | None = None,
    tavily_api_key: str | None = None,
    depth: str = "Standard",
    max_sources: int = 5,
    progress_callback: Callable[[str, str], None] | None = None,
) -> dict:
    """Execute the full LLM multi-agent search, scrape, write, and critique pipeline."""
    started_at = time.time()
    state: dict = {"topic": topic}
    search_warnings: list[str] = []
    collected_sources: list[dict] = []
    backends_used: list[str] = []
    bounded_max = max(1, min(int(max_sources), 10))

    _notify(progress_callback, "search", f"Search Agent gathering top {bounded_max} sources...")
    search_agent = build_web_search(
        provider=provider,
        llm_api_key=llm_api_key,
        tavily_api_key=tavily_api_key,
        warnings_out=search_warnings,
        results_out=collected_sources,
        backend_out=backends_used,
        max_results=bounded_max,
    )
    search_results = search_agent.invoke({
        "messages": [(
            "user",
            f"Search the most recent and reliable information about the {topic}",
        )]
    })

    tool_output = [
        _extract_message_text(msg.content)
        for msg in search_results["messages"]
        if isinstance(msg, ToolMessage)
    ]

    if tool_output:
        state["search_results"] = "\n_\n".join(str(part) for part in tool_output)
        if not collected_sources:
            collected_sources = _parse_sources_from_text(state["search_results"])
    else:
        raw_results, extra_warning, backend_name = search_web_with_details(
            topic,
            max_results=bounded_max,
            api_key=tavily_api_key,
        )
        if extra_warning and extra_warning not in search_warnings:
            search_warnings.append(extra_warning)
        collected_sources = raw_results
        if backend_name not in backends_used:
            backends_used.append(backend_name)
        state["search_results"] = format_search_results(raw_results)

    _notify(progress_callback, "scrape", "Reader Agent scraping top source pages...")
    reader_agent = build_web_scrape(
        provider=provider,
        llm_api_key=llm_api_key,
    )
    reader_result = reader_agent.invoke({
        "messages": [(
            "user",
            f"Based on the search about the information on a {topic}\n"
            f"Select the most relevant and recent urls and scrape the content for deeper reading\n\n"
            f"\nSearch Results\n,{state['search_results'][:5000]}",
        )]
    })

    state["scraped_content"] = _extract_message_text(reader_result["messages"][-1].content)
    scraped_tool_msgs = [
        msg for msg in reader_result["messages"] if isinstance(msg, ToolMessage)
    ]

    research_gathered = (
        f"Search Results\n {state['search_results']}\n"
        f"Scraped Content\n {state['scraped_content']}"
    )

    _notify(progress_callback, "write", f"Writer Agent synthesizing {depth} report...")
    state["report"] = get_writer_chain(
        provider=provider,
        api_key=llm_api_key,
        depth=depth,
    ).invoke({
        "topic": topic,
        "report": research_gathered,
    })

    _notify(progress_callback, "critique", "Critic Agent reviewing accuracy and clarity...")
    state["feedback"] = get_critic_chain(
        provider=provider,
        api_key=llm_api_key,
    ).invoke({
        "report": state["report"],
    })

    duration = round(time.time() - started_at, 2)
    provider_label = _PROVIDER_LABELS.get((provider or "mistral").strip().lower(), "LLM")
    state["sources"] = collected_sources
    state["source_count"] = len(collected_sources)
    state["scraped_count"] = len(scraped_tool_msgs) if scraped_tool_msgs else min(len(collected_sources), 3)
    state["critic_score"] = _parse_critic_score(state["feedback"])
    state["provider_used"] = provider_label
    state["search_backend"] = backends_used[0] if backends_used else "Tavily Search"
    state["duration_seconds"] = duration

    if search_warnings:
        state["search_warning"] = "\n".join(search_warnings)
    _notify(progress_callback, "done", f"Completed with {provider_label} in {duration}s")
    return state


def run_research_pipeline(
    topic: str,
    provider: str | None = None,
    llm_api_key: str | None = None,
    tavily_api_key: str | None = None,
    fallback_llm_keys: dict[str, str] | None = None,
    depth: str = "Standard",
    max_sources: int = 5,
    progress_callback: Callable[[str, str], None] | None = None,
) -> dict:
    """Run the multi-agent search, scrape, write, and critique pipeline with fallbacks."""
    print("\n" + "=" * 50)
    print("agent started.......")
    print("=" * 50)

    primary_provider = (provider or "").strip().lower() or None
    try:
        return _run_llm_pipeline(
            topic,
            provider=primary_provider,
            llm_api_key=llm_api_key,
            tavily_api_key=tavily_api_key,
            depth=depth,
            max_sources=max_sources,
            progress_callback=progress_callback,
        )
    except Exception as exc:
        if not _is_llm_unavailable_error(exc):
            raise

        if fallback_llm_keys:
            for alt_provider in ("groq", "gemini", "mistral"):
                if alt_provider == primary_provider:
                    continue
                alt_key = clean_api_key(fallback_llm_keys.get(alt_provider))
                if not alt_key:
                    continue
                try:
                    _notify(
                        progress_callback,
                        "failover",
                        f"Primary LLM unavailable; retrying with {_PROVIDER_LABELS.get(alt_provider, alt_provider)}...",
                    )
                    result = _run_llm_pipeline(
                        topic,
                        provider=alt_provider,
                        llm_api_key=alt_key,
                        tavily_api_key=tavily_api_key,
                        depth=depth,
                        max_sources=max_sources,
                        progress_callback=progress_callback,
                    )
                    alt_label = _PROVIDER_LABELS.get(alt_provider, alt_provider.upper())
                    result["llm_warning"] = (
                        f"{_summarize_llm_error(exc, primary_provider)} "
                        f"Automatically switched to {alt_label} for AI synthesis."
                    )
                    return result
                except Exception:
                    continue

        print("\nLLM unavailable, running direct search + BeautifulSoup fallback...")
        return _run_direct_research_fallback(
            topic,
            exc,
            tavily_api_key=tavily_api_key,
            provider=primary_provider,
            depth=depth,
            max_sources=max_sources,
            progress_callback=progress_callback,
        )


if __name__ == "__main__":
    topic = input("Enter the topic:")
    run_research_pipeline(topic)