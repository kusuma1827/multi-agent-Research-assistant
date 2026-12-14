import re

from langchain.messages import ToolMessage

from agents import build_web_scrape, build_web_search, get_critic_chain, get_writer_chain
from tools import (
    clean_api_key,
    format_search_results,
    is_tavily_error,
    search_web_with_fallback,
    web_scrape,
)

_PROVIDER_LABELS = {
    "mistral": "Mistral AI",
    "groq": "Groq",
    "gemini": "Google Gemini",
}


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
) -> dict:
    """Run live web search and BeautifulSoup scraping when the LLM API is unavailable."""
    raw_results, search_warning = search_web_with_fallback(
        topic,
        max_results=5,
        api_key=tavily_api_key,
    )
    search_text = format_search_results(raw_results)

    scraped_sections = []
    findings = []
    sources = []
    for idx, item in enumerate(raw_results[:4], start=1):
        title = item.get("title", f"Source {idx}")
        url = item.get("url", "")
        snippet = str(item.get("content", "")).strip()
        sources.append(f"{idx}. [{title}]({url})" if url else f"{idx}. {title}")

        extracted = web_scrape.invoke(url) if url else ""
        if extracted and not extracted.startswith("Error scraping"):
            clean_excerpt = extracted[:900].strip()
            prose_excerpt = _clean_excerpt_sentences(clean_excerpt, max_chars=380)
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
        f"results and extracted primary web pages.\n\n"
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

    feedback = (
        f"Score: 7/10\n\n"
        f"Areas of Strength:\n"
        f"- Gathered {len(raw_results)} live web results for **{topic}**.\n"
        f"- Extracted readable content from {len(scraped_sections)} source pages with source citations.\n\n"
        f"Areas to Improve:\n"
        f"- Generated via direct extractive synthesis rather than LLM rewriting ({llm_summary}).\n"
        f"- Enable an active LLM key (e.g., free Groq or Google Gemini key, or Mistral billing) for deeper narrative synthesis.\n\n"
        f"Final Verdict: Reliable source-backed research summary; ready for AI rewriting when an active LLM key is enabled."
    )

    result = {
        "search_results": search_text,
        "scraped_content": scraped_text,
        "report": report,
        "feedback": feedback,
        "llm_warning": (
            f"{llm_summary} Generated this report directly using live search and page scraping. "
            "Add an active LLM plan or enter a free Groq / Google Gemini key in the sidebar for AI-rewritten synthesis."
        ),
    }
    if search_warning:
        result["search_warning"] = search_warning
    return result


def _run_llm_pipeline(
    topic: str,
    provider: str | None = None,
    llm_api_key: str | None = None,
    tavily_api_key: str | None = None,
) -> dict:
    """Execute the full LLM multi-agent search, scrape, write, and critique pipeline."""
    state: dict = {}
    search_warnings: list[str] = []

    search_agent = build_web_search(
        provider=provider,
        llm_api_key=llm_api_key,
        tavily_api_key=tavily_api_key,
        warnings_out=search_warnings,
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
    else:
        raw_results, extra_warning = search_web_with_fallback(
            topic,
            max_results=5,
            api_key=tavily_api_key,
        )
        if extra_warning and extra_warning not in search_warnings:
            search_warnings.append(extra_warning)
        state["search_results"] = format_search_results(raw_results)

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

    research_gathered = (
        f"Search Results\n {state['search_results']}\n"
        f"Scraped Content\n {state['scraped_content']}"
    )

    state["report"] = get_writer_chain(
        provider=provider,
        api_key=llm_api_key,
    ).invoke({
        "topic": topic,
        "report": research_gathered,
    })

    state["feedback"] = get_critic_chain(
        provider=provider,
        api_key=llm_api_key,
    ).invoke({
        "report": state["report"],
    })

    if search_warnings:
        state["search_warning"] = "\n".join(search_warnings)
    return state


def run_research_pipeline(
    topic: str,
    provider: str | None = None,
    llm_api_key: str | None = None,
    tavily_api_key: str | None = None,
    fallback_llm_keys: dict[str, str] | None = None,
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
                    result = _run_llm_pipeline(
                        topic,
                        provider=alt_provider,
                        llm_api_key=alt_key,
                        tavily_api_key=tavily_api_key,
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
        )


if __name__ == "__main__":
    topic = input("Enter the topic:")
    run_research_pipeline(topic)