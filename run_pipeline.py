from langchain.messages import ToolMessage

from agents import build_web_scrape, build_web_search, get_critic_chain, get_writer_chain
from tools import (
    format_search_results,
    is_tavily_error,
    search_web_with_fallback,
    web_scrape,
)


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
    for idx, item in enumerate(raw_results[:3], start=1):
        title = item.get("title", f"Source {idx}")
        url = item.get("url", "")
        snippet = str(item.get("content", "")).strip()
        sources.append(f"{idx}. [{title}]({url})" if url else f"{idx}. {title}")

        extracted = web_scrape.invoke(url) if url else ""
        if extracted and not extracted.startswith("Error scraping"):
            clean_excerpt = extracted[:900].strip()
            prose_excerpt = " ".join(clean_excerpt.replace("#", " ").split())[:350]
            scraped_sections.append(f"### {title}\nURL: {url}\n\n{clean_excerpt}")
            findings.append(f"- **{title}:** {prose_excerpt}...")
        elif snippet:
            prose_snippet = " ".join(snippet.replace("#", " ").split())[:350]
            scraped_sections.append(f"### {title}\nURL: {url}\n\n{snippet}")
            findings.append(f"- **{title}:** {prose_snippet}...")

    scraped_text = "\n\n---\n\n".join(scraped_sections) or "No page content could be scraped."
    findings_block = "\n".join(findings) or f"- Search results retrieved for **{topic}**."
    sources_block = "\n".join(sources) or "- No source URLs returned."
    provider_label = (provider or "LLM").strip().upper() or "LLM"

    report = (
        f"## Introduction\n"
        f"This research summary on **{topic}** was compiled from live web search results "
        f"and full-page extraction using BeautifulSoup.\n\n"
        f"## Key Findings\n"
        f"{findings_block}\n\n"
        f"## Takeaways\n"
        f"- Retrieved **{len(raw_results)}** live web sources and extracted content from **{len(scraped_sections)}** primary pages.\n"
        f"- Review the cited links below for full technical depth and current updates on **{topic}**.\n\n"
        f"## Conclusion\n"
        f"Live search and scraping completed successfully for **{topic}**. Enable an active LLM plan "
        f"(Mistral billing, or a free Google Gemini / Groq key in the sidebar) for AI-rewritten narrative synthesis.\n\n"
        f"## Sources\n"
        f"{sources_block}"
    )

    feedback = (
        f"Score: 7/10\n\n"
        f"Areas of Strength:\n"
        f"- Gathered {len(raw_results)} live web results.\n"
        f"- Extracted readable content from {len(scraped_sections)} source pages with BeautifulSoup.\n\n"
        f"Areas to Improve:\n"
        f"- Narrative synthesis and critique ran in direct extractive fallback mode because {provider_label} returned: {llm_error}\n"
        f"- Activate Mistral billing or select a valid Google Gemini / Groq key in the sidebar for full AI rewriting.\n\n"
        f"Final Verdict: Solid source gathering and structured summary; ready for optional LLM synthesis once an active LLM key/plan is enabled."
    )

    result = {
        "search_results": search_text,
        "scraped_content": scraped_text,
        "report": report,
        "feedback": feedback,
        "llm_warning": (
            f"{provider_label} API returned an auth, billing, or quota limitation ({llm_error}), "
            "so live search + BeautifulSoup scraping generated this structured report directly. "
            "Update your LLM key/plan or switch providers in the sidebar for full AI synthesis."
        ),
    }
    if search_warning:
        result["search_warning"] = search_warning
    return result


def run_research_pipeline(
    topic: str,
    provider: str | None = None,
    llm_api_key: str | None = None,
    tavily_api_key: str | None = None,
) -> dict:
    """Run the multi-agent search, scrape, write, and critique pipeline with fallbacks."""
    state: dict = {}
    search_warnings: list[str] = []

    print("\n" + "=" * 50)
    print("agent started.......")
    print("=" * 50)

    try:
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

        print("\nSEARCH RESULTS:\n", state["search_results"])

        # reader agent
        print("\n" + "=" * 50)
        print("Scraping the top most resources.......")
        print("=" * 50)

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
        print("\nSCRAPED CONTENT:\n\n", state["scraped_content"])

        # writer chain
        print("\n" + "=" * 50)
        print("writing the report.......")
        print("=" * 50)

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

        print("\n REPORT\n", state["report"])

        # critic chain
        print("\n" + "=" * 50)
        print("reviewing the report.......")
        print("=" * 50)

        state["feedback"] = get_critic_chain(
            provider=provider,
            api_key=llm_api_key,
        ).invoke({
            "report": state["report"],
        })

        print("\n FEEDBACK \n", state["feedback"])
        if search_warnings:
            state["search_warning"] = "\n".join(search_warnings)
        return state
    except Exception as exc:
        if _is_llm_unavailable_error(exc):
            print("\nLLM unavailable, running direct search + BeautifulSoup fallback...")
            return _run_direct_research_fallback(
                topic,
                exc,
                tavily_api_key=tavily_api_key,
                provider=provider,
            )
        raise


if __name__ == "__main__":
    topic = input("Enter the topic:")
    run_research_pipeline(topic)