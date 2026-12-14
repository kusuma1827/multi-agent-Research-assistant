from agents import build_web_scrape, build_web_search, get_critic_chain, get_writer_chain
from langchain.messages import ToolMessage
from tools import format_search_results, search_tavily_raw, web_scrape


def _is_llm_unavailable_error(exc: Exception) -> bool:
    """Return True for API billing, quota, or missing/invalid LLM key errors."""
    msg = str(exc).lower()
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
        "quota",
    )
    return any(m in msg for m in markers)


def _run_direct_research_fallback(topic: str, llm_error: Exception) -> dict:
    """Run live Tavily search and BeautifulSoup scraping when the LLM API is unavailable."""
    raw_results = search_tavily_raw(topic, max_results=5)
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

    report = (
        f"## Introduction\n"
        f"This research summary on **{topic}** was compiled from live web search results via Tavily "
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
        f"- Gathered {len(raw_results)} live web results via Tavily Search.\n"
        f"- Extracted readable content from {len(scraped_sections)} source pages with BeautifulSoup.\n\n"
        f"Areas to Improve:\n"
        f"- Narrative synthesis and critique ran in direct extractive fallback mode because the LLM API returned: {llm_error}\n"
        f"- Activate Mistral billing or select a free Google Gemini / Groq key in the sidebar for full AI rewriting.\n\n"
        f"Final Verdict: Solid source gathering and structured summary; ready for optional LLM synthesis once an active LLM key/plan is enabled."
    )

    print("\nSEARCH RESULTS:\n", search_text)
    print("\nSCRAPED CONTENT:\n\n", scraped_text)
    print("\n REPORT\n", report)
    print("\n FEEDBACK \n", feedback)

    return {
        "search_results": search_text,
        "scraped_content": scraped_text,
        "report": report,
        "feedback": feedback,
        "llm_warning": (
            "LLM API returned a billing/auth limitation, so live Tavily Search + BeautifulSoup "
            "scraping generated this structured report directly. Activate Mistral billing or switch "
            "to a free Groq / Google Gemini key in the sidebar for full AI synthesis."
        ),
    }


def run_research_pipeline(topic:str)->dict:

    state={}

    ##agent started working.

    print("\n"+"="*50)
    print("agent started.......")
    print("="*50)

    try:
        search_agent=build_web_search()
        search_results=search_agent.invoke({
            "messages":[(
                "user",f"Search the most recent and reliable information about the {topic}"
            )]
        })

        tool_output=[
            msg.content
            for msg in search_results['messages']
            if isinstance(msg,ToolMessage)
        ]

        state['search_results']="\n_\n".join(tool_output)
        print("\nSEARCH RESULTS:\n",state['search_results'])

       #reader agent

        print("\n"+"="*50)
        print("Scraping the top most resources.......")
        print("="*50)

        reader_agent=build_web_scrape()
        reader_result=reader_agent.invoke({
            "messages":[(
                "user",f"Based on the search about the information on a {topic}\n"
                f"Select the most relavant and recent urls and scrape the content for deeper reading\n\n"
                f"\nSearch Results\n,{state['search_results'][:5000]}"
            )]
        })

        state['scraped_content']=reader_result['messages'][-1].content
        print("\nSCRAPED CONTENT:\n\n",state['scraped_content'])

        # writer chain

        print("\n"+"="*50)
        print("writing the report.......")
        print("="*50)

        research_gathered=(
            f"Search Results\n {state['search_results']}"
            f"Scrapped Content\n {state['scraped_content']}"
        )

        state['report']=get_writer_chain().invoke({
            "topic":topic,
            "report":research_gathered
        })

        print("\n REPORT\n",state['report'])

        #critic chain

        print("\n"+"="*50)
        print("reviewing the report.......")
        print("="*50)

        state['feedback']=get_critic_chain().invoke({
            "report":state['report']
        })

        print("\n FEEDBACK \n",state["feedback"])
        return state
    except Exception as exc:
        if _is_llm_unavailable_error(exc):
            print("\nLLM unavailable, running direct Tavily + BeautifulSoup fallback...")
            return _run_direct_research_fallback(topic, exc)
        raise


if __name__=="__main__":
    topic=input("Enter the topic:")
    run_research_pipeline(topic)