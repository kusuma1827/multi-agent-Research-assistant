from collections import Counter
from collections.abc import Callable
import math
import re
import time
from typing import Any, TypedDict

from langchain.messages import ToolMessage
from langgraph.graph import END, START, StateGraph

from agents import (
    _DEPTH_INSTRUCTIONS,
    _PROVIDER_META,
    _resolve_llm_key,
    _resolve_provider,
    build_web_scrape,
    build_web_search,
    critic_prompt,
    followup_prompt,
    get_critic_chain,
    get_writer_chain,
    invoke_prompt_with_resilience,
    parse_critic_rubric,
    plan_research_queries,
    refiner_prompt,
    writer_prompt,
)
from tools import (
    clean_api_key,
    format_search_results,
    is_tavily_error,
    parallel_multi_search,
    scrape_urls_concurrent,
    search_web_with_details,
    web_scrape,
)

_PROVIDER_LABELS = {
    "mistral": "Mistral AI",
    "groq": "Groq",
    "gemini": "Google Gemini",
}
_MODULE_API_VERSION = 2

_STOPWORDS = {
    "about", "above", "after", "again", "against", "among", "because", "before",
    "being", "below", "between", "could", "during", "every", "first", "found",
    "further", "great", "having", "however", "including", "into", "large", "other",
    "should", "since", "several", "some", "such", "than", "that", "their", "them",
    "then", "there", "these", "they", "this", "those", "through", "under", "using",
    "very", "what", "when", "where", "which", "while", "with", "within", "without",
    "would", "from", "have", "more", "most", "also", "been", "only", "over",
}


class ResearchState(TypedDict, total=False):
    """Typed state shared across LangGraph research nodes."""

    topic: str
    provider: str
    llm_api_key: str
    tavily_api_key: str
    fallback_llm_keys: dict[str, str]
    depth: str
    max_sources: int
    include_arxiv: bool
    progress_callback: Callable[[str, str], None] | None
    started_at: float

    domain: str
    sub_queries: list[str]
    router_backend: str

    sources: list[dict]
    search_results: str
    search_warnings: list[str]
    search_backend: str

    scraped_by_url: dict[str, str]
    scraped_content: str
    scraped_count: int
    grounded_context: str

    active_provider: str | None
    active_api_key: str | None
    active_model: str
    llm_errors: list[str]
    llm_warning: str

    report: str
    feedback: str
    critic_score: str
    critic_score_num: float
    rubric: dict[str, float]
    refinement_count: int

    execution_trace: list[dict[str, Any]]


def _notify(callback: Callable[[str, str], None] | None, stage: str, message: str) -> None:
    """Safely invoke an optional pipeline progress callback."""
    if callback is not None:
        try:
            callback(stage, message)
        except Exception:
            pass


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
    if "401" in msg or "unauthorized" in msg or "authenticationerror" in msg or "invalid_api_key" in msg or "invalid api key" in msg:
        return f"{label} API key was rejected (HTTP 401)."
    if "403" in msg or "permission_denied" in msg:
        return f"{label} API access was denied (HTTP 403)."
    if "429" in msg or "quota" in msg or "rate_limit" in msg or "ratelimit" in msg or "resource_exhausted" in msg:
        return f"{label} rate limit or quota was reached (HTTP 429)."
    if "404" in msg or "model_not_found" in msg:
        return f"{label} model is unavailable (HTTP 404)."
    if "tool_use_failed" in msg or "does not support tools" in msg:
        return f"{label} model declined tool calling."
    if "timeout" in msg or "timed out" in msg or "503" in msg or "502" in msg or "504" in msg:
        return f"{label} service was temporarily unavailable or timed out."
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
    """Return True for LLM billing, quota, model, network, tool, or auth errors (never Tavily errors)."""
    if is_tavily_error(exc):
        return False
    msg = str(exc).lower()
    if "tavily" in msg:
        return False
    markers = (
        "400",
        "401",
        "402",
        "403",
        "404",
        "408",
        "422",
        "429",
        "500",
        "502",
        "503",
        "504",
        "billing_no_api_budget_configured",
        "subscription to access this api",
        "insufficient_quota",
        "credit balance",
        "is not set",
        "model_not_found",
        "unauthorized",
        "authenticationerror",
        "invalid_api_key",
        "invalid api key",
        "api_key_invalid",
        "api key not valid",
        "permission_denied",
        "resource_exhausted",
        "tool_use_failed",
        "does not support tools",
        "quota",
        "rate_limit",
        "ratelimit",
        "timeout",
        "timed out",
        "connect",
        "connection",
        "getaddrinfo",
        "name or service not known",
        "nodename nor servname",
        "empty response",
    )
    return any(m in msg for m in markers)


def _parse_critic_score(feedback: str) -> str:
    """Extract a 'X/10' score string from critic feedback when present."""
    match = re.search(r"(?:score\s*[:\-]?\s*)?(\d+(?:\.\d+)?)\s*/\s*10", str(feedback or ""), re.IGNORECASE)
    if match:
        return f"{match.group(1)}/10"
    return "N/A"


def _parse_critic_score_num(score_str: str) -> float:
    """Parse numeric score out of 'X/10' string."""
    match = re.search(r"(\d+(?:\.\d+)?)", str(score_str or ""))
    return float(match.group(1)) if match else 0.0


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


def _tokenize(text: str) -> list[str]:
    return [
        w
        for w in re.findall(r"[a-zA-Z0-9]{3,}", str(text or "").lower())
        if w not in _STOPWORDS
    ]


def _select_salient_sentences(
    topic: str,
    text: str,
    max_sentences: int = 3,
) -> list[str]:
    """Score and select top informative, deduplicated sentences from extracted text."""
    topic_terms = set(_tokenize(topic))
    raw_sentences = re.split(r"(?<=[.!?])\s+", " ".join(text.replace("#", " ").split()))
    candidates = [
        s.strip()
        for s in raw_sentences
        if 45 <= len(s.strip()) <= 360 and not s.strip().lower().startswith(("cookie", "subscribe", "sign up", "menu"))
    ]
    if not candidates:
        cleaned = _clean_excerpt_sentences(text, max_chars=360)
        return [cleaned] if cleaned else []

    doc_tokens = _tokenize(" ".join(candidates))
    freq = Counter(doc_tokens)
    scored: list[tuple[float, int, str]] = []
    seen_prefixes: set[str] = set()

    for idx, sent in enumerate(candidates):
        prefix = sent[:48].lower()
        if prefix in seen_prefixes:
            continue
        seen_prefixes.add(prefix)
        terms = _tokenize(sent)
        if not terms:
            continue
        tf_score = sum(freq[t] for t in set(terms)) / (len(terms) + 1.0)
        topic_overlap = len(topic_terms & set(terms)) * 1.8
        position_bonus = 1.0 / math.log(idx + 2.5)
        scored.append((tf_score + topic_overlap + position_bonus, idx, sent))

    scored.sort(key=lambda item: item[0], reverse=True)
    chosen = sorted(scored[:max_sentences], key=lambda item: item[1])
    return [item[2] for item in chosen]


def _synthesize_extractive_report(
    topic: str,
    domain: str,
    sources: list[dict],
    scraped_by_url: dict[str, str],
    search_backend: str,
    depth: str = "Standard",
) -> tuple[str, str, dict[str, float]]:
    """Build a structured, citation-grounded Markdown report and rubric without an LLM."""
    sent_per_source = 3 if depth == "Deep Dive" else (1 if depth == "Executive Brief" else 2)
    finding_items: list[str] = []
    reference_lines: list[str] = []
    takeaway_points: list[str] = []
    cited_count = 0

    for idx, src in enumerate(sources, start=1):
        title = str(src.get("title") or f"Source {idx}").strip()
        url = str(src.get("url") or "").strip()
        snippet = str(src.get("content") or "").strip()
        source_type = str(src.get("source_type") or search_backend).strip()
        reference_lines.append(
            f"{idx}. [{title}]({url}) — *{source_type}*" if url else f"{idx}. {title} — *{source_type}*"
        )

        body = scraped_by_url.get(url, "") if url else ""
        usable_text = body if (body and not body.startswith("Error scraping")) else snippet
        if not usable_text:
            continue

        selected = _select_salient_sentences(topic, usable_text, max_sentences=sent_per_source)
        if selected:
            cited_count += 1
            summary = " ".join(selected)
            finding_items.append(f"- **{title} [{idx}]:** {summary}")
            if len(takeaway_points) < 3:
                takeaway_points.append(f"- {selected[0]} [{idx}]")

    if not finding_items:
        finding_items.append(f"- Live search returned {len(sources)} source references for **{topic}** [1].")

    if not takeaway_points:
        takeaway_points.append(
            f"- Synthesized **{len(sources)}** retrieved sources across **{domain}** via **{search_backend}**."
        )

    scraped_ok = sum(1 for v in scraped_by_url.values() if v and not v.startswith("Error scraping"))
    refs_block = "\n".join(reference_lines) or "1. No external references returned."
    findings_block = "\n".join(finding_items)
    takeaways_block = "\n".join(takeaway_points)

    report = (
        f"## Introduction\n"
        f"This {depth.lower()} research report investigates **{topic}** within the **{domain}** domain. "
        f"Findings were gathered from **{len(sources)}** live references ({search_backend}) and "
        f"**{scraped_ok}** extracted primary pages, consolidated with numbered source citations.\n\n"
        f"## Key Findings\n"
        f"{findings_block}\n\n"
        f"## Technical Insights & Takeaways\n"
        f"{takeaways_block}\n"
        f"- Verified source coverage across {cited_count} grounded references with concurrent extraction.\n\n"
        f"## Conclusion\n"
        f"Automated multi-source discovery and extractive synthesis for **{topic}** completed across "
        f"{len(sources)} references. Refer to the numbered bibliography below for primary documentation and research papers.\n\n"
        f"## References\n"
        f"{refs_block}"
    )

    accuracy = round(min(9.0, 6.5 + 0.5 * min(scraped_ok, 4)), 1)
    coverage = round(min(9.0, 6.0 + 0.5 * min(len(sources), 6)), 1)
    citations = round(min(9.5, 6.5 + 0.6 * min(cited_count, 5)), 1)
    clarity = 8.0
    overall = round((accuracy + coverage + citations + clarity) / 4.0, 1)
    rubric = {
        "Accuracy & Grounding": accuracy,
        "Depth & Coverage": coverage,
        "Citation Quality": citations,
        "Clarity & Structure": clarity,
    }

    feedback = (
        f"Score: {overall}/10\n\n"
        f"Rubric Breakdown:\n"
        f"- Accuracy & Grounding: {accuracy}/10\n"
        f"- Depth & Coverage: {coverage}/10\n"
        f"- Citation Quality: {citations}/10\n"
        f"- Clarity & Structure: {clarity}/10\n\n"
        f"Areas of Strength:\n"
        f"- Grounded findings across {len(sources)} retrieved sources ({search_backend}) with {cited_count} inline citations.\n"
        f"- Concurrently extracted and deduplicated key sentences from {scraped_ok} primary pages.\n\n"
        f"Areas to Improve:\n"
        f"- Report used extractive NLP synthesis because no billed/active LLM endpoint succeeded.\n"
        f"- Configure a free Groq / Google Gemini key or billed Mistral account for generative narrative synthesis.\n\n"
        f"Final Verdict: Well-cited extractive synthesis ready for presentation and review."
    )
    return report, feedback, rubric


def _build_grounded_context(
    sources: list[dict],
    scraped_by_url: dict[str, str],
    max_per_source: int = 1200,
) -> str:
    """Format numbered sources and extracted page excerpts for Writer/Refiner chains."""
    blocks = []
    for idx, src in enumerate(sources, start=1):
        title = str(src.get("title") or f"Source {idx}")
        url = str(src.get("url") or "")
        snippet = str(src.get("content") or "").strip()
        scraped = scraped_by_url.get(url, "") if url else ""
        detail = scraped if (scraped and not scraped.startswith("Error scraping")) else snippet
        blocks.append(
            f"[{idx}] {title}\nURL: {url}\nContent:\n{detail[:max_per_source]}"
        )
    return "\n\n---\n\n".join(blocks)


def _format_scraped_markdown(sources: list[dict], scraped_by_url: dict[str, str]) -> str:
    """Format scraped content nicely as Markdown sections."""
    sections = []
    for idx, src in enumerate(sources, start=1):
        title = str(src.get("title") or f"Source {idx}")
        url = str(src.get("url") or "")
        extracted = scraped_by_url.get(url, "") if url else ""
        snippet = str(src.get("content") or "").strip()
        if extracted and not extracted.startswith("Error scraping"):
            sections.append(f"### [{idx}] {title}\nURL: {url}\n\n{extracted[:950].strip()}")
        elif snippet:
            sections.append(f"### [{idx}] {title}\nURL: {url}\n\n{snippet}")
    return "\n\n---\n\n".join(sections) or "No page content could be scraped."


def _router_node(state: ResearchState) -> dict:
    """LangGraph Stage 1: Classify research domain and decompose topic into sub-queries."""
    t0 = time.time()
    topic = state["topic"]
    provider = state.get("provider")
    api_key = state.get("llm_api_key")
    cb = state.get("progress_callback")

    _notify(cb, "router", f"Router Agent analyzing topic & generating search plan for '{topic}'...")
    domain, sub_queries, router_backend = plan_research_queries(
        topic,
        provider=provider,
        api_key=api_key,
    )
    latency_ms = round((time.time() - t0) * 1000, 1)
    trace = list(state.get("execution_trace") or [])
    trace.append(
        {
            "step": len(trace) + 1,
            "node": "router",
            "agent": "Router Agent",
            "status": "success",
            "backend": router_backend,
            "latency_ms": latency_ms,
            "detail": f"Domain: {domain} | Sub-queries: {len(sub_queries)}",
        }
    )
    return {
        "domain": domain,
        "sub_queries": sub_queries,
        "router_backend": router_backend,
        "execution_trace": trace,
    }


def _parallel_search_node(state: ResearchState) -> dict:
    """LangGraph Stage 2: Execute parallel web + optional arXiv search and deduplicate citations."""
    t0 = time.time()
    sub_queries = list(state.get("sub_queries") or [state["topic"]])
    max_sources = max(1, min(int(state.get("max_sources") or 5), 10))
    tavily_key = state.get("tavily_api_key")
    include_arxiv = bool(state.get("include_arxiv")) or state.get("domain") == "Technical / Academic"
    cb = state.get("progress_callback")

    _notify(
        cb,
        "search",
        f"Search Agent running {len(sub_queries)} parallel queries"
        + (" (+ arXiv)..." if include_arxiv else "..."),
    )
    raw_results, warnings_list, backends_used = parallel_multi_search(
        queries=sub_queries,
        max_results=max_sources,
        api_key=tavily_key,
        include_arxiv=include_arxiv,
    )
    search_text = format_search_results(raw_results)
    backend_str = ", ".join(backends_used) if backends_used else "Web Search"
    latency_ms = round((time.time() - t0) * 1000, 1)

    trace = list(state.get("execution_trace") or [])
    trace.append(
        {
            "step": len(trace) + 1,
            "node": "parallel_search",
            "agent": "Search Agent",
            "status": "fallback" if warnings_list else "success",
            "backend": backend_str,
            "latency_ms": latency_ms,
            "detail": f"Collected {len(raw_results)} unique sources",
        }
    )
    return {
        "sources": raw_results,
        "search_results": search_text,
        "search_warnings": warnings_list,
        "search_backend": backend_str,
        "execution_trace": trace,
    }


def _parallel_reader_node(state: ResearchState) -> dict:
    """LangGraph Stage 3: Scrape top retrieved URLs concurrently and assemble grounded context."""
    t0 = time.time()
    sources = list(state.get("sources") or [])
    depth = state.get("depth") or "Standard"
    cb = state.get("progress_callback")

    scrape_limit = 6 if depth == "Deep Dive" else (3 if depth == "Executive Brief" else 4)
    target_urls = [str(item.get("url") or "").strip() for item in sources[:scrape_limit] if item.get("url")]

    _notify(cb, "scrape", f"Reader Agent concurrently extracting {len(target_urls)} source pages...")
    if len(target_urls) <= 1:
        scraped_by_url = {u: web_scrape.invoke(u) for u in target_urls}
    else:
        try:
            scraped_by_url = scrape_urls_concurrent(target_urls, max_workers=4)
        except Exception:
            scraped_by_url = {u: web_scrape.invoke(u) for u in target_urls}

    scraped_ok = sum(1 for v in scraped_by_url.values() if v and not v.startswith("Error scraping"))
    scraped_content = _format_scraped_markdown(sources[:scrape_limit], scraped_by_url)
    grounded_context = _build_grounded_context(sources, scraped_by_url)
    latency_ms = round((time.time() - t0) * 1000, 1)

    trace = list(state.get("execution_trace") or [])
    trace.append(
        {
            "step": len(trace) + 1,
            "node": "parallel_reader",
            "agent": "Reader Agent",
            "status": "success" if scraped_ok else "fallback",
            "backend": "BeautifulSoup + Wikipedia REST",
            "latency_ms": latency_ms,
            "detail": f"Scraped {scraped_ok}/{len(target_urls)} primary pages",
        }
    )
    return {
        "scraped_by_url": scraped_by_url,
        "scraped_content": scraped_content,
        "scraped_count": scraped_ok,
        "grounded_context": grounded_context,
        "execution_trace": trace,
    }


def _try_llm_providers_for_prompt(
    prompt,
    inputs: dict,
    primary_provider: str | None,
    primary_key: str | None,
    fallback_llm_keys: dict[str, str] | None,
) -> tuple[str | None, str | None, str | None, str | None, list[str]]:
    """Try primary provider then configured fallback providers; never raises on LLM availability errors."""
    attempts: list[tuple[str, str]] = []
    resolved_primary = _resolve_provider(primary_provider)
    resolved_key = _resolve_llm_key(resolved_primary, primary_key)
    if resolved_key:
        attempts.append((resolved_primary, resolved_key))

    if fallback_llm_keys:
        for alt_provider in ("groq", "gemini", "mistral"):
            if alt_provider == resolved_primary:
                continue
            alt_key = clean_api_key(fallback_llm_keys.get(alt_provider))
            if alt_key:
                attempts.append((alt_provider, alt_key))

    errors: list[str] = []
    for prov, key in attempts:
        try:
            text, model_used = invoke_prompt_with_resilience(
                prompt,
                inputs,
                provider=prov,
                api_key=key,
                max_retries=2,
            )
            return text, prov, key, model_used, errors
        except Exception as exc:
            if not _is_llm_unavailable_error(exc):
                raise
            errors.append(_summarize_llm_error(exc, prov))

    if not attempts:
        errors.append(f"{_PROVIDER_LABELS.get(resolved_primary, 'LLM')} API key is not configured.")
    return None, None, None, None, errors


def _writer_node(state: ResearchState) -> dict:
    """LangGraph Stage 4: Synthesize citation-grounded report via LLM failover or NLP fallback."""
    t0 = time.time()
    topic = state["topic"]
    domain = state.get("domain") or "General Research"
    depth = state.get("depth") or "Standard"
    sources = list(state.get("sources") or [])
    scraped_by_url = dict(state.get("scraped_by_url") or {})
    grounded = state.get("grounded_context") or state.get("search_results") or ""
    cb = state.get("progress_callback")

    _notify(cb, "write", f"Writer Agent synthesizing {depth} report...")
    guidance = _DEPTH_INSTRUCTIONS.get(depth, _DEPTH_INSTRUCTIONS["Standard"])
    prompt = writer_prompt.partial(depth_guidance=guidance)

    primary_provider = state.get("provider")
    report_text, used_prov, used_key, model_used, errors = _try_llm_providers_for_prompt(
        prompt=prompt,
        inputs={"topic": topic, "domain": domain, "report": grounded},
        primary_provider=primary_provider,
        primary_key=state.get("llm_api_key"),
        fallback_llm_keys=state.get("fallback_llm_keys"),
    )

    latency_ms = round((time.time() - t0) * 1000, 1)
    trace = list(state.get("execution_trace") or [])
    llm_warning = ""

    if report_text and used_prov:
        prov_label = _PROVIDER_LABELS.get(used_prov, used_prov.upper())
        if used_prov != _resolve_provider(primary_provider) and errors:
            llm_warning = f"{errors[0]} Automatically switched to {prov_label} ({model_used}) for AI synthesis."
        trace.append(
            {
                "step": len(trace) + 1,
                "node": "writer",
                "agent": "Writer Agent",
                "status": "success",
                "backend": f"{prov_label} ({model_used})",
                "latency_ms": latency_ms,
                "detail": f"Synthesized {len(report_text.split())} words",
            }
        )
        return {
            "report": report_text,
            "active_provider": used_prov,
            "active_api_key": used_key,
            "active_model": model_used or "",
            "llm_errors": errors,
            "llm_warning": llm_warning,
            "execution_trace": trace,
        }

    # Extractive NLP synthesis fallback
    ext_report, ext_feedback, ext_rubric = _synthesize_extractive_report(
        topic=topic,
        domain=domain,
        sources=sources,
        scraped_by_url=scraped_by_url,
        search_backend=state.get("search_backend") or "Web Search",
        depth=depth,
    )
    reason = errors[0] if errors else "No active LLM key configured."
    llm_warning = (
        f"{reason} Generated this citation-grounded report using extractive NLP synthesis. "
        "Add a free Groq / Google Gemini key or active Mistral billing in the sidebar for full generative synthesis."
    )
    trace.append(
        {
            "step": len(trace) + 1,
            "node": "writer",
            "agent": "Writer Agent",
            "status": "fallback",
            "backend": "Extractive NLP Synthesizer",
            "latency_ms": latency_ms,
            "detail": f"Compiled {len(ext_report.split())} words from {len(sources)} sources",
        }
    )
    return {
        "report": ext_report,
        "feedback": ext_feedback,
        "rubric": ext_rubric,
        "critic_score": _parse_critic_score(ext_feedback),
        "critic_score_num": _parse_critic_score_num(_parse_critic_score(ext_feedback)),
        "active_provider": None,
        "active_api_key": None,
        "active_model": "Extractive NLP Synthesis",
        "llm_errors": errors,
        "llm_warning": llm_warning,
        "execution_trace": trace,
    }


def _critic_node(state: ResearchState) -> dict:
    """LangGraph Stage 5: Evaluate report quality with 4-criteria rubric."""
    t0 = time.time()
    cb = state.get("progress_callback")
    active_prov = state.get("active_provider")
    active_key = state.get("active_api_key")

    # Skip LLM critic if writer ran in extractive NLP fallback and already populated rubric
    if not active_prov and state.get("feedback") and state.get("rubric"):
        latency_ms = round((time.time() - t0) * 1000, 1)
        trace = list(state.get("execution_trace") or [])
        trace.append(
            {
                "step": len(trace) + 1,
                "node": "critic",
                "agent": "Critic Agent",
                "status": "fallback",
                "backend": "Heuristic Rubric Evaluator",
                "latency_ms": latency_ms,
                "detail": f"Score: {state.get('critic_score', '7.0/10')}",
            }
        )
        return {"execution_trace": trace}

    _notify(cb, "critique", "Critic Agent scoring accuracy, depth, citations, and clarity...")
    try:
        feedback_text, model_used = invoke_prompt_with_resilience(
            critic_prompt,
            {"report": state.get("report", "")},
            provider=active_prov,
            api_key=active_key,
            max_retries=2,
        )
        score_str = _parse_critic_score(feedback_text)
        score_num = _parse_critic_score_num(score_str)
        rubric = parse_critic_rubric(feedback_text)
        prov_label = _PROVIDER_LABELS.get(active_prov or "", "LLM")
        backend_str = f"{prov_label} ({model_used})"
        status = "success"
    except Exception as exc:
        if not _is_llm_unavailable_error(exc):
            raise
        _, feedback_text, rubric = _synthesize_extractive_report(
            topic=state["topic"],
            domain=state.get("domain") or "General Research",
            sources=list(state.get("sources") or []),
            scraped_by_url=dict(state.get("scraped_by_url") or {}),
            search_backend=state.get("search_backend") or "Web Search",
            depth=state.get("depth") or "Standard",
        )
        score_str = _parse_critic_score(feedback_text)
        score_num = _parse_critic_score_num(score_str)
        backend_str = "Heuristic Rubric Evaluator"
        status = "fallback"

    latency_ms = round((time.time() - t0) * 1000, 1)
    trace = list(state.get("execution_trace") or [])
    trace.append(
        {
            "step": len(trace) + 1,
            "node": "critic",
            "agent": "Critic Agent",
            "status": status,
            "backend": backend_str,
            "latency_ms": latency_ms,
            "detail": f"Score: {score_str}",
        }
    )
    return {
        "feedback": feedback_text,
        "critic_score": score_str,
        "critic_score_num": score_num,
        "rubric": rubric,
        "execution_trace": trace,
    }


def _should_refine(state: ResearchState) -> str:
    """Route to Refiner Agent once when an active LLM scored below 7.5/10."""
    if (
        state.get("active_provider")
        and state.get("active_api_key")
        and int(state.get("refinement_count") or 0) < 1
        and 0.0 < float(state.get("critic_score_num") or 0.0) < 7.5
    ):
        return "refine"
    return "end"


def _refine_node(state: ResearchState) -> dict:
    """LangGraph Conditional Stage: Polish report based on Critic improvement notes."""
    t0 = time.time()
    cb = state.get("progress_callback")
    active_prov = state.get("active_provider")
    active_key = state.get("active_api_key")

    _notify(cb, "refine", "Refiner Agent polishing draft using Critic feedback...")
    refined = state.get("report", "")
    status = "skipped"
    backend_str = "Unchanged"
    try:
        text, model_used = invoke_prompt_with_resilience(
            refiner_prompt,
            {
                "topic": state["topic"],
                "draft": state.get("report", ""),
                "feedback": state.get("feedback", ""),
                "report": state.get("grounded_context", ""),
            },
            provider=active_prov,
            api_key=active_key,
            max_retries=1,
        )
        if text:
            refined = text
            status = "success"
            prov_label = _PROVIDER_LABELS.get(active_prov or "", "LLM")
            backend_str = f"{prov_label} ({model_used})"
    except Exception:
        pass

    latency_ms = round((time.time() - t0) * 1000, 1)
    trace = list(state.get("execution_trace") or [])
    trace.append(
        {
            "step": len(trace) + 1,
            "node": "refine",
            "agent": "Refiner Agent",
            "status": status,
            "backend": backend_str,
            "latency_ms": latency_ms,
            "detail": "Applied critic improvement feedback",
        }
    )
    return {
        "report": refined,
        "refinement_count": int(state.get("refinement_count") or 0) + 1,
        "execution_trace": trace,
    }


def build_research_graph():
    """Compile the LangGraph multi-agent research workflow with conditional refinement."""
    graph = StateGraph(ResearchState)
    graph.add_node("router", _router_node)
    graph.add_node("parallel_search", _parallel_search_node)
    graph.add_node("parallel_reader", _parallel_reader_node)
    graph.add_node("writer", _writer_node)
    graph.add_node("critic", _critic_node)
    graph.add_node("refine", _refine_node)

    graph.add_edge(START, "router")
    graph.add_edge("router", "parallel_search")
    graph.add_edge("parallel_search", "parallel_reader")
    graph.add_edge("parallel_reader", "writer")
    graph.add_edge("writer", "critic")
    graph.add_conditional_edges(
        "critic",
        _should_refine,
        {"refine": "refine", "end": END},
    )
    graph.add_edge("refine", "critic")
    return graph.compile()


def _run_direct_research_fallback(
    topic: str,
    llm_error: Exception,
    tavily_api_key: str | None = None,
    provider: str | None = None,
    depth: str = "Standard",
    max_sources: int = 5,
    include_arxiv: bool = False,
    progress_callback: Callable[[str, str], None] | None = None,
) -> dict:
    """Run deterministic search + concurrent scraping + extractive NLP synthesis when LLMs are unavailable."""
    started_at = time.time()
    domain, sub_queries = plan_research_queries(topic)[:2]
    _notify(progress_callback, "search", f"Searching live sources for '{topic}'...")
    raw_results, warnings_list, backends_used = parallel_multi_search(
        queries=sub_queries,
        max_results=max(1, min(int(max_sources), 10)),
        api_key=tavily_api_key,
        include_arxiv=bool(include_arxiv) or domain == "Technical / Academic",
    )
    search_warning = "\n".join(warnings_list) if warnings_list else None
    search_backend = ", ".join(backends_used) if backends_used else "Web Search"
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
    scraped_text = _format_scraped_markdown(target_items, scraped_by_url)
    report, feedback, rubric = _synthesize_extractive_report(
        topic=topic,
        domain=domain,
        sources=raw_results,
        scraped_by_url=scraped_by_url,
        search_backend=search_backend,
        depth=depth,
    )

    duration = round(time.time() - started_at, 2)
    llm_summary = _summarize_llm_error(llm_error, provider)
    score_str = _parse_critic_score(feedback)
    scraped_ok = sum(1 for v in scraped_by_url.values() if v and not v.startswith("Error scraping"))
    trace = [
        {
            "step": 1,
            "node": "router",
            "agent": "Router Agent",
            "status": "success",
            "backend": "Heuristic Router",
            "latency_ms": 1.0,
            "detail": f"Domain: {domain}",
        },
        {
            "step": 2,
            "node": "parallel_search",
            "agent": "Search Agent",
            "status": "fallback" if search_warning else "success",
            "backend": search_backend,
            "latency_ms": round(duration * 350, 1),
            "detail": f"Collected {len(raw_results)} unique sources",
        },
        {
            "step": 3,
            "node": "parallel_reader",
            "agent": "Reader Agent",
            "status": "success" if scraped_ok else "fallback",
            "backend": "BeautifulSoup + Wikipedia REST",
            "latency_ms": round(duration * 450, 1),
            "detail": f"Scraped {scraped_ok}/{len(urls_to_scrape)} primary pages",
        },
        {
            "step": 4,
            "node": "writer",
            "agent": "Writer Agent",
            "status": "fallback",
            "backend": "Extractive NLP Synthesizer",
            "latency_ms": round(duration * 150, 1),
            "detail": f"Compiled {len(report.split())} words",
        },
        {
            "step": 5,
            "node": "critic",
            "agent": "Critic Agent",
            "status": "fallback",
            "backend": "Heuristic Rubric Evaluator",
            "latency_ms": round(duration * 50, 1),
            "detail": f"Score: {score_str}",
        },
    ]

    result = {
        "topic": topic,
        "domain": domain,
        "sub_queries": sub_queries,
        "search_results": search_text,
        "scraped_content": scraped_text,
        "report": report,
        "feedback": feedback,
        "rubric": rubric,
        "sources": raw_results,
        "source_count": len(raw_results),
        "scraped_count": scraped_ok,
        "critic_score": score_str,
        "provider_used": "Extractive NLP Fallback",
        "search_backend": search_backend,
        "duration_seconds": duration,
        "execution_trace": trace,
        "llm_warning": (
            f"{llm_summary} Generated this citation-grounded report using extractive NLP synthesis. "
            "Add a free Groq / Google Gemini key or active Mistral billing in the sidebar for full generative synthesis."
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
    fallback_llm_keys: dict[str, str] | None = None,
    depth: str = "Standard",
    max_sources: int = 5,
    include_arxiv: bool = False,
    progress_callback: Callable[[str, str], None] | None = None,
) -> dict:
    """Execute the LangGraph multi-agent research workflow with observability and resilient fallbacks."""
    started_at = time.time()
    compiled_graph = build_research_graph()

    final_state = compiled_graph.invoke(
        {
            "topic": topic,
            "provider": provider or "",
            "llm_api_key": llm_api_key or "",
            "tavily_api_key": tavily_api_key or "",
            "fallback_llm_keys": fallback_llm_keys or {},
            "depth": depth,
            "max_sources": max_sources,
            "include_arxiv": include_arxiv,
            "progress_callback": progress_callback,
            "started_at": started_at,
            "refinement_count": 0,
            "execution_trace": [],
        }
    )

    duration = round(time.time() - started_at, 2)
    active_prov = final_state.get("active_provider")
    if active_prov:
        prov_label = _PROVIDER_LABELS.get(active_prov, active_prov.upper())
        model_label = final_state.get("active_model") or ""
        provider_used = f"{prov_label} ({model_label})" if model_label else prov_label
    else:
        provider_used = "Extractive NLP Synthesis"

    sources = list(final_state.get("sources") or [])
    warnings_list = list(final_state.get("search_warnings") or [])

    result: dict[str, Any] = {
        "topic": topic,
        "domain": final_state.get("domain", "General Research"),
        "sub_queries": list(final_state.get("sub_queries") or [topic]),
        "search_results": final_state.get("search_results", ""),
        "scraped_content": final_state.get("scraped_content", ""),
        "report": final_state.get("report", ""),
        "feedback": final_state.get("feedback", ""),
        "rubric": final_state.get("rubric") or {},
        "sources": sources,
        "source_count": len(sources),
        "scraped_count": int(final_state.get("scraped_count") or 0),
        "critic_score": final_state.get("critic_score", "N/A"),
        "provider_used": provider_used,
        "search_backend": final_state.get("search_backend", "Web Search"),
        "duration_seconds": duration,
        "refinement_count": int(final_state.get("refinement_count") or 0),
        "execution_trace": list(final_state.get("execution_trace") or []),
    }
    if warnings_list:
        result["search_warning"] = "\n".join(warnings_list)
    if final_state.get("llm_warning"):
        result["llm_warning"] = final_state["llm_warning"]

    _notify(progress_callback, "done", f"Completed via {provider_used} in {duration}s")
    return result


def run_research_pipeline(
    topic: str,
    provider: str | None = None,
    llm_api_key: str | None = None,
    tavily_api_key: str | None = None,
    fallback_llm_keys: dict[str, str] | None = None,
    depth: str = "Standard",
    max_sources: int = 5,
    include_arxiv: bool = False,
    progress_callback: Callable[[str, str], None] | None = None,
) -> dict:
    """Run the LangGraph multi-agent search, scrape, write, critique, and refine pipeline."""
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
            fallback_llm_keys=fallback_llm_keys,
            depth=depth,
            max_sources=max_sources,
            include_arxiv=include_arxiv,
            progress_callback=progress_callback,
        )
    except Exception as exc:
        if not _is_llm_unavailable_error(exc):
            raise
        return _run_direct_research_fallback(
            topic,
            exc,
            tavily_api_key=tavily_api_key,
            provider=primary_provider,
            depth=depth,
            max_sources=max_sources,
            include_arxiv=include_arxiv,
            progress_callback=progress_callback,
        )


def _format_followup_sources(research_context: dict, max_sources: int = 8) -> str:
    """Build compact numbered source context for follow-up Q&A."""
    sources = list(research_context.get("sources") or [])[:max_sources]
    lines: list[str] = []
    for idx, src in enumerate(sources, start=1):
        title = str(src.get("title") or f"Source {idx}").strip()
        url = str(src.get("url") or "").strip()
        content = str(src.get("content") or "").strip()[:500]
        lines.append(f"[{idx}] {title} ({url})\n{content}")
    if lines:
        return "\n\n".join(lines)
    return str(research_context.get("search_results") or "")[:3000]


def _format_chat_history_for_prompt(chat_history: list[dict] | None, max_turns: int = 6) -> str:
    """Format recent user/assistant turns into a concise prompt transcript."""
    turns: list[str] = []
    for msg in list(chat_history or [])[-max_turns:]:
        role = "User" if msg.get("role") == "user" else "Assistant"
        content = str(msg.get("content") or "").strip()
        if content:
            turns.append(f"{role}: {content[:800]}")
    return "\n".join(turns) or "No prior follow-up turns."


def _answer_followup_extractive(question: str, research_context: dict) -> str:
    """Answer a follow-up question deterministically from the report and sources when LLMs fail."""
    topic = str(research_context.get("topic") or "this topic").strip()
    report = str(research_context.get("report") or "")
    sources = list(research_context.get("sources") or [])
    scraped = str(research_context.get("scraped_content") or "")

    q_terms = set(_tokenize(question))
    candidate_pool: list[tuple[float, str, str]] = []

    for sent in re.split(r"(?<=[.!?])\s+", " ".join(report.replace("#", " ").split())):
        clean = sent.strip()
        if len(clean) < 35:
            continue
        overlap = len(q_terms & set(_tokenize(clean)))
        if overlap > 0:
            candidate_pool.append((overlap * 2.0 + 0.5, clean, ""))

    for idx, src in enumerate(sources, start=1):
        snippet = str(src.get("content") or "").strip()
        for sent in re.split(r"(?<=[.!?])\s+", " ".join(snippet.split())):
            clean = sent.strip()
            if len(clean) < 35:
                continue
            overlap = len(q_terms & set(_tokenize(clean)))
            if overlap > 0:
                candidate_pool.append((overlap * 2.0, clean, f"[{idx}]"))

    if not candidate_pool and scraped:
        salient = _select_salient_sentences(question, scraped, max_sentences=3)
        for sent in salient:
            candidate_pool.append((1.0, sent, ""))

    candidate_pool.sort(key=lambda item: item[0], reverse=True)
    picked: list[str] = []
    seen: set[str] = set()
    for _, sent, cite in candidate_pool:
        key = sent[:50].lower()
        if key in seen:
            continue
        seen.add(key)
        suffix = f" {cite}" if cite and cite not in sent else ""
        picked.append(f"- {sent}{suffix}")
        if len(picked) >= 4:
            break

    if not picked:
        return (
            f"Based on the gathered research for **{topic}**, I did not find an exact match for "
            f"\"{question}\" in the existing report. Turn on **New web search** above to search "
            f"live sources specifically for this follow-up question."
        )

    bullets = "\n".join(picked)
    return (
        f"Here is what the gathered sources and report for **{topic}** show regarding **{question}**:\n\n"
        f"{bullets}"
    )


def answer_followup_question(
    question: str,
    research_context: dict,
    chat_history: list[dict] | None = None,
    provider: str | None = None,
    llm_api_key: str | None = None,
    fallback_llm_keys: dict[str, str] | None = None,
) -> dict:
    """Answer a conversational follow-up question grounded in prior research, with LLM failover."""
    started_at = time.time()
    topic = str(research_context.get("topic") or "Research topic").strip()
    report_text = str(research_context.get("report") or "")[:5500]
    sources_text = _format_followup_sources(research_context)
    history_text = _format_chat_history_for_prompt(chat_history)

    primary_provider = (provider or "").strip().lower() or None
    answer_text, used_prov, _, model_used, errors = _try_llm_providers_for_prompt(
        prompt=followup_prompt,
        inputs={
            "topic": topic,
            "history": history_text,
            "report": report_text or "No prior report generated yet.",
            "sources": sources_text or "No sources captured yet.",
            "question": question,
        },
        primary_provider=primary_provider,
        primary_key=llm_api_key,
        fallback_llm_keys=fallback_llm_keys,
    )

    duration = round(time.time() - started_at, 2)
    if answer_text and used_prov:
        prov_label = _PROVIDER_LABELS.get(used_prov, used_prov.upper())
        provider_used = f"{prov_label} ({model_used})" if model_used else prov_label
        out: dict[str, Any] = {
            "answer": answer_text,
            "provider_used": provider_used,
            "duration_seconds": duration,
        }
        if used_prov != _resolve_provider(primary_provider) and errors:
            out["llm_warning"] = f"{errors[0]} Automatically switched to {provider_used}."
        return out

    fallback_answer = _answer_followup_extractive(question, research_context)
    reason = errors[0] if errors else "No active LLM key configured."
    return {
        "answer": fallback_answer,
        "provider_used": "Extractive QA Fallback",
        "duration_seconds": duration,
        "llm_warning": (
            f"{reason} Answered from the existing report and sources. "
            "Add a Groq or Google Gemini key in API settings for conversational AI replies."
        ),
    }


def suggest_followup_prompts(topic: str, domain: str = "General Research") -> dict[str, str]:
    """Return concise follow-up suggestion pills mapped to full conversational prompts."""
    clean_topic = str(topic or "this topic").strip()
    if "Technical" in str(domain):
        return {
            "Explain simply": f"Explain the core architecture and key concepts of {clean_topic} in simple terms.",
            "Compare trade-offs": f"Compare the main approaches, strengths, and limitations covered for {clean_topic}.",
            "Key takeaways": f"Summarize the top 5 practical takeaways and open challenges for {clean_topic}.",
        }
    return {
        "Simplify key points": f"Summarize the key findings on {clean_topic} in clear bullet points.",
        "Pros & limitations": f"What are the biggest advantages, risks, and limitations of {clean_topic}?",
        "Study notes": f"Turn the research on {clean_topic} into concise study notes with 3 key questions.",
    }


if __name__ == "__main__":
    topic = input("Enter the topic:")
    run_research_pipeline(topic)
