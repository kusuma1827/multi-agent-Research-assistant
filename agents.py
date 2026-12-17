import json
import os
import re
import time

from dotenv import load_dotenv
import httpx
from langchain.agents import create_agent
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate
from langchain_mistralai import ChatMistralAI

from tools import clean_api_key, create_web_search_tool, web_scrape

load_dotenv()
parser = StrOutputParser()
_MODULE_API_VERSION = 2

_GROQ_PREFERRED = (
    "llama-3.3-70b-versatile",
    "llama-3.1-8b-instant",
    "meta-llama/llama-4-scout-17b-16e-instruct",
    "meta-llama/llama-4-maverick-17b-128e-instruct",
    "qwen/qwen3-32b",
    "openai/gpt-oss-120b",
    "openai/gpt-oss-20b",
)
_GROQ_EXCLUDED = ("whisper", "tts", "guard", "safeguard", "orpheus", "compound")
_GEMINI_PREFERRED = (
    "gemini-2.5-flash",
    "gemini-2.0-flash",
    "gemini-3.8-flash",
    "gemini-3.7-flash",
    "gemini-3.5-flash",
)
_MISTRAL_PREFERRED = (
    "mistral-small-latest",
    "mistral-small-2506",
    "open-mistral-nemo",
    "mistral-medium-latest",
)
_PROVIDER_META = {
    "mistral": ("Mistral AI", "MISTRAL_API_KEY"),
    "groq": ("Groq", "GROQ_API_KEY"),
    "gemini": ("Google Gemini", "GEMINI_API_KEY"),
}
_DEPTH_INSTRUCTIONS = {
    "Executive Brief": "Keep it concise and decision-oriented with crisp bullet points under each section.",
    "Standard": "Write a balanced, structured research report with clear explanations and inline citations.",
    "Deep Dive": "Provide thorough technical depth, mechanisms, comparisons, trade-offs, and detailed evidence.",
}


def _resolve_provider(provider: str | None = None) -> str:
    """Resolve the active LLM provider code from explicit choice or environment."""
    resolved = (provider or os.getenv("LLM_PROVIDER", "")).strip().lower()
    if resolved in _PROVIDER_META:
        return resolved
    if clean_api_key(os.getenv("GROQ_API_KEY")):
        return "groq"
    if clean_api_key(os.getenv("GEMINI_API_KEY")) or clean_api_key(os.getenv("GOOGLE_API_KEY")):
        return "gemini"
    return "mistral"


def _resolve_llm_key(provider: str, api_key: str | None = None) -> str:
    """Return a cleaned LLM API key from explicit input or environment."""
    if api_key is not None:
        cleaned = clean_api_key(api_key)
        if cleaned:
            return cleaned
    if provider == "groq":
        return clean_api_key(os.getenv("GROQ_API_KEY"))
    if provider == "gemini":
        return clean_api_key(os.getenv("GEMINI_API_KEY")) or clean_api_key(
            os.getenv("GOOGLE_API_KEY")
        )
    return clean_api_key(os.getenv("MISTRAL_API_KEY"))


def _get_groq_candidates(api_key: str) -> list[str]:
    override = os.getenv("GROQ_MODEL", "").strip()
    if override:
        return [override]
    try:
        resp = httpx.get(
            "https://api.groq.com/openai/v1/models",
            headers={"Authorization": f"Bearer {api_key}"},
            timeout=5.0,
        )
        resp.raise_for_status()
        available = [
            m["id"]
            for m in resp.json().get("data", [])
            if m.get("active", True)
            and not any(bad in m["id"].lower() for bad in _GROQ_EXCLUDED)
        ]
        ordered = [c for c in _GROQ_PREFERRED if c in available]
        for m in available:
            if m not in ordered:
                ordered.append(m)
        if ordered:
            return ordered[:3]
    except Exception:
        pass
    return list(_GROQ_PREFERRED[:3])


def _get_gemini_candidates(api_key: str) -> list[str]:
    override = os.getenv("GEMINI_MODEL", "").strip()
    if override:
        return [override]
    try:
        resp = httpx.get(
            f"https://generativelanguage.googleapis.com/v1beta/models?key={api_key}",
            timeout=5.0,
        )
        resp.raise_for_status()
        available = []
        for m in resp.json().get("models", []):
            name = m.get("name", "").removeprefix("models/")
            methods = m.get("supportedGenerationMethods", [])
            if (
                "generateContent" in methods
                and "flash" in name.lower()
                and not any(bad in name.lower() for bad in ("tts", "image", "audio", "live"))
            ):
                available.append(name)
        ordered = [c for c in _GEMINI_PREFERRED if c in available]
        for m in available:
            if m not in ordered:
                ordered.append(m)
        if ordered:
            return ordered[:3]
    except Exception:
        pass
    return ["gemini-2.5-flash", "gemini-2.0-flash"]


def _get_mistral_candidates(api_key: str) -> list[str]:
    override = os.getenv("MISTRAL_MODEL", "").strip()
    if override:
        return [override]
    try:
        resp = httpx.get(
            "https://api.mistral.ai/v1/models",
            headers={"Authorization": f"Bearer {api_key}"},
            timeout=5.0,
        )
        resp.raise_for_status()
        available = [
            m["id"]
            for m in resp.json().get("data", [])
            if isinstance(m, dict)
            and m.get("id")
            and "embed" not in m["id"].lower()
            and "ocr" not in m["id"].lower()
        ]
        ordered = [c for c in _MISTRAL_PREFERRED if c in available]
        for m in available:
            if m not in ordered:
                ordered.append(m)
        if ordered:
            return ordered[:3]
    except Exception:
        pass
    return list(_MISTRAL_PREFERRED[:3])


def _pick_groq_model(api_key: str) -> str:
    """Select an available Groq chat model for the provided API key."""
    return _get_groq_candidates(api_key)[0]


def _pick_gemini_model(api_key: str) -> str:
    """Select an available Gemini Flash model for the provided API key."""
    return _get_gemini_candidates(api_key)[0]


def _pick_mistral_model(api_key: str) -> str:
    """Select an available Mistral chat model for the provided API key."""
    return _get_mistral_candidates(api_key)[0]


def get_candidate_models(provider: str | None = None, api_key: str | None = None) -> list[str]:
    """Return ordered candidate model IDs for the resolved provider."""
    resolved_provider = _resolve_provider(provider)
    resolved_key = _resolve_llm_key(resolved_provider, api_key)
    if resolved_provider == "groq":
        return _get_groq_candidates(resolved_key) if resolved_key else ["llama-3.1-8b-instant"]
    if resolved_provider == "gemini":
        return _get_gemini_candidates(resolved_key) if resolved_key else ["gemini-2.5-flash"]
    return _get_mistral_candidates(resolved_key) if resolved_key else ["mistral-small-latest"]


def validate_llm_key(provider: str, api_key: str | None) -> tuple[bool, str]:
    """Verify the selected LLM provider API key with a read-only models request."""
    resolved_provider = _resolve_provider(provider)
    label, env_var = _PROVIDER_META[resolved_provider]
    cleaned = clean_api_key(api_key)
    if not cleaned:
        return False, f"{env_var} is not configured."

    try:
        if resolved_provider == "groq":
            resp = httpx.get(
                "https://api.groq.com/openai/v1/models",
                headers={"Authorization": f"Bearer {cleaned}"},
                timeout=8.0,
            )
        elif resolved_provider == "gemini":
            resp = httpx.get(
                f"https://generativelanguage.googleapis.com/v1beta/models?key={cleaned}",
                timeout=8.0,
            )
        else:
            resp = httpx.get(
                "https://api.mistral.ai/v1/models",
                headers={"Authorization": f"Bearer {cleaned}"},
                timeout=8.0,
            )

        if resp.status_code == 200:
            if resolved_provider == "mistral":
                return True, f"{label} API key is valid (chat requests also require active billing/plan)."
            return True, f"{label} API key is valid."

        detail = ""
        try:
            payload = resp.json()
            if isinstance(payload, dict):
                err = payload.get("error")
                if isinstance(err, dict):
                    detail = str(err.get("message") or err)
                else:
                    detail = str(payload.get("message") or payload.get("detail") or err or "")
        except Exception:
            detail = resp.text.strip()[:200]
        reason = f": {detail}" if detail else ""
        return False, f"{label} rejected the key (HTTP {resp.status_code}{reason})."
    except Exception as exc:
        return False, f"Could not verify {label} key: {exc}"


def get_llm(provider: str | None = None, api_key: str | None = None, model_name: str | None = None):
    """Return a configured chat model for the selected LLM provider."""
    resolved_provider = _resolve_provider(provider)
    resolved_key = _resolve_llm_key(resolved_provider, api_key)

    if resolved_provider == "groq":
        from langchain_groq import ChatGroq

        if not resolved_key:
            raise ValueError("GROQ_API_KEY is not set.")
        return ChatGroq(
            model=model_name or _pick_groq_model(resolved_key),
            api_key=resolved_key,
            timeout=30,
            max_retries=1,
        )

    if resolved_provider == "gemini":
        from langchain_google_genai import ChatGoogleGenerativeAI

        if not resolved_key:
            raise ValueError("GEMINI_API_KEY is not set.")
        return ChatGoogleGenerativeAI(
            model=model_name or _pick_gemini_model(resolved_key),
            google_api_key=resolved_key,
            timeout=30,
            max_retries=1,
        )

    if not resolved_key:
        raise ValueError("MISTRAL_API_KEY is not set.")
    return ChatMistralAI(
        model=model_name or _pick_mistral_model(resolved_key),
        api_key=resolved_key,
        timeout=30,
        max_retries=1,
    )


def _is_non_retryable_auth_error(exc: Exception) -> bool:
    """Return True for invalid credentials or missing billing where model switches will not help."""
    msg = str(exc).lower()
    markers = (
        "401",
        "402",
        "403",
        "unauthorized",
        "invalid api key",
        "invalid_api_key",
        "api_key_invalid",
        "api key not valid",
        "billing_no_api_budget_configured",
        "subscription to access this api",
        "is not set",
        "authenticationerror",
        "permission_denied",
    )
    return any(m in msg for m in markers)


def invoke_prompt_with_resilience(
    prompt: ChatPromptTemplate,
    inputs: dict,
    provider: str | None = None,
    api_key: str | None = None,
    max_retries: int = 2,
) -> tuple[str, str]:
    """Invoke a prompt chain with retry backoff and multi-model fallback; return (text, model_used)."""
    resolved_provider = _resolve_provider(provider)
    candidates = get_candidate_models(resolved_provider, api_key)
    last_exc: Exception | None = None

    for model_name in candidates:
        for attempt in range(max_retries):
            try:
                chain = prompt | get_llm(provider=resolved_provider, api_key=api_key, model_name=model_name) | parser
                output = chain.invoke(inputs)
                text = str(output or "").strip()
                if not text:
                    raise RuntimeError(f"Model {model_name} returned an empty response.")
                return text, model_name
            except Exception as exc:
                last_exc = exc
                if _is_non_retryable_auth_error(exc):
                    raise
                msg = str(exc).lower()
                if "404" in msg or "model_not_found" in msg or "not found" in msg:
                    break
                if attempt < max_retries - 1 and any(
                    t in msg for t in ("429", "500", "502", "503", "504", "timeout", "rate")
                ):
                    time.sleep(0.4 * (attempt + 1))
                    continue
                break

    if last_exc is not None:
        raise last_exc
    raise RuntimeError(f"No models succeeded for provider {resolved_provider}.")


def build_web_search(
    provider: str | None = None,
    llm_api_key: str | None = None,
    tavily_api_key: str | None = None,
    warnings_out: list[str] | None = None,
    results_out: list[dict] | None = None,
    backend_out: list[str] | None = None,
    max_results: int = 5,
):
    """Build the web search agent bound to explicit session credentials."""
    search_tool = create_web_search_tool(
        api_key=tavily_api_key,
        warnings_out=warnings_out,
        results_out=results_out,
        backend_out=backend_out,
        max_results=max_results,
    )
    return create_agent(
        model=get_llm(provider=provider, api_key=llm_api_key),
        tools=[search_tool],
    )


def build_web_scrape(
    provider: str | None = None,
    llm_api_key: str | None = None,
):
    """Build the web scraping agent bound to explicit session credentials."""
    return create_agent(
        model=get_llm(provider=provider, api_key=llm_api_key),
        tools=[web_scrape],
    )


def classify_topic_heuristically(topic: str) -> tuple[str, list[str]]:
    """Classify topic domain and produce complementary search queries without an LLM."""
    lower = str(topic or "").lower()
    if any(
        kw in lower
        for kw in (
            "tcp",
            "protocol",
            "algorithm",
            "neural",
            "ai",
            "llm",
            "agent",
            "quantum",
            "security",
            "network",
            "database",
            "architecture",
            "compiler",
            "cloud",
            "cryptography",
        )
    ):
        domain = "Technical / Academic"
        queries = [topic.strip(), f"{topic.strip()} architecture mechanisms applications"]
    elif any(kw in lower for kw in ("2025", "2026", "latest", "recent", "news", "trend", "update", "release")):
        domain = "Current Developments"
        queries = [topic.strip(), f"{topic.strip()} latest developments analysis"]
    else:
        domain = "General Research"
        queries = [topic.strip(), f"{topic.strip()} key concepts examples"]
    return domain, queries


router_prompt = ChatPromptTemplate.from_messages([
    ("system", "You are a research router agent. Classify the topic and produce 2 focused search queries. Output strict JSON only."),
    (
        "human",
        'Topic: {topic}\nReturn JSON with keys "domain" (one of "Technical / Academic", "Current Developments", "General Research") '
        'and "queries" (list of 2 concise web search queries).',
    ),
])


def plan_research_queries(
    topic: str,
    provider: str | None = None,
    api_key: str | None = None,
) -> tuple[str, list[str], str]:
    """Plan domain classification and search sub-queries via LLM with heuristic fallback."""
    fallback_domain, fallback_queries = classify_topic_heuristically(topic)
    resolved_provider = _resolve_provider(provider)
    resolved_key = _resolve_llm_key(resolved_provider, api_key)
    if not resolved_key:
        return fallback_domain, fallback_queries, "Heuristic Router"

    try:
        raw, model_used = invoke_prompt_with_resilience(
            router_prompt,
            {"topic": topic},
            provider=resolved_provider,
            api_key=resolved_key,
            max_retries=1,
        )
        match = re.search(r"\{.*\}", raw, re.DOTALL)
        if match:
            data = json.loads(match.group(0))
            domain = str(data.get("domain") or fallback_domain).strip()
            queries = [str(q).strip() for q in (data.get("queries") or []) if str(q).strip()]
            if queries:
                return domain, queries[:3], f"LLM Router ({model_used})"
    except Exception:
        pass
    return fallback_domain, fallback_queries, "Heuristic Router"


writer_prompt = ChatPromptTemplate.from_messages([
    ("system", "You are a senior research synthesis agent. Write an accurate, citation-backed Markdown report."),
    ("human", """
Write a research report using ONLY grounded evidence from the gathered sources.
Topic: {topic}
Domain: {domain}
Target Style: {depth_guidance}

Sources & Extracted Research:
{report}

Formatting requirements:
- Cite sources inline using bracketed numbers like [1], [2], [3] matching the numbered sources.
- Include these exact Markdown sections:
## Introduction
## Key Findings
(at least 3 detailed, analytical points with inline citations)
## Technical Insights & Takeaways
## Conclusion
## References
(numbered list matching the inline citations)

Be clear, accurate, and insightful.
"""),
])

refiner_prompt = ChatPromptTemplate.from_messages([
    ("system", "You are an expert editor improving a research draft based on critic feedback."),
    ("human", """
Refine the research report below to address the critic's improvement areas while keeping all citations accurate.

Topic: {topic}
Draft Report:
{draft}

Critic Feedback:
{feedback}

Available Source Context:
{report}

Return the improved complete Markdown report with inline citations [1], [2], ... and a References section.
"""),
])

critic_prompt = ChatPromptTemplate.from_messages([
    ("system", "You are an impartial research quality evaluator. Score objectively using the 4-criterion rubric."),
    ("human", """
Evaluate the research report below and respond in this exact structured format:

Score: X/10

Rubric Breakdown:
- Accuracy & Grounding: X/10
- Depth & Coverage: X/10
- Citation Quality: X/10
- Clarity & Structure: X/10

Areas of Strength:
- ...
- ...

Areas to Improve:
- ...
- ...

Final Verdict: ...

Report to evaluate:
{report}
"""),
])

followup_prompt = ChatPromptTemplate.from_messages([
    (
        "system",
        "You are a helpful AI research assistant in an interactive conversation. "
        "Answer follow-up questions clearly using the existing research report, grounded sources, and prior turns. "
        "Cite source numbers like [1], [2] when referencing evidence, and state clearly if a question goes beyond the gathered sources.",
    ),
    (
        "human",
        """Original Research Topic: {topic}

Recent Conversation:
{history}

Existing Research Report:
{report}

Grounded Sources:
{sources}

User Follow-Up Question:
{question}

Provide a clear, well-structured Markdown answer with inline citations [1], [2] where applicable.""",
    ),
])


def parse_critic_rubric(feedback_text: str) -> dict[str, float]:
    """Extract the 4-dimension critic rubric scores from critic output."""
    criteria = (
        "Accuracy & Grounding",
        "Depth & Coverage",
        "Citation Quality",
        "Clarity & Structure",
    )
    scores: dict[str, float] = {}
    for label in criteria:
        pattern = rf"{re.escape(label)}\s*[:\-]\s*(\d+(?:\.\d+)?)\s*/\s*10"
        match = re.search(pattern, str(feedback_text or ""), re.IGNORECASE)
        if match:
            scores[label] = min(10.0, max(0.0, float(match.group(1))))
    return scores


def get_writer_chain(
    provider: str | None = None,
    api_key: str | None = None,
    depth: str = "Standard",
):
    """Return the writer chain for the selected LLM provider and report depth."""
    guidance = _DEPTH_INSTRUCTIONS.get(depth, _DEPTH_INSTRUCTIONS["Standard"])
    prompt = writer_prompt.partial(depth_guidance=guidance, domain="General Research")
    return prompt | get_llm(provider=provider, api_key=api_key) | parser


def get_critic_chain(provider: str | None = None, api_key: str | None = None):
    """Return the critic chain for the selected LLM provider."""
    return critic_prompt | get_llm(provider=provider, api_key=api_key) | parser
