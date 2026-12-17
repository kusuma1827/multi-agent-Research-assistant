import os

from dotenv import load_dotenv
import httpx
from langchain.agents import create_agent
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate
from langchain_mistralai import ChatMistralAI

from tools import clean_api_key, create_web_search_tool, web_scrape

load_dotenv()
parser = StrOutputParser()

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
    "gemini-3.8-flash",
    "gemini-3.7-flash",
    "gemini-3.5-flash",
    "gemini-2.5-flash",
    "gemini-2.0-flash",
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


def _pick_groq_model(api_key: str) -> str:
    """Select an available Groq chat model for the provided API key."""
    override = os.getenv("GROQ_MODEL", "").strip()
    if override:
        return override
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
        for candidate in _GROQ_PREFERRED:
            if candidate in available:
                return candidate
        if available:
            return available[0]
    except Exception:
        pass
    return "llama-3.1-8b-instant"


def _pick_gemini_model(api_key: str) -> str:
    """Select an available Gemini Flash model for the provided API key."""
    override = os.getenv("GEMINI_MODEL", "").strip()
    if override:
        return override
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
        for candidate in _GEMINI_PREFERRED:
            if candidate in available:
                return candidate
        if available:
            return available[0]
    except Exception:
        pass
    return "gemini-2.5-flash"


def _pick_mistral_model(api_key: str) -> str:
    """Select an available Mistral chat model for the provided API key."""
    override = os.getenv("MISTRAL_MODEL", "").strip()
    if override:
        return override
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
        for candidate in _MISTRAL_PREFERRED:
            if candidate in available:
                return candidate
        if available:
            return available[0]
    except Exception:
        pass
    return "mistral-small-latest"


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


def get_llm(provider: str | None = None, api_key: str | None = None):
    """Return a configured chat model for the selected LLM provider."""
    resolved_provider = _resolve_provider(provider)
    resolved_key = _resolve_llm_key(resolved_provider, api_key)

    if resolved_provider == "groq":
        from langchain_groq import ChatGroq

        if not resolved_key:
            raise ValueError("GROQ_API_KEY is not set.")
        return ChatGroq(model=_pick_groq_model(resolved_key), api_key=resolved_key)

    if resolved_provider == "gemini":
        from langchain_google_genai import ChatGoogleGenerativeAI

        if not resolved_key:
            raise ValueError("GEMINI_API_KEY is not set.")
        return ChatGoogleGenerativeAI(
            model=_pick_gemini_model(resolved_key),
            google_api_key=resolved_key,
        )

    if not resolved_key:
        raise ValueError("MISTRAL_API_KEY is not set.")
    return ChatMistralAI(model=_pick_mistral_model(resolved_key), api_key=resolved_key)


_DEPTH_INSTRUCTIONS = {
    "Executive Brief": "Keep it concise and decision-oriented with crisp bullet points under each section.",
    "Standard": "Write a balanced, structured research report with clear explanations and citations.",
    "Deep Dive": "Provide thorough technical depth, comparisons, trade-offs, and detailed supporting evidence.",
}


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


writer_prompt = ChatPromptTemplate.from_messages([
    ("system", "You are a research expert. Write a clear, accurate, well-structured research report in Markdown."),
    ("human", """
    Write a research report in the structure below.
    Topic: {topic}
    Target Style: {depth_guidance}
    Research Gathered:
    {report}

    Sections to include:
    ## Introduction
    ## Key Findings
    (at least 3 detailed points grounded in the gathered sources)
    ## Takeaways
    ## Conclusion
    ## Sources
    (list key referenced URLs)

    Be professional, factual, and clean.
"""),
])

critic_prompt = ChatPromptTemplate.from_messages([
    ("system", "You are an expert research critic. Write a constructive, honest review."),
    ("human", """
Write a review on the research report in the format below:

Report:
{report}

Score: X/10

Areas of Strength:
- ...
- ...

Areas to Improve:
- ...
- ...

Final Verdict: ...

Be honest and specific."""),
])


def get_writer_chain(
    provider: str | None = None,
    api_key: str | None = None,
    depth: str = "Standard",
):
    """Return the writer chain for the selected LLM provider and report depth."""
    guidance = _DEPTH_INSTRUCTIONS.get(depth, _DEPTH_INSTRUCTIONS["Standard"])
    prompt = writer_prompt.partial(depth_guidance=guidance)
    return prompt | get_llm(provider=provider, api_key=api_key) | parser


def get_critic_chain(provider: str | None = None, api_key: str | None = None):
    """Return the critic chain for the selected LLM provider."""
    return critic_prompt | get_llm(provider=provider, api_key=api_key) | parser
