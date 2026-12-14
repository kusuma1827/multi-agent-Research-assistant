import os
import httpx
from dotenv import load_dotenv
from langchain_mistralai import ChatMistralAI
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langchain.agents import create_agent
from tools import web_scrape,web_search

load_dotenv()
parser=StrOutputParser()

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
    return "gemini-3.8-flash"


def get_llm():
    """Return a configured chat model for the selected LLM provider."""
    provider = os.getenv("LLM_PROVIDER", "mistral").strip().lower()

    if provider == "groq":
        from langchain_groq import ChatGroq

        api_key = os.getenv("GROQ_API_KEY")
        if not api_key:
            raise ValueError("GROQ_API_KEY is not set.")
        return ChatGroq(model=_pick_groq_model(api_key), api_key=api_key)

    if provider == "gemini":
        from langchain_google_genai import ChatGoogleGenerativeAI

        api_key = os.getenv("GEMINI_API_KEY") or os.getenv("GOOGLE_API_KEY")
        if not api_key:
            raise ValueError("GEMINI_API_KEY is not set.")
        return ChatGoogleGenerativeAI(model=_pick_gemini_model(api_key), google_api_key=api_key)

    api_key = os.getenv("MISTRAL_API_KEY")
    if not api_key:
        raise ValueError("MISTRAL_API_KEY is not set.")
    return ChatMistralAI(model="mistral-small-2506", api_key=api_key)


llm= ChatMistralAI(model="mistral-small-2506")

# create agents


def build_web_search():
    return create_agent(
        model = get_llm(),
        tools= [web_search]
    )

def build_web_scrape():
    return create_agent(
        model=get_llm(),
        tools=[web_scrape]
    )

#writer chain

writer_prompt=ChatPromptTemplate.from_messages([
    ("system","You are an research expert. Write the reasearch report on"),
    ("human","""
    Write a research report in below format.
    topic:{topic}
    Research Gathered:{report}

    -Introduction
    -Key findings(3 minimum detailed points)
    -Takeways
    -Conculsion

    Be proffesional and clean
""")
])

def get_writer_chain():
    return writer_prompt | get_llm() | parser


def get_critic_chain():
    return critic_prompt | get_llm() | parser


writer_chain= writer_prompt | llm | parser

## critic chain

critic_prompt=ChatPromptTemplate.from_messages([
    ("system","You are an critic expert, write a review on a research."),
    ("human","""
Write a review on the research report in below mentioned format:

report: {report}

Score:X/10:


Areas of Strength:
.------
.-------

Areas to improve:
.--------
.--------

Final Verdict...

Be honest and specific """)
])

critic_chain = critic_prompt | llm | parser
