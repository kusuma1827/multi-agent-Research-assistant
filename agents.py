import os
from dotenv import load_dotenv
from langchain_mistralai import ChatMistralAI
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langchain.agents import create_agent
from tools import web_scrape,web_search

load_dotenv()
parser=StrOutputParser()


def get_llm():
    """Return a configured chat model for the selected LLM provider."""
    provider = os.getenv("LLM_PROVIDER", "mistral").strip().lower()

    if provider == "groq":
        from langchain_groq import ChatGroq

        api_key = os.getenv("GROQ_API_KEY")
        if not api_key:
            raise ValueError("GROQ_API_KEY is not set.")
        return ChatGroq(model="llama-3.3-70b-versatile", api_key=api_key)

    if provider == "gemini":
        from langchain_google_genai import ChatGoogleGenerativeAI

        api_key = os.getenv("GEMINI_API_KEY") or os.getenv("GOOGLE_API_KEY")
        if not api_key:
            raise ValueError("GEMINI_API_KEY is not set.")
        return ChatGoogleGenerativeAI(model="gemini-2.5-flash", google_api_key=api_key)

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
