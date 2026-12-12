from dotenv import load_dotenv
from tavily import TavilyClient
import os
import requests
from bs4 import BeautifulSoup
from langchain.tools import tool
from rich import print

load_dotenv()


@tool
def web_search(query:str)->str:
    """Searches the most recent and reliable information about a topic and returns the urls, title and snippets"""
    api_key = os.getenv("TAVILY_API_KEY")
    if not api_key:
        raise ValueError("TAVILY_API_KEY is not set.")
    tavily = TavilyClient(api_key=api_key)
    results=tavily.search(
        query=query,
        max_results=5
    )

    out=[]
    for r in results['results']:
        out.append(
        f"TITLE: {r['title']}\n\n"
        f"URL: {r['url']}\n\n"
        f"SNIPPET:\n{r['content'][:300]}\n"
        f"{'-'*60}"
    )

    return "\n\n".join(out)
@tool
def web_scrape(url:str)->str:
    """Scrapes the urls and extract the information in readeing format for deeper reading"""
    try:
        response= requests.get(url,timeout=8,headers={"User-Agent": "Mozilla/5.0"})
        soup =BeautifulSoup(response.text,"html.parser")
        for tag in soup(["nav","header","footer","script"]):
            tag.decompose()
        return soup.getText(separator=" ",strip=True)[:3000]
    except Exception as err:
        return f"An excpetion is raised due to {err})"

# print(web_search.invoke("What is the latest incident on IRAN-US War"))
# print(web_scrape.invoke("https://www.bbc.com/news/articles/cvgzzn4y1n8o"))

