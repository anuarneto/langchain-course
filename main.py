from dotenv import load_dotenv

load_dotenv()
from langchain.agents import create_agent
from langchain.tools import tool
from langchain_core.messages import HumanMessage
from langchain_openai import ChatOpenAI
from langchain_ollama import ChatOllama
from tavily import TavilyClient

tavily_client = TavilyClient()

@tool
def search(query: str) -> str:
    """
    A simple web search tool that takes a query and returns a string indicating the results. It uses tavily external API.
    Args:
        query (str): The search query.
    Returns:
        str: A string indicating the results of the search.
    """
    print(f"Searching for: {query}")
    result = tavily_client.search(query)
    print(f"Search result: {result}")
    return result

llm = ChatOpenAI(
        # reasoning_effort="none",
        model="gpt-6-luna",
        # model="gemma3:270m",
        # temperature=0, # creative vs deterministic: 0 is most deterministic, 1 is most creative
        # max_tokens=500,
    )
tools = [search]
agent = create_agent(model=llm, tools=tools)

def main():
    print("Hello from langchain-course!")
    result = agent.invoke({"messages": HumanMessage(content="Search for three job postings for an AI engineer in LangChain, in the Bay Area, in LinkedIn, and to list all of their details")})

    print(f"Agent result: {result}")

if __name__ == "__main__":
    main()
