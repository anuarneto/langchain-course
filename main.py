from dotenv import load_dotenv

load_dotenv()
from langchain.agents import create_agent
from langchain.tools import tool
from langchain_core.messages import HumanMessage
from langchain_openai import ChatOpenAI
from langchain_ollama import ChatOllama
from langchain_tavily import TavilySearch

tavily_search = TavilySearch()

llm = ChatOpenAI(
        # reasoning_effort="none",
        model="gpt-6-luna",
        # model="gemma3:270m",
        # temperature=0, # creative vs deterministic: 0 is most deterministic, 1 is most creative
        # max_tokens=500,
    )
tools = [tavily_search]
agent = create_agent(model=llm, tools=tools)

def main():
    print("Hello from langchain-course!")
    result = agent.invoke({"messages": HumanMessage(content="Search for three job postings for an AI engineer in LangChain, that are Remote positions and accept applications from anywhere, in LinkedIn, and to list all of their details")})

    print(f"Agent result: {result}")

if __name__ == "__main__":
    main()
