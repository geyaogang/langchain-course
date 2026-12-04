from typing import List
import os

from pydantic import BaseModel, Field
from dotenv import load_dotenv

load_dotenv()
from langchain.agents import create_agent
from langchain.tools import tool
from langchain_core.messages import HumanMessage
from langchain_openai import ChatOpenAI


class Source(BaseModel):
    """Schema for a source used by the agent"""

    url: str = Field(description="The URL of the source")


class AgentResponse(BaseModel):
    """Schema for agent response with answer and sources"""

    answer: str = Field(description="Thr agent's answer to the query")
    sources: List[Source] = Field(
        default_factory=list, description="List of sources used to generate the answer"
    )


@tool
def search(query: str) -> str:
    """模拟搜索工具：根据查询词返回模拟的搜索结果（含标题、摘要和链接）。

    参数:
        query: 搜索关键词，例如 "ai engineer langchain bay area"。
    """
    mock_results = [
        {
            "title": "AI Engineer (LangChain) - Bay Area - LinkedIn",
            "snippet": "Build and ship LLM agents with LangChain; design RAG pipelines and tool-calling workflows.",
            "url": "https://www.linkedin.com/jobs/view/mock-ai-engineer-langchain-1",
        },
        {
            "title": "Senior AI Engineer, Agent Platform - Bay Area - LinkedIn",
            "snippet": "Own agent infrastructure using LangChain and tool integrations across the Bay Area.",
            "url": "https://www.linkedin.com/jobs/view/mock-ai-engineer-langchain-2",
        },
        {
            "title": "Machine Learning Engineer (LLM) - Bay Area - LinkedIn",
            "snippet": "Develop production LLM applications with LangChain, evaluation and observability.",
            "url": "https://www.linkedin.com/jobs/view/mock-ai-engineer-langchain-3",
        },
    ]

    lines = [f"模拟搜索结果（关键词: {query}）:"]
    for i, item in enumerate(mock_results, 1):
        lines.append(f"{i}. {item['title']}\n   {item['snippet']}\n   {item['url']}")
    return "\n".join(lines)


llm = ChatOpenAI(model=os.environ["LONGCAT_MODEL"])
tools = [search]
agent = create_agent(model=llm, tools=tools, response_format=AgentResponse)


def main():
    print("Hello from langchain-course!")
    result = agent.invoke(
        {
            "messages": HumanMessage(
                content="search for 3 job postings for an ai engineer using langchain in the bay area on linkedin and list their details?中文回答"
            )
        }
    )
    print(result["messages"][-1].content)


if __name__ == "__main__":
    main()
