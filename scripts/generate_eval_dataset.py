import asyncio
from itertools import batched
from pathlib import Path
from typing import Any
from uuid import uuid4

from dotenv import load_dotenv
from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import AIMessage, BaseMessage, HumanMessage
from langchain_core.tools.base import BaseTool
from mlflow.genai.datasets import create_dataset
from nps_agent.agent import build_agent, format_config, format_context, format_input, get_agent_prompt, get_mcp_tools
from nps_agent.chat_model import get_chat_model
from nps_agent.settings import Settings
from pydantic import BaseModel


class AgentRequest(BaseModel):
    """Represent an agent request."""

    index: int
    request: str


class AgentRequestsResponse(BaseModel):
    """Request output format."""

    requests: list[AgentRequest]


class DeduplicateResponse(BaseModel):
    """Deduplicate output format."""

    duplicates: list[list[int]]


class ToolCall(BaseModel):
    """Represent a tool call."""

    name: str


class AgentTestCase(BaseModel):
    """Agent test case."""

    request: str
    expected_response: str
    expected_tool_calls: list[ToolCall]

    def to_mlflow(self) -> dict[str, Any]:
        """Convert to MLflow test case."""
        return {
            "inputs": {"request": self.request},
            "expectations": {
                "expected_tool_calls": [tool.model_dump() for tool in self.expected_tool_calls],
                "expected_response": self.expected_response,
            },
        }


REQUEST_GENERATION_PROMPT_TEMPLATE = """
You are an expert in AI system testing. Your task is to create sample requests for an AI agent defined below.

## Agent Definition

<agent_instructions>
{agent_prompt}
</agent_instructions>

<tools>
{tools}
</tools>

## Output Format

Each request you create should be expected to use one or more tools, but do not use the tool names in your request. For example, if there is a `search` tool, your requests might start with "Find me the ..." or "What is ...?".

Please provide your {num} requests about this document. Provide your response in JSON format as follows:

{{
    "requests": [
        {{"index": 0, "request": "Request 1"}},
        {{"index": 1, "request": "Request 2"}},
        ...
        {{"index": {num}, "request": "Request {num}"}}
    ]
}}
""".strip()


async def get_agent_response(request: str) -> dict[str, Any]:
    """Generate an agent response."""
    agent = await build_agent(use_memory_checkpointer=True)

    user = "sdg"
    input = format_input(content=request, user_identifier=user)
    config = format_config(thread_id=str(uuid4()))
    context = format_context(user_identifier=user)
    response = await agent.ainvoke(input=input, config=config, context=context)

    return response


def get_messages(outputs: dict[str, Any]) -> list[BaseMessage]:
    """Get messages from outputs."""
    messages: list[BaseMessage] = outputs.get("messages", [])
    return messages


def get_tool_calls(outputs: dict[str, Any]) -> list[dict[str, Any]]:
    """Parse tool call and response pairs from outputs."""
    # Split messages into AI and Tool messages
    messages = get_messages(outputs)
    ai_messages: list[AIMessage] = [message for message in messages if isinstance(message, AIMessage)]

    # Parse tool calls from AI messages
    tool_calls: list[dict[str, Any]] = sum([message.tool_calls for message in ai_messages if message.tool_calls], start=[])

    return tool_calls


async def get_tools() -> list[BaseTool]:
    """Get tool definitions from the agent."""
    settings = Settings()
    tools = await get_mcp_tools(Path(settings.MCP_CONFIG))
    return tools


def format_tool_definitons(tools: list[BaseTool]):
    """Format a list of tools into a string of tool definitions."""
    tool_definitions = "\n\n---\n\n".join([f"Name = {tool.name}\nDescription = {tool.description}" for tool in tools])
    return tool_definitions


def generate_requests(
    llm: BaseChatModel, tools: list[BaseTool], agent_prompt: str, batch_size: int, max_requests: int
) -> list[AgentRequest]:
    """Generate example agent requests from a prompt and tool definitions."""
    # Generate agent requests
    structured_llm = llm.with_structured_output(AgentRequestsResponse)
    tool_definitions = format_tool_definitons(tools)
    request_generation_prompt = REQUEST_GENERATION_PROMPT_TEMPLATE.format(agent_prompt=agent_prompt, tools=tool_definitions, num=batch_size)
    messages = [HumanMessage(content=request_generation_prompt)]
    requests = []
    while len(requests) < max_requests:
        res: AgentRequestsResponse = structured_llm.invoke(input=messages)
        requests.extend(res.requests)
    return requests


async def generate_test_cases(requests: list[AgentRequest]) -> list[AgentTestCase]:
    """Generate test cases from a list of agent requests."""
    test_cases: list[AgentTestCase] = []
    for r in requests:
        try:
            response = await get_agent_response(request=r.request)
        except Exception as e:
            print(f"Error generating response for request '{r.request}': {str(e)}")
            continue
        tool_calls = get_tool_calls(response)
        expected_tool_calls = [ToolCall(name=name) for name in {tool.get("name") for tool in tool_calls}]
        last_message = get_messages(response)[-1]
        expected_response = last_message.content
        test_case = AgentTestCase(
            request=r.request,
            expected_response=expected_response,
            expected_tool_calls=expected_tool_calls,
        )
        test_cases.append(test_case)
    return test_cases


async def main():
    """Generate synthetic QnA pairs using the configured LLM (OpenAI or Vertex)."""
    # Load settings
    settings = Settings()
    load_dotenv()

    # Create LLM for structured output
    llm = get_chat_model()
    llm.temperature = 0.7

    # Generate synthetic requests
    tools = await get_tools()
    agent_prompt = get_agent_prompt()
    batch_size = 20
    max_requests = 100
    requests = generate_requests(llm=llm, tools=tools, agent_prompt=agent_prompt, batch_size=batch_size, max_requests=max_requests)
    print(f"Requests generated: {len(requests)}")

    # Create dataset
    model_name = settings.OPENAI_MODEL_NAME if settings.openai_enabled else settings.VERTEX_MODEL_NAME
    dataset = create_dataset(
        name="nps_agent_validation_dataset",
        tags={"stage": "validation", "environment": "dev", "model": model_name, "version": "0.1.0"},
    )

    # Capture expected response and tool calls
    for batch in batched(requests, batch_size):
        test_cases = await generate_test_cases(requests=batch)
        records = [case.to_mlflow() for case in test_cases]

        # Save generations to MLFlow
        dataset.merge_records(records=records)


if __name__ == "__main__":
    asyncio.run(main())
