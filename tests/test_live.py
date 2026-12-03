"""A few real requests, one per feature, on the cheapest model.

Each test sends one or two small requests and spends a fraction of a cent.
They are skipped unless `OATHBREAKER_API_KEY` is set. Set
`OATHBREAKER_TEST_MODEL` to run them on another model.
"""

from __future__ import annotations

import os

import pytest
from llama_index.core.agent.workflow import FunctionAgent
from llama_index.core.base.llms.types import ChatMessage
from llama_index.core.prompts import PromptTemplate
from llama_index.core.tools import FunctionTool
from pydantic import BaseModel, Field

from llama_index.llms.oathbreaker import Oathbreaker

pytestmark = [
    pytest.mark.live,
    pytest.mark.skipif(
        not os.environ.get("OATHBREAKER_API_KEY"), reason="OATHBREAKER_API_KEY is not set"
    ),
]

MODEL = os.environ.get("OATHBREAKER_TEST_MODEL", "oathbreaker-glm-5.3-flash")


@pytest.fixture
def llm() -> Oathbreaker:
    # Reasoning shares the output budget, so it is not set tight.
    return Oathbreaker(model=MODEL, max_tokens=2048, reasoning_effort="low")


def get_weather(city: str) -> str:
    """Get the current weather in a city."""
    return f"It is 21 degrees and sunny in {city}."


class Capital(BaseModel):
    """The capital of a country."""

    country: str = Field(description="The country asked about")
    capital: str = Field(description="Its capital city")


def test_complete(llm: Oathbreaker) -> None:
    response = llm.complete("Reply with exactly: Oathbreaker connected.")
    assert "Oathbreaker connected" in response.text
    assert response.additional_kwargs["total_tokens"] > 0


def test_stream_chat(llm: Oathbreaker) -> None:
    question = ChatMessage(role="user", content="Count from 1 to 5, separated by spaces.")
    responses = list(llm.stream_chat([question]))
    assert "3" in (responses[-1].message.content or "")
    assert responses[-1].additional_kwargs["total_tokens"] > 0


async def test_an_agent_uses_a_tool(llm: Oathbreaker) -> None:
    agent = FunctionAgent(tools=[FunctionTool.from_defaults(get_weather)], llm=llm)
    answer = await agent.run("What is the weather in Lisbon? Use the tool.")
    assert "21" in str(answer)


def test_structured_predict(llm: Oathbreaker) -> None:
    prompt = PromptTemplate("What is the capital of {country}?")
    result = llm.structured_predict(Capital, prompt, country="Portugal")
    assert "lisbon" in result.capital.lower()


def test_a_stop_sequence(llm: Oathbreaker) -> None:
    question = ChatMessage(role="user", content="Write the letters A B C D E, separated by spaces.")
    with pytest.warns(UserWarning, match="stop sequences"):
        response = llm.chat([question], stop=["D"])
    assert "D" not in (response.message.content or "")
    assert "A" in (response.message.content or "")
