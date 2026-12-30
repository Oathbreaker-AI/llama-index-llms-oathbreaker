"""`Oathbreaker` against a local stand-in for the API.

The stand-in refuses what the API reference says the API refuses, so these
tests fail if a request carries anything the API does not take.
"""

from __future__ import annotations

from typing import Any

import openai
import pytest
from llama_index.core.agent.workflow import FunctionAgent, ReActAgent
from llama_index.core.base.llms.types import (
    ChatMessage,
    ImageBlock,
    TextBlock,
    ThinkingBlock,
    ToolCallBlock,
)
from llama_index.core.prompts import PromptTemplate
from llama_index.core.tools import FunctionTool
from mock_api import MODELS, NO_CREDIT_KEY, RATE_LIMITED_KEY, REASONING, MockApi
from pydantic import BaseModel, Field

from llama_index.llms.oathbreaker import (
    IncompleteToolCallError,
    Oathbreaker,
    OathbreakerWarning,
    UnsupportedByOathbreaker,
    __version__,
)
from llama_index.llms.oathbreaker._models import MODELS as OUR_MODELS

MODEL = "oathbreaker-glm-5.3"


def get_weather(city: str) -> str:
    """Get the weather in a city."""
    return f"Sunny in {city}."


WEATHER = FunctionTool.from_defaults(get_weather)


class Joke(BaseModel):
    """A joke to tell the user."""

    setup: str = Field(description="The setup of the joke")
    punchline: str = Field(description="The punchline of the joke")


def make(api: MockApi, **settings: Any) -> Oathbreaker:
    return Oathbreaker(**{"model": MODEL, "api_key": api.key, "api_base": api.base_url, **settings})


def user(text: str) -> ChatMessage:
    return ChatMessage(role="user", content=text)


def test_the_stand_in_serves_the_models_this_package_knows() -> None:
    assert {name: (context, output) for name, (_, context, output) in MODELS.items()} == OUR_MODELS


# Setting up


def test_the_key_and_address_come_from_oathbreaker_variables(
    api: MockApi, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("OATHBREAKER_API_KEY", api.key)
    monkeypatch.setenv("OATHBREAKER_BASE_URL", api.base_url)
    assert str(Oathbreaker(model=MODEL).complete("Reply with exactly: ready")) == "ready"


def test_defaults() -> None:
    llm = Oathbreaker(model="oathbreaker-kimi-k3.1-pro", api_key="k")
    assert llm.api_base == "https://oathbreaker.ai/v1"
    assert llm.timeout == 650
    assert llm.max_retries == 0
    assert llm.metadata.context_window == 524_288
    assert llm.metadata.is_chat_model is True
    assert llm.metadata.is_function_calling_model is True
    assert llm.class_name() == "Oathbreaker"
    assert Oathbreaker(model=MODEL, api_key="k").metadata.context_window == 1_048_576
    assert Oathbreaker(model="a-model-added-later", api_key="k").metadata.context_window == 131_072
    hy41 = Oathbreaker(model="oathbreaker-hy4.1-flash", api_key="k")
    assert hy41.metadata.context_window == 356_882
    glimmer = Oathbreaker(model="oathbreaker-muse-glimmer-1.5", api_key="k")
    assert glimmer.metadata.context_window == 131_072
    glm54 = Oathbreaker(model="oathbreaker-glm-5.4", api_key="k")
    assert glm54.metadata.context_window == 1_048_576
    qwen4 = Oathbreaker(model="oathbreaker-qwen4-35b-a3b", api_key="k")
    assert qwen4.metadata.context_window == 524_288
    for deepseek in ("oathbreaker-deepseek-v4.1-flash", "oathbreaker-deepseek-v4.1-flash-1214"):
        assert Oathbreaker(model=deepseek, api_key="k").metadata.context_window == 1_048_576
    assert (
        Oathbreaker(model=MODEL, api_key="k", context_window=1000).metadata.context_window == 1000
    )


def test_a_missing_key_is_an_error_even_with_an_openai_key_set(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("OPENAI_API_KEY", "sk-openai-key")
    with pytest.raises(ValueError, match="OATHBREAKER_API_KEY"):
        Oathbreaker(model=MODEL)


@pytest.mark.parametrize("authorization", ["Authorization", "authorization", "AUTHORIZATION"])
async def test_nothing_from_an_openai_setup_reaches_oathbreaker(
    api: MockApi, monkeypatch: pytest.MonkeyPatch, authorization: str
) -> None:
    monkeypatch.setenv("OPENAI_API_KEY", "sk-openai-key")
    monkeypatch.setenv("OPENAI_ADMIN_KEY", "sk-admin-key")
    monkeypatch.setenv("OPENAI_BASE_URL", "http://127.0.0.1:9/v1")
    monkeypatch.setenv("OPENAI_API_BASE", "http://127.0.0.1:9/v1")
    monkeypatch.setenv("OPENAI_ORG_ID", "org-secret")
    monkeypatch.setenv("OPENAI_PROJECT_ID", "proj-secret")
    monkeypatch.setenv(
        "OPENAI_CUSTOM_HEADERS",
        f"{authorization}: Bearer sk-ambient\nX-Corp-Token: corp-secret",
    )
    llm = make(api)
    assert llm.chat([user("Reply with exactly: ok")]).message.content == "ok"
    assert (await llm.achat([user("Reply with exactly: ok")])).message.content == "ok"
    assert len(api.requests) == 2
    for request in api.requests:
        assert request.headers["authorization"] == f"Bearer {api.key}"
        sent = " ".join(f"{name}={value}" for name, value in request.headers.items())
        for secret in ("sk-openai", "sk-admin", "sk-ambient", "org-secret", "proj-secret", "corp-"):
            assert secret not in sent
        assert "openai-organization" not in request.headers
        assert "openai-project" not in request.headers
        assert "x-corp-token" not in request.headers


def test_requests_name_this_package(api: MockApi) -> None:
    make(api).complete("hi")
    assert api.last.headers["user-agent"] == f"llama-index-llms-oathbreaker/{__version__}"
    assert api.last.path == "/v1/chat/completions"


def test_your_own_headers_are_sent(api: MockApi) -> None:
    make(api, default_headers={"User-Agent": "my-app/1.0", "X-Mine": "yes"}).complete("hi")
    assert api.last.headers["user-agent"] == "my-app/1.0"
    assert api.last.headers["x-mine"] == "yes"


# One answer


def test_chat(api: MockApi) -> None:
    response = make(api).chat([user("Reply with exactly: Oathbreaker connected.")])
    assert api.last.body == {
        "model": MODEL,
        "stream": False,
        "temperature": 0.1,
        "messages": [{"role": "user", "content": "Reply with exactly: Oathbreaker connected."}],
    }
    assert response.message.content == "Oathbreaker connected."
    assert response.message.blocks == [
        ThinkingBlock(content=REASONING),
        TextBlock(text="Oathbreaker connected."),
    ]
    assert response.additional_kwargs["total_tokens"] > 0


def test_settings_are_sent_under_the_names_the_api_takes(api: MockApi) -> None:
    llm = make(api, max_tokens=2048, temperature=0.3, reasoning_effort="max")
    llm.chat([ChatMessage(role="system", content="Be brief."), user("hi")])
    assert api.last.body == {
        "model": MODEL,
        "stream": False,
        "max_tokens": 2048,
        "temperature": 0.3,
        "reasoning_effort": "max",
        "messages": [{"role": "system", "content": "Be brief."}, {"role": "user", "content": "hi"}],
    }


def test_settings_for_one_call(api: MockApi) -> None:
    make(api, reasoning_effort="low").chat([user("hi")], reasoning_effort="high", max_tokens=50)
    assert api.last.body["reasoning_effort"] == "high"
    assert api.last.body["max_tokens"] == 50


def test_complete(api: MockApi) -> None:
    assert make(api).complete("Reply with exactly: done").text == "done"


async def test_async(api: MockApi) -> None:
    llm = make(api)
    assert (await llm.achat([user("Reply with exactly: a")])).message.content == "a"
    assert (await llm.acomplete("Reply with exactly: b")).text == "b"


def test_an_answer_cut_off_by_the_output_budget_says_so(api: MockApi) -> None:
    response = make(api).chat([user("[[length]]")])
    assert not response.message.content
    assert response.raw.choices[0].finish_reason == "length"


def test_images_are_refused_before_anything_is_sent(api: MockApi) -> None:
    picture = ChatMessage(
        role="user",
        blocks=[TextBlock(text="What is this?"), ImageBlock(url="https://example.com/cat.png")],
    )
    with pytest.raises(UnsupportedByOathbreaker, match="text only"):
        make(api).chat([picture])
    assert api.requests == []


# Streaming


def test_stream_chat(api: MockApi) -> None:
    responses = list(make(api).stream_chat([user("Reply with exactly: one two three four")]))
    assert "".join(response.delta or "" for response in responses) == "one two three four"
    last = responses[-1]
    assert last.message.content == "one two three four"
    assert last.message.blocks[0] == ThinkingBlock(content=REASONING)
    assert last.additional_kwargs["total_tokens"] > 0
    assert api.last.body["stream"] is True


async def test_astream_chat(api: MockApi) -> None:
    stream = await make(api).astream_chat([user("Reply with exactly: one two three four")])
    responses = [response async for response in stream]
    assert responses[-1].message.content == "one two three four"
    assert responses[-1].additional_kwargs["total_tokens"] > 0


def test_stream_complete(api: MockApi) -> None:
    pieces = [r.delta or "" for r in make(api).stream_complete("Reply with exactly: a b c")]
    assert "".join(pieces) == "a b c"


# Tools


def test_a_tool_conversation(api: MockApi) -> None:
    llm = make(api)
    question = user("[[tool]] What is the weather in Lisbon?")
    asked = llm.chat_with_tools([WEATHER], chat_history=[question])
    calls = llm.get_tool_calls_from_response(asked)
    assert [(c.tool_name, c.tool_kwargs) for c in calls] == [("get_weather", {"city": "test"})]
    sent = api.last.body
    assert sent["tools"][0]["function"]["name"] == "get_weather"
    assert sent["tool_choice"] == "auto"

    result = ChatMessage(
        role="tool",
        content=str(WEATHER(**calls[0].tool_kwargs)),
        additional_kwargs={"tool_call_id": calls[0].tool_id},
    )
    answer = llm.chat_with_tools([WEATHER], chat_history=[question, asked.message, result])
    assert answer.message.content == "Tool result received: Sunny in test."
    messages = api.last.body["messages"]
    assert messages[1] == {
        "role": "assistant",
        "content": None,
        "tool_calls": [
            {
                "id": calls[0].tool_id,
                "type": "function",
                "function": {"name": "get_weather", "arguments": '{"city": "test"}'},
            }
        ],
        "reasoning_content": REASONING,
    }
    assert messages[2] == {
        "role": "tool",
        "content": "Sunny in test.",
        "tool_call_id": calls[0].tool_id,
    }


def test_a_streamed_tool_call_is_put_together(api: MockApi) -> None:
    llm = make(api)
    stream = llm.stream_chat_with_tools(
        [WEATHER], user_msg="[[two]] weather in two places", allow_parallel_tool_calls=True
    )
    last = list(stream)[-1]
    calls = llm.get_tool_calls_from_response(last)
    assert [(c.tool_name, c.tool_kwargs) for c in calls] == [("get_weather", {"city": "test"})] * 2
    assert len({c.tool_id for c in calls}) == 2
    assert any(isinstance(block, ToolCallBlock) for block in last.message.blocks)


def test_a_tool_call_cut_off_at_the_output_limit_is_an_error(api: MockApi) -> None:
    # The API reference says never to run an incomplete tool call. Left alone,
    # LlamaIndex fills in the end of the call's arguments and hands the call on
    # as if it were whole.
    llm = make(api)
    with pytest.raises(IncompleteToolCallError, match="max_tokens"):
        llm.chat_with_tools([WEATHER], user_msg="[[cut]] weather?")
    with pytest.raises(IncompleteToolCallError, match="max_tokens"):
        list(llm.stream_chat_with_tools([WEATHER], user_msg="[[cut]] weather?"))


async def test_a_tool_call_cut_off_at_the_output_limit_is_an_error_async(api: MockApi) -> None:
    llm = make(api)
    with pytest.raises(IncompleteToolCallError):
        await llm.achat_with_tools([WEATHER], user_msg="[[cut]] weather?")
    stream = await llm.astream_chat_with_tools([WEATHER], user_msg="[[cut]] weather?")
    with pytest.raises(IncompleteToolCallError):
        [response async for response in stream]


async def test_an_agent_does_not_run_a_cut_off_tool_call(api: MockApi) -> None:
    ran: list[str] = []

    def record(city: str) -> str:
        """Look up the weather in a city."""
        ran.append(city)
        return "Sunny"

    agent = FunctionAgent(tools=[FunctionTool.from_defaults(record)], llm=make(api))
    with pytest.raises(Exception, match="output limit"):
        await agent.run("[[cut]] weather?")
    assert ran == []


def test_whole_tool_calls_at_the_output_limit_are_passed_on() -> None:
    from types import SimpleNamespace as Fake

    from llama_index.llms.oathbreaker.base import _raise_if_cut_off, _ToolCallWatch

    def answer(finish: str, arguments: str) -> Any:
        call = Fake(function=Fake(name="f", arguments=arguments))
        return Fake(choices=[Fake(finish_reason=finish, message=Fake(tool_calls=[call]))])

    _raise_if_cut_off(answer("length", '{"city": "Paris"}'))
    _raise_if_cut_off(answer("tool_calls", '{"city": "Par'))
    for cut in ('{"city": "Par', "", '"Paris"'):
        with pytest.raises(IncompleteToolCallError):
            _raise_if_cut_off(answer("length", cut))

    def piece(arguments: str, finish: str | None = None) -> Any:
        call = Fake(index=0, function=Fake(arguments=arguments))
        return Fake(choices=[Fake(finish_reason=finish, delta=Fake(tool_calls=[call]))])

    watch = _ToolCallWatch()
    for chunk in (piece('{"city": '), piece('"Paris"}', "length")):
        watch.see(chunk)
    watch.check()

    watch = _ToolCallWatch()
    for chunk in (piece('{"city": '), piece('"Par', "length")):
        watch.see(chunk)
    with pytest.raises(IncompleteToolCallError):
        watch.check()


def test_a_stream_that_fails_after_it_started_is_an_error(api: MockApi) -> None:
    seen: list[str] = []
    stream = make(api).stream_chat([user("[[interrupted]]")])

    def read() -> None:
        seen.extend(response.delta or "" for response in stream)

    with pytest.raises(openai.APIError, match="The response was interrupted"):
        read()
    assert "".join(seen) == "This "
    assert len(api.requests) == 1


def test_no_tools_means_no_tool_fields(api: MockApi) -> None:
    # LlamaIndex writes `tools: None` here, which the API refuses.
    response = make(api).chat_with_tools([], user_msg="Reply with exactly: no tools needed")
    assert response.message.content == "no tools needed"
    assert set(api.last.body) == {"model", "messages", "stream", "temperature"}


def test_strict_tools_are_sent_without_strict_and_say_so(api: MockApi) -> None:
    llm = make(api, strict=True)
    with pytest.warns(OathbreakerWarning, match="strict"):
        response = llm.chat_with_tools([WEATHER], user_msg="[[tool]] weather?")
    assert llm.get_tool_calls_from_response(response)
    assert "strict" not in api.last.body["tools"][0]["function"]


def test_a_required_tool(api: MockApi) -> None:
    make(api).chat_with_tools([WEATHER], user_msg="hi", tool_required=True)
    assert api.last.body["tool_choice"] == "required"
    make(api).chat_with_tools([WEATHER], user_msg="hi", tool_choice="get_weather")
    assert api.last.body["tool_choice"] == {"type": "function", "function": {"name": "get_weather"}}


# Agents


async def test_a_function_agent_runs_a_tool_and_answers(api: MockApi) -> None:
    agent = FunctionAgent(tools=[WEATHER], llm=make(api), system_prompt="Be brief.")
    answer = await agent.run("[[tool]] Weather in Lisbon?")
    assert str(answer) == "Tool result received: Sunny in test."
    first, second = api.completions
    assert first["messages"][0] == {"role": "system", "content": "Be brief."}
    assert second["messages"][2]["reasoning_content"] == REASONING
    assert second["messages"][3]["role"] == "tool"


async def test_a_function_agent_without_tools_answers(api: MockApi) -> None:
    agent = FunctionAgent(tools=[], llm=make(api))
    assert str(await agent.run("Reply with exactly: no tools needed")) == "no tools needed"


async def test_a_react_agent_answers(api: MockApi) -> None:
    agent = ReActAgent(tools=[WEATHER], llm=make(api))
    answer = await agent.run("Reply with exactly: Thought: I can answer.\nAnswer: done")
    assert str(answer) == "done"


# Structured output


def test_structured_predict_calls_a_tool_by_default(api: MockApi) -> None:
    joke = make(api).structured_predict(
        Joke, PromptTemplate("Tell a joke about {topic}"), topic="x"
    )
    assert joke == Joke(setup="test", punchline="test")
    assert api.last.body["tool_choice"] == "required"
    assert "response_format" not in api.last.body


def test_structured_predict_with_a_response_format(api: MockApi) -> None:
    llm = make(api, should_use_structured_outputs=True)
    joke = llm.structured_predict(Joke, PromptTemplate("Tell a joke about {topic}"), topic="x")
    assert joke == Joke(setup="test", punchline="test")
    spec = api.last.body["response_format"]["json_schema"]
    assert spec["name"] == "Joke"
    assert "tools" not in api.last.body


async def test_structured_predict_async(api: MockApi) -> None:
    prompt = PromptTemplate("Tell a joke about {topic}")
    joke = await make(api).astructured_predict(Joke, prompt, topic="x")
    assert joke == Joke(setup="test", punchline="test")


# Stop sequences

STOPPED = "Reply with exactly: Thought: look it up\nObservation: made up\nFinal"


def test_stop_sequences_cut_the_answer(api: MockApi) -> None:
    with pytest.warns(OathbreakerWarning, match="stop sequences"):
        response = make(api).chat([user(STOPPED)], stop=["\nObservation:"])
    assert response.message.content == "Thought: look it up"
    assert response.raw.choices[0].finish_reason == "stop"
    assert response.additional_kwargs["total_tokens"] > 0
    assert "stop" not in api.last.body


def test_stop_sequences_set_on_the_llm(api: MockApi) -> None:
    llm = make(api, additional_kwargs={"stop": ["\nObservation:"]})
    with pytest.warns(OathbreakerWarning):
        assert llm.complete(STOPPED).text == "Thought: look it up"
    assert "stop" not in api.last.body


def test_stop_sequences_cut_a_stream_and_still_report_usage(api: MockApi) -> None:
    with pytest.warns(OathbreakerWarning):
        responses = list(make(api).stream_chat([user(STOPPED)], stop=["\nObservation:"]))
    assert "".join(response.delta or "" for response in responses) == "Thought: look it up"
    assert responses[-1].message.content == "Thought: look it up"
    assert responses[-1].additional_kwargs["total_tokens"] > 0
    finishes = [r.raw.choices[0].finish_reason for r in responses if r.raw.choices]
    assert finishes[-1] == "stop"


async def test_stop_sequences_cut_async_answers_and_streams(api: MockApi) -> None:
    llm = make(api)
    with pytest.warns(OathbreakerWarning):
        response = await llm.achat([user(STOPPED)], stop="\nObservation:")
    assert response.message.content == "Thought: look it up"
    stream = await llm.astream_chat([user(STOPPED)], stop=["\nObservation:"])
    with pytest.warns(OathbreakerWarning):
        responses = [response async for response in stream]
    assert responses[-1].message.content == "Thought: look it up"
    assert responses[-1].additional_kwargs["total_tokens"] > 0


def test_a_stream_without_its_stop_sequence_arrives_whole(api: MockApi) -> None:
    text = "a\nObstacle ahead\nOb"
    with pytest.warns(OathbreakerWarning):
        responses = list(
            make(api).stream_chat([user(f"Reply with exactly: {text}")], stop=["\nObservation:"])
        )
    assert "".join(response.delta or "" for response in responses) == text


# Settings the API does not take


def test_settings_the_api_does_not_take_are_left_out_with_a_warning(api: MockApi) -> None:
    llm = make(api, additional_kwargs={"seed": 7, "frequency_penalty": 0.5})
    with pytest.warns(OathbreakerWarning, match="`frequency_penalty`, `seed`"):
        assert llm.complete("Reply with exactly: ok").text == "ok"
    assert set(api.last.body) == {"model", "messages", "stream", "temperature"}


def test_settings_that_would_change_the_shape_of_the_answer_are_refused(api: MockApi) -> None:
    with pytest.raises(UnsupportedByOathbreaker, match="log probabilities"):
        make(api, logprobs=True, top_logprobs=2).complete("hi")
    with pytest.raises(UnsupportedByOathbreaker, match="one answer"):
        make(api, additional_kwargs={"n": 2}).complete("hi")
    assert api.requests == []


# Errors


def test_a_wrong_key(api: MockApi) -> None:
    with pytest.raises(openai.AuthenticationError, match="Provide a valid Oathbreaker API key"):
        make(api, api_key="not-the-key").complete("hi")


def test_no_credit(api: MockApi) -> None:
    with pytest.raises(openai.APIStatusError) as caught:
        make(api, api_key=NO_CREDIT_KEY).complete("hi")
    assert caught.value.status_code == 402
    assert caught.value.code == "insufficient_credit"


def test_a_failed_request_is_sent_once(api: MockApi) -> None:
    with pytest.raises(openai.RateLimitError):
        make(api, api_key=RATE_LIMITED_KEY).complete("hi")
    with pytest.raises(openai.InternalServerError):
        make(api).complete("[[down]]")
    assert len(api.requests) == 2


def test_a_request_that_is_too_long_says_so(api: MockApi) -> None:
    with pytest.raises(openai.BadRequestError, match="maximum context length") as caught:
        make(api).complete("[[context]]")
    assert caught.value.code == "context_limit"
