"""What a request looks like after it is shaped for Oathbreaker's API."""

from __future__ import annotations

import warnings
from typing import Any

import pytest
from mock_api import REQUEST_FIELDS, check
from openai.types.chat import ChatCompletionMessageToolCall

from llama_index.llms.oathbreaker import OathbreakerWarning, UnsupportedByOathbreaker
from llama_index.llms.oathbreaker._requests import ALLOWED_FIELDS, shape_messages, shape_request

MODEL = "oathbreaker-glm-5.3"
USER = {"role": "user", "content": "hi"}
WEATHER = {
    "type": "function",
    "function": {
        "name": "get_weather",
        "description": "Get the weather.",
        "parameters": {"type": "object", "properties": {"city": {"type": "string"}}},
    },
}


def shape(messages: list[Any] | None = None, **fields: Any) -> dict[str, Any]:
    return shape_request({"model": MODEL, "messages": messages or [USER], **fields})[0]


def body(shaped: dict[str, Any]) -> dict[str, Any]:
    """The JSON body the OpenAI SDK sends for these arguments."""
    return {k: v for k, v in shaped.items() if k not in ("extra_headers", "extra_query", "timeout")}


def quiet(**fields: Any) -> dict[str, Any]:
    """Shape a request and fail if doing so warns."""
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        return shape(**fields)


def call(call_id: str = "call_1", arguments: Any = '{"city": "Lisbon"}') -> dict[str, Any]:
    return {
        "id": call_id,
        "type": "function",
        "function": {"name": "get_weather", "arguments": arguments},
    }


def tool_turn(call_id: str = "call_1") -> list[dict[str, Any]]:
    return [
        {"role": "user", "content": "weather?"},
        {"role": "assistant", "content": None, "tool_calls": [call(call_id)]},
        {"role": "tool", "content": "sunny", "tool_call_id": call_id},
    ]


def test_the_package_and_the_stand_in_agree_on_the_request_fields() -> None:
    assert ALLOWED_FIELDS == REQUEST_FIELDS


def test_a_plain_request_is_left_alone() -> None:
    shaped = quiet(
        max_tokens=256, temperature=0.1, top_p=0.9, reasoning_effort="high", stream=False
    )
    assert shaped == {
        "model": MODEL,
        "max_tokens": 256,
        "temperature": 0.1,
        "top_p": 0.9,
        "reasoning_effort": "high",
        "stream": False,
        "messages": [USER],
    }
    check(body(shaped))


def test_fields_that_are_none_are_not_sent() -> None:
    # LlamaIndex sends `tools: None` and `tool_choice: None` for an agent with no
    # tools. The API refuses a field that is null.
    shaped = quiet(tools=None, tool_choice=None, max_tokens=None, response_format=None)
    assert set(shaped) == {"model", "messages"}
    check(body(shaped))


def test_fields_that_cannot_change_the_answer_are_left_out_quietly() -> None:
    shaped = quiet(user="u1", metadata={"a": "b"}, store=True, service_tier="auto", n=1)
    assert set(shaped) == {"model", "messages"}


def test_fields_the_api_does_not_take_are_left_out_with_a_warning() -> None:
    with pytest.warns(OathbreakerWarning, match="`frequency_penalty`, `seed`"):
        shaped = shape(seed=7, frequency_penalty=0.5)
    assert set(shaped) == {"model", "messages"}
    check(body(shaped))


@pytest.mark.parametrize(
    "fields",
    [
        {"n": 2},
        {"logprobs": True},
        {"top_logprobs": 3},
        {"functions": [{"name": "f"}]},
        {"function_call": "auto"},
    ],
)
def test_settings_that_would_change_the_shape_of_the_answer_are_refused(
    fields: dict[str, Any],
) -> None:
    with pytest.raises(UnsupportedByOathbreaker):
        shape(**fields)


def test_stop_sequences_are_taken_out_and_handed_back() -> None:
    request = {"model": MODEL, "messages": [USER]}
    assert shape_request({**request, "stop": ["a", "", "b"]}) == (request, ("a", "b"))
    assert shape_request({**request, "stop": "END"})[1] == ("END",)
    assert shape_request({**request, "stop": None})[1] == ()
    assert shape_request(request)[1] == ()


def test_options_for_the_http_call_are_kept() -> None:
    shaped = quiet(extra_headers={"X-Trace": "1"}, extra_query={"a": "b"}, timeout=30)
    assert shaped["extra_headers"] == {"X-Trace": "1"}
    assert shaped["extra_query"] == {"a": "b"}
    assert shaped["timeout"] == 30


def test_extra_body_is_held_to_the_same_fields() -> None:
    with pytest.warns(OathbreakerWarning, match="`min_p`"):
        shaped = shape(extra_body={"min_p": 0.1, "top_p": 0.5})
    assert shaped["top_p"] == 0.5
    assert "extra_body" not in shaped
    check(body(shaped))


def test_two_output_budgets_become_the_smaller_one() -> None:
    shaped = quiet(max_tokens=500, max_completion_tokens=100)
    assert shaped["max_tokens"] == 100
    assert "max_completion_tokens" not in shaped
    check(body(shaped))


def test_stream_options_go_only_with_a_stream() -> None:
    assert "stream_options" not in quiet(stream=False, stream_options={"include_usage": True})
    with_stream = quiet(stream=True, stream_options={"include_usage": True})
    assert with_stream["stream_options"] == {"include_usage": True}


# Messages


def test_only_the_message_fields_the_api_takes_are_sent() -> None:
    messages = [
        {"role": "system", "content": "be brief", "name": "sys"},
        {"role": "user", "content": "hi", "name": "ada"},
        {"role": "assistant", "content": "hello", "refusal": None, "audio": None, "x": 1},
        {"role": "user", "content": "bye"},
    ]
    assert quiet(messages=messages)["messages"] == [
        {"role": "system", "content": "be brief"},
        {"role": "user", "content": "hi"},
        {"role": "assistant", "content": "hello"},
        {"role": "user", "content": "bye"},
    ]


@pytest.mark.parametrize(
    ("given", "sent"),
    [("developer", "system"), ("chatbot", "assistant"), ("model", "assistant")],
)
def test_roles_from_other_providers_are_sent_as_the_role_they_mean(given: str, sent: str) -> None:
    assert shape_messages([{"role": given, "content": "x"}]) == [{"role": sent, "content": "x"}]


def test_text_parts_are_joined() -> None:
    message = {
        "role": "user",
        "content": [{"type": "text", "text": "one "}, {"type": "text", "text": "two"}],
    }
    assert quiet(messages=[message])["messages"] == [{"role": "user", "content": "one two"}]


@pytest.mark.parametrize(
    "part",
    [
        {"type": "image_url", "image_url": {"url": "https://example.com/cat.png"}},
        {"type": "input_audio", "input_audio": {"data": "AAAA", "format": "mp3"}},
        {
            "type": "file",
            "file": {"filename": "a.pdf", "file_data": "data:application/pdf;base64,AA"},
        },
    ],
)
def test_content_that_is_not_text_is_refused(part: dict[str, Any]) -> None:
    message = {"role": "user", "content": [{"type": "text", "text": "what is this?"}, part]}
    with pytest.raises(UnsupportedByOathbreaker, match="text only"):
        shape(messages=[message])


@pytest.mark.parametrize(
    "message",
    [
        {"role": "function", "name": "add", "content": "3"},
        {"role": "critic", "content": "x"},
        {"role": "assistant", "content": None, "function_call": {"name": "add", "arguments": "{}"}},
    ],
)
def test_roles_and_formats_the_api_does_not_have_are_refused(message: dict[str, Any]) -> None:
    with pytest.raises(UnsupportedByOathbreaker):
        shape(messages=[USER, message])


def test_a_tool_conversation_is_sent_in_the_form_the_api_takes() -> None:
    shaped = quiet(messages=tool_turn(), tools=[WEATHER])
    assert shaped["messages"] == [
        {"role": "user", "content": "weather?"},
        {"role": "assistant", "content": None, "tool_calls": [call()]},
        {"role": "tool", "content": "sunny", "tool_call_id": "call_1"},
    ]
    check(body(shaped))


def test_tool_calls_kept_as_sdk_objects_are_sent_too() -> None:
    # Older LlamaIndex code keeps tool calls as the SDK's objects.
    made = ChatCompletionMessageToolCall.model_validate(call())
    history = [
        tool_turn()[0],
        {"role": "assistant", "content": None, "tool_calls": [made]},
        tool_turn()[2],
    ]
    shaped = quiet(messages=history, tools=[WEATHER])
    assert shaped["messages"][1]["tool_calls"] == [call()]
    check(body(shaped))


def test_reasoning_is_sent_back_with_tool_calls_only() -> None:
    history = [USER, {"role": "assistant", "content": "hello"}, *tool_turn()]
    reasoning = [None, "A greeting.", None, "Need the weather.", None]
    shaped, _ = shape_request({"model": MODEL, "messages": history, "tools": [WEATHER]}, reasoning)
    assert shaped["messages"][1] == {"role": "assistant", "content": "hello"}
    assert shaped["messages"][3]["reasoning_content"] == "Need the weather."
    check(body(shaped))


def test_tool_call_ids_the_api_would_refuse_are_rewritten_on_both_sides() -> None:
    shaped = quiet(messages=tool_turn("toolu:01/A b"), tools=[WEATHER])
    assert shaped["messages"][1]["tool_calls"][0]["id"] == "toolu_01_A_b"
    assert shaped["messages"][2]["tool_call_id"] == "toolu_01_A_b"
    check(body(shaped))


def test_a_tool_call_id_used_twice_is_made_unique() -> None:
    history = [*tool_turn(), {"role": "assistant", "content": "It is sunny."}, *tool_turn()]
    shaped = quiet(messages=history, tools=[WEATHER])
    messages = shaped["messages"]
    assert [messages[1]["tool_calls"][0]["id"], messages[2]["tool_call_id"]] == ["call_1", "call_1"]
    assert [messages[5]["tool_calls"][0]["id"], messages[6]["tool_call_id"]] == ["call_1_2"] * 2
    check(body(shaped))


def test_half_written_tool_arguments_in_a_history_do_not_block_the_conversation() -> None:
    history = tool_turn()
    history[1]["tool_calls"] = [call(arguments='{"city": "Lis')]
    shaped = quiet(messages=history, tools=[WEATHER])
    assert shaped["messages"][1]["tool_calls"][0]["function"]["arguments"] == "{}"
    check(body(shaped))


def test_tool_arguments_given_as_a_dict_are_sent_as_json() -> None:
    history = tool_turn()
    history[1]["tool_calls"] = [call(arguments={"city": "Lisbon"})]
    sent = quiet(messages=history, tools=[WEATHER])["messages"][1]["tool_calls"][0]
    assert sent["function"]["arguments"] == '{"city": "Lisbon"}'


# Tools


def test_tools_are_sent_as_plain_function_definitions() -> None:
    tool = {**WEATHER, "cache_control": {"type": "ephemeral"}}
    shaped = quiet(tools=[tool], tool_choice="auto", parallel_tool_calls=False)
    assert shaped["tools"] == [WEATHER]
    assert shaped["tool_choice"] == "auto"
    assert shaped["parallel_tool_calls"] is False
    check(body(shaped))


def test_strict_tools_are_sent_without_strict_and_say_so() -> None:
    strict = {"type": "function", "function": {**WEATHER["function"], "strict": True}}
    with pytest.warns(OathbreakerWarning, match="`get_weather`"):
        shaped = shape(tools=[strict])
    assert shaped["tools"] == [WEATHER]
    check(body(shaped))


def test_strict_false_is_kept() -> None:
    relaxed = {"type": "function", "function": {**WEATHER["function"], "strict": False}}
    shaped = quiet(tools=[relaxed])
    assert shaped["tools"][0]["function"]["strict"] is False
    check(body(shaped))


def test_tools_that_are_not_functions_are_refused() -> None:
    with pytest.raises(UnsupportedByOathbreaker, match="web_search"):
        shape(tools=[{"type": "web_search"}])


def test_without_tools_there_is_no_tool_choice() -> None:
    assert set(quiet(tools=[], tool_choice="auto", parallel_tool_calls=True)) == {
        "model",
        "messages",
    }


# Response formats


def test_response_formats_keep_what_the_api_takes() -> None:
    assert quiet(response_format={"type": "json_object"})["response_format"] == {
        "type": "json_object"
    }
    schema = {"type": "object", "properties": {}}
    given = {
        "type": "json_schema",
        "json_schema": {"name": "Response[Joke] v2", "schema": schema, "strict": True, "x": 1},
    }
    shaped = quiet(response_format=given)
    assert shaped["response_format"] == {
        "type": "json_schema",
        "json_schema": {"name": "Response_Joke__v2", "schema": schema, "strict": True},
    }
    check(body(shaped))


def test_a_long_description_is_shortened_to_what_the_api_takes() -> None:
    schema = {"type": "object", "properties": {}}
    given = {
        "type": "json_schema",
        "json_schema": {"name": "joke", "schema": schema, "description": "é" * 2000},
    }
    sent = quiet(response_format=given)["response_format"]["json_schema"]
    assert len(sent["description"].encode()) == 1024


@pytest.mark.parametrize("value", [{"type": "text"}, "json", {"type": "json_schema"}])
def test_response_formats_the_api_does_not_have_are_refused(value: Any) -> None:
    with pytest.raises(UnsupportedByOathbreaker, match="response_format"):
        shape(response_format=value)
