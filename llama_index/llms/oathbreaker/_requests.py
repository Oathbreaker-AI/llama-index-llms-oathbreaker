"""Shape a Chat Completions request into the form Oathbreaker's API accepts.

The API takes a fixed set of request fields and refuses a request that carries
any other one, or one that is `null` (HTTP 400), before any credit is reserved.
The list is published at https://oathbreaker.ai/docs#requests. LlamaIndex
writes requests for OpenAI, which is more forgiving: an agent with no tools
sends `"tools": null`, and settings such as `seed` or `stop` pass straight
through. Every request goes through `shape_request` before it is sent.
"""

from __future__ import annotations

import json
import re
import warnings
from collections.abc import Mapping, Sequence
from typing import Any

# Every top-level field POST /v1/chat/completions accepts.
ALLOWED_FIELDS: frozenset[str] = frozenset(
    {
        "model",
        "messages",
        "max_tokens",
        "max_completion_tokens",
        "temperature",
        "top_p",
        "stream",
        "stream_options",
        "reasoning_effort",
        "response_format",
        "tools",
        "tool_choice",
        "parallel_tool_calls",
    }
)

# Options for the HTTP call itself. They are not part of the request body.
_CLIENT_OPTIONS: frozenset[str] = frozenset({"extra_headers", "extra_query", "timeout"})

# Bookkeeping fields. Leaving them out cannot change an answer, so they are
# left out without a warning.
_BOOKKEEPING: frozenset[str] = frozenset(
    {
        "user",
        "metadata",
        "store",
        "service_tier",
        "prompt_cache_key",
        "prompt_cache_retention",
        "safety_identifier",
    }
)

_NAME = re.compile(r"^[A-Za-z0-9_-]{1,64}$")
_TOOL_CALL_ID = re.compile(r"^[A-Za-z0-9_-]{1,128}$")
_ROLES = {
    "system": "system",
    "developer": "system",
    "user": "user",
    "assistant": "assistant",
    "chatbot": "assistant",
    "model": "assistant",
    "tool": "tool",
}
_DESCRIPTION_BYTES = 1024


class UnsupportedByOathbreaker(ValueError):
    """The request asks for something Oathbreaker's API does not offer."""


class OathbreakerWarning(UserWarning):
    """The request was changed so that Oathbreaker's API accepts it.

    Python shows each of these once. To silence them, or to turn them into
    errors while testing, filter on this class with the `warnings` module.
    """


def _warn(message: str) -> None:
    warnings.warn(message, OathbreakerWarning, stacklevel=3)


def _get(item: Any, key: str) -> Any:
    """Read `key` from a dict or from an OpenAI SDK object."""
    if isinstance(item, Mapping):
        return item.get(key)
    return getattr(item, key, None)


def _text(content: Any, *, role: str) -> str | None:
    """Join a message's text parts into one string. The models read text only."""
    if content is None or isinstance(content, str):
        return content
    if not isinstance(content, Sequence):
        return str(content)
    parts: list[str] = []
    for part in content:
        if isinstance(part, str):
            parts.append(part)
        elif _get(part, "type") == "text":
            parts.append(str(_get(part, "text") or ""))
        else:
            msg = (
                f"Oathbreaker models read text only, and this {role} message has a "
                f"{_get(part, 'type')!r} part. Take images, audio and files out of the message."
            )
            raise UnsupportedByOathbreaker(msg)
    return "".join(parts)


def _arguments(raw: Any) -> str:
    """Return tool call arguments as the JSON object string the API requires.

    An answer cut off at the output limit can leave half-written arguments in
    the history. The API refuses those, which would block every later request
    in the conversation, so they are sent as an empty object.
    """
    if isinstance(raw, Mapping):
        return json.dumps(dict(raw))
    if isinstance(raw, str):
        try:
            if isinstance(json.loads(raw), dict):
                return raw
        except ValueError:
            pass
    return "{}"


class _CallIds:
    """Rewrite tool call ids the API would refuse.

    The API takes ids of 1 to 128 letters, digits, `_` and `-`, and each id may
    be used once in a conversation. A history that came from another provider
    can break both rules, so an id is rewritten the same way on the assistant
    message that makes the call and on the tool message that answers it.
    """

    def __init__(self) -> None:
        self._used: set[str] = set()
        self._waiting: dict[str, list[str]] = {}

    def call(self, original: Any) -> str:
        text = original if isinstance(original, str) else ""
        clean = re.sub(r"[^A-Za-z0-9_-]", "_", text)[:128] or "call"
        candidate, attempt = clean, 1
        while candidate in self._used:
            attempt += 1
            suffix = f"_{attempt}"
            candidate = clean[: 128 - len(suffix)] + suffix
        self._used.add(candidate)
        self._waiting.setdefault(text, []).append(candidate)
        return candidate

    def result(self, original: Any) -> str:
        text = original if isinstance(original, str) else ""
        waiting = self._waiting.get(text)
        if waiting:
            return waiting.pop(0)
        if _TOOL_CALL_ID.match(text):
            return text
        return re.sub(r"[^A-Za-z0-9_-]", "_", text)[:128] or "call"


def shape_messages(
    messages: Sequence[Any], reasoning: Sequence[str | None] = ()
) -> list[dict[str, Any]]:
    """Rebuild each message with only the fields the API takes.

    Args:
        messages: The messages as LlamaIndex's OpenAI conversion wrote them.
        reasoning: The reasoning text each message came with, in the same order.
            LlamaIndex leaves it out of the messages it writes.

    Returns:
        Messages with a role, text content and, where they apply, `tool_calls`,
        `tool_call_id` and, on a message that calls tools, `reasoning_content`.

    Raises:
        UnsupportedByOathbreaker: For a role or a content type the API has none of.
    """
    ids = _CallIds()
    shaped: list[dict[str, Any]] = []
    for index, source in enumerate(messages):
        given = _get(source, "role")
        if given == "function" or _get(source, "function_call") is not None:
            msg = (
                "Oathbreaker supports tool calling with `tools`, not the older "
                "`functions` format. Use tool messages instead of function messages."
            )
            raise UnsupportedByOathbreaker(msg)
        role = _ROLES.get(str(getattr(given, "value", given)))
        if role is None:
            msg = (
                "Oathbreaker accepts system, user, assistant and tool messages. "
                f"Got a message with the role {given!r}."
            )
            raise UnsupportedByOathbreaker(msg)
        content = _text(_get(source, "content"), role=role)
        message: dict[str, Any] = {"role": role, "content": content or ""}
        if role == "assistant":
            calls = _get(source, "tool_calls")
            if calls:
                message["tool_calls"] = [
                    {
                        "id": ids.call(_get(call, "id")),
                        "type": "function",
                        "function": {
                            "name": _get(_get(call, "function"), "name"),
                            "arguments": _arguments(_get(_get(call, "function"), "arguments")),
                        },
                    }
                    for call in calls
                ]
                message["content"] = content or None
                thought = reasoning[index] if index < len(reasoning) else None
                thought = thought or _get(source, "reasoning_content") or _get(source, "reasoning")
                if isinstance(thought, str) and thought:
                    # The API asks for the reasoning behind a tool call to be
                    # sent back with it. Reasoning behind a plain answer is not
                    # sent again: it would be charged as input on every turn.
                    message["reasoning_content"] = thought
        elif role == "tool":
            message["tool_call_id"] = ids.result(_get(source, "tool_call_id"))
        shaped.append(message)
    return shaped


def _shape_tools(tools: Any) -> tuple[list[dict[str, Any]], list[str]]:
    """Return the tools as plain function definitions, and the names sent without strict."""
    shaped: list[dict[str, Any]] = []
    not_strict: list[str] = []
    for tool in tools:
        function = _get(tool, "function")
        if _get(tool, "type") != "function" or not isinstance(function, Mapping):
            msg = (
                "Oathbreaker supports function tools only, and got a tool of type "
                f"{_get(tool, 'type')!r}. Hosted tools such as web search are not offered."
            )
            raise UnsupportedByOathbreaker(msg)
        definition = {
            key: function[key]
            for key in ("name", "description", "parameters")
            if function.get(key) is not None
        }
        if function.get("strict") is True:
            not_strict.append(str(function.get("name")))
        elif function.get("strict") is False:
            definition["strict"] = False
        shaped.append({"type": "function", "function": definition})
    return shaped, not_strict


def _fit(text: str, limit: int) -> str:
    """Shorten `text` to at most `limit` bytes of UTF-8."""
    return text.encode("utf-8")[:limit].decode("utf-8", errors="ignore")


def _shape_response_format(value: Any) -> dict[str, Any]:
    """Keep the parts of a `response_format` the API takes."""
    if isinstance(value, Mapping) and value.get("type") == "json_object":
        return {"type": "json_object"}
    spec = value.get("json_schema") if isinstance(value, Mapping) else None
    if (
        not isinstance(value, Mapping)
        or value.get("type") != "json_schema"
        or not isinstance(spec, Mapping)
        or not isinstance(spec.get("schema"), Mapping)
    ):
        msg = (
            "Oathbreaker takes `response_format` as "
            '{"type": "json_object"} or {"type": "json_schema", "json_schema": '
            '{"name": ..., "schema": ...}}.'
        )
        raise UnsupportedByOathbreaker(msg)
    name = str(spec.get("name") or "response")
    if not _NAME.match(name):
        name = re.sub(r"[^A-Za-z0-9_-]", "_", name)[:64] or "response"
    shaped: dict[str, Any] = {"name": name, "schema": spec["schema"]}
    if isinstance(spec.get("description"), str) and spec["description"]:
        shaped["description"] = _fit(spec["description"], _DESCRIPTION_BYTES)
    if isinstance(spec.get("strict"), bool):
        shaped["strict"] = spec["strict"]
    return {"type": "json_schema", "json_schema": shaped}


def shape_request(
    request: Mapping[str, Any], reasoning: Sequence[str | None] = ()
) -> tuple[dict[str, Any], tuple[str, ...]]:
    """Return the request with only what Oathbreaker's API accepts.

    Args:
        request: The arguments LlamaIndex built for `chat.completions.create`.
        reasoning: The reasoning text each message came with, in order.

    Returns:
        The arguments to send, and the stop sequences taken out of them. The API
        has no stop sequences, so the caller applies them to the answer.

    Raises:
        UnsupportedByOathbreaker: When a setting would change the shape of the
            answer (`n` above 1, `logprobs`, the `functions` format), or the
            request uses a message or tool type the API has none of.
    """
    fields = dict(request)
    extra_body = fields.pop("extra_body", None)
    if isinstance(extra_body, Mapping):
        # The SDK merges `extra_body` into the request body, so its keys are
        # request fields like any other.
        for key, value in extra_body.items():
            fields.setdefault(key, value)

    stop = fields.pop("stop", None)
    stops = (stop,) if isinstance(stop, str) else tuple(stop or ())
    stops = tuple(item for item in stops if isinstance(item, str) and item)

    shaped: dict[str, Any] = {}
    left_out: list[str] = []
    for key, value in fields.items():
        if value is None or key == "messages":
            # The API refuses a field that is null. Leaving it out says the same.
            continue
        if key in ALLOWED_FIELDS or key in _CLIENT_OPTIONS:
            shaped[key] = value
        elif key in _BOOKKEEPING:
            continue
        elif key == "n":
            if value != 1:
                msg = "Oathbreaker returns one answer per request, so `n` must be 1."
                raise UnsupportedByOathbreaker(msg)
        elif key in ("logprobs", "top_logprobs"):
            if value:
                msg = f"Oathbreaker does not return log probabilities. Remove `{key}`."
                raise UnsupportedByOathbreaker(msg)
        elif key in ("functions", "function_call"):
            msg = (
                "Oathbreaker supports tool calling with `tools`, not the older "
                f"`functions` format. Remove `{key}` and pass tools instead."
            )
            raise UnsupportedByOathbreaker(msg)
        else:
            left_out.append(key)

    if left_out:
        names = ", ".join(f"`{name}`" for name in sorted(left_out))
        _warn(
            f"Oathbreaker's API does not take {names}, so it was left out of the "
            "request. The fields it takes are listed at https://oathbreaker.ai/docs#requests"
        )

    if "max_tokens" in shaped and "max_completion_tokens" in shaped:
        # The API takes one output budget. With two, the smaller keeps both promises.
        both = (shaped["max_tokens"], shaped.pop("max_completion_tokens"))
        shaped["max_tokens"] = min(both) if all(isinstance(v, int) for v in both) else both[0]

    if shaped.get("tools"):
        shaped["tools"], not_strict = _shape_tools(shaped["tools"])
        if not_strict and "response_format" not in shaped:
            names = ", ".join(f"`{name}`" for name in not_strict)
            _warn(
                f"Oathbreaker does not enforce strict tool schemas, so {names} was "
                "sent without `strict`. Check tool arguments in your own code."
            )
    else:
        # Nothing to call, so nothing to choose between.
        for key in ("tools", "tool_choice", "parallel_tool_calls"):
            shaped.pop(key, None)
    if shaped.get("tool_choice") == "any":
        shaped["tool_choice"] = "required"

    if not shaped.get("stream"):
        # The API takes `stream_options` only with `stream: true`.
        shaped.pop("stream_options", None)

    if "response_format" in shaped:
        shaped["response_format"] = _shape_response_format(shaped["response_format"])

    shaped["messages"] = shape_messages(request.get("messages") or [], reasoning)
    return shaped, stops
