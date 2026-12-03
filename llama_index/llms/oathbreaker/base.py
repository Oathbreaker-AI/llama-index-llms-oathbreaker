"""Oathbreaker AI LLM for LlamaIndex."""

import functools
import json
import os
from typing import Any, AsyncIterator, Dict, Iterator, List, Literal, Mapping, Optional, Sequence

import openai
from llama_index.core.base.llms.types import (
    ChatMessage,
    ChatResponse,
    ChatResponseAsyncGen,
    ChatResponseGen,
    ThinkingBlock,
)
from llama_index.core.bridge.pydantic import Field
from llama_index.llms.openai_like import OpenAILike
from openai import AsyncOpenAI
from openai import OpenAI as SyncOpenAI

from llama_index.llms.oathbreaker._models import API_BASE, context_window
from llama_index.llms.oathbreaker._requests import _warn, shape_request
from llama_index.llms.oathbreaker._stop import StreamCutter, cut
from llama_index.llms.oathbreaker._version import __version__

# Carries the reasoning text of earlier answers from the chat methods to the
# request shaper. It is taken out again before the request is sent.
_REASONING = "_oathbreaker_reasoning"


def _client_headers(api_key: str, custom: Optional[Mapping[str, str]]) -> Dict[str, Any]:
    """Headers for the HTTP client, with nothing from an OpenAI setup in them.

    The OpenAI SDK adds an organization, a project and any `OPENAI_CUSTOM_HEADERS`
    it finds in the environment to every request it sends, whatever the address.
    Those belong to an OpenAI account, so they are held back from Oathbreaker.
    """
    headers: Dict[str, Any] = {
        "OpenAI-Organization": openai.Omit(),
        "OpenAI-Project": openai.Omit(),
    }
    authorized = False
    for line in os.environ.get("OPENAI_CUSTOM_HEADERS", "").split("\n"):
        name, colon, _ = line.partition(":")
        name = name.strip()
        if not colon or not name:
            continue
        if name.lower() == "authorization" and not authorized:
            # Left alone, this would replace the Oathbreaker key on every
            # request. The SDK lets a header passed here win over one from the
            # environment only when the two are spelled alike, so the
            # environment's spelling is used.
            headers[name] = f"Bearer {api_key}"
            authorized = True
        else:
            headers[name] = openai.Omit()
    headers["User-Agent"] = f"llama-index-llms-oathbreaker/{__version__}"
    headers.update(custom or {})
    return headers


def _thinking(message: ChatMessage) -> Optional[str]:
    """Return the reasoning text an earlier answer came with, if it kept any."""
    parts = [
        block.content
        for block in message.blocks
        if isinstance(block, ThinkingBlock) and block.content
    ]
    return "".join(parts) or None


def _with_reasoning(messages: Sequence[ChatMessage], kwargs: Dict[str, Any]) -> Dict[str, Any]:
    reasoning = [_thinking(message) for message in messages]
    return {**kwargs, _REASONING: reasoning} if any(reasoning) else kwargs


def _cut_response(response: Any, stops: Sequence[str]) -> Any:
    """Cut a finished answer at the first stop sequence."""
    for choice in response.choices:
        message = choice.message
        if isinstance(message.content, str):
            message.content, found = cut(message.content, tuple(stops))
            if found:
                # Had the model stopped there, it would not have gone on to call tools.
                message.tool_calls = None
                choice.finish_reason = "stop"
    return response


def _cut_chunk(chunk: Any, cutter: StreamCutter) -> None:
    """Apply the stop sequences to one streamed chunk, in place."""
    for choice in chunk.choices:
        delta = choice.delta
        if delta is None:
            continue
        if cutter.found:
            # The answer is already cut. What still matters is how the request
            # ended and what it cost.
            delta.content = None
            delta.tool_calls = None
            for key in ("reasoning_content", "reasoning"):
                if getattr(delta, key, None) is not None:
                    setattr(delta, key, None)
        else:
            text = cutter.feed(delta.content or "")
            if choice.finish_reason and not cutter.found:
                # Text held back in case it began a stop sequence did not.
                text += cutter.flush()
            if text or delta.content is not None:
                delta.content = text
        if cutter.found and choice.finish_reason:
            choice.finish_reason = "stop"


def _rest(last: Any, cutter: StreamCutter) -> Any:
    """Make a chunk for text still held back when a stream ends without saying why."""
    held = "" if cutter.found else cutter.flush()
    if not held or last is None or not last.choices:
        return None
    chunk = last.model_copy(deep=True)
    chunk.usage = None
    chunk.choices[0].delta.content = held
    return chunk


def _cut_stream(stream: Any, stops: Sequence[str]) -> Iterator[Any]:
    # The stream is read to its end even after the cut. Closing it early would
    # cancel a request that is still charged as usual.
    cutter, last = StreamCutter(tuple(stops)), None
    for chunk in stream:
        _cut_chunk(chunk, cutter)
        last = chunk if chunk.choices else last
        yield chunk
    rest = _rest(last, cutter)
    if rest is not None:
        yield rest


async def _acut_stream(stream: Any, stops: Sequence[str]) -> AsyncIterator[Any]:
    cutter, last = StreamCutter(tuple(stops)), None
    async for chunk in stream:
        _cut_chunk(chunk, cutter)
        last = chunk if chunk.choices else last
        yield chunk
    rest = _rest(last, cutter)
    if rest is not None:
        yield rest


class IncompleteToolCallError(RuntimeError):
    """
    The answer reached its output limit in the middle of a tool call.

    The API reference says never to run an incomplete tool call. LlamaIndex
    fills in the missing end of a call's arguments and would hand the call to
    an agent as if it were whole, so this package raises instead.
    """


_INCOMPLETE = (
    "The answer reached its output limit in the middle of a tool call, so the "
    "call is incomplete and was not passed on. Raise `max_tokens`, or lower "
    "`reasoning_effort`: reasoning counts towards the same limit."
)


def _is_whole(arguments: Any) -> bool:
    """Whether a tool call's arguments are a complete JSON object."""
    if not isinstance(arguments, str):
        return False
    try:
        return isinstance(json.loads(arguments), dict)
    except ValueError:
        return False


def _raise_if_cut_off(response: Any) -> Any:
    """Raise when a finished answer holds a tool call that the output limit cut short."""
    for choice in response.choices:
        if choice.finish_reason != "length":
            continue
        for call in choice.message.tool_calls or ():
            if not _is_whole(call.function.arguments):
                raise IncompleteToolCallError(_INCOMPLETE)
    return response


class _ToolCallWatch:
    """Follows the tool calls of a streamed answer as their pieces arrive."""

    def __init__(self) -> None:
        self._arguments: Dict[int, str] = {}
        self._finish: Optional[str] = None

    def see(self, chunk: Any) -> None:
        for choice in chunk.choices:
            for piece in (choice.delta.tool_calls if choice.delta else None) or ():
                index = piece.index or 0
                arguments = piece.function.arguments if piece.function else None
                self._arguments[index] = self._arguments.get(index, "") + (arguments or "")
            if choice.finish_reason:
                self._finish = choice.finish_reason

    def check(self) -> None:
        """Raise when the stream ended at the output limit with a call unfinished."""
        if self._finish == "length" and not all(map(_is_whole, self._arguments.values())):
            raise IncompleteToolCallError(_INCOMPLETE)


def _watch_stream(stream: Any) -> Iterator[Any]:
    watch = _ToolCallWatch()
    for chunk in stream:
        watch.see(chunk)
        yield chunk
    watch.check()


async def _awatch_stream(stream: Any) -> AsyncIterator[Any]:
    watch = _ToolCallWatch()
    async for chunk in stream:
        watch.see(chunk)
        yield chunk
    watch.check()


def _warn_about_stop() -> None:
    _warn(
        "Oathbreaker's API has no stop sequences, so the answer is cut at yours "
        "after it arrives. The model still writes its whole answer and the "
        "account pays for all of it; `max_tokens` limits that."
    )


def _shape_requests(client: SyncOpenAI) -> SyncOpenAI:
    """Make `client.chat.completions.create` send only what the API accepts."""
    completions = client.chat.completions
    if getattr(completions, "_oathbreaker", False):
        return client
    create = completions.create

    @functools.wraps(create)
    def shaped_create(*args: Any, **kwargs: Any) -> Any:
        reasoning = kwargs.pop(_REASONING, ())
        request, stops = shape_request(kwargs, reasoning)
        response = create(*args, **request)
        if stops:
            _warn_about_stop()
        if request.get("stream"):
            return _watch_stream(_cut_stream(response, stops) if stops else response)
        return _raise_if_cut_off(_cut_response(response, stops) if stops else response)

    setattr(completions, "create", shaped_create)  # noqa: B010
    setattr(completions, "_oathbreaker", True)  # noqa: B010
    return client


def _ashape_requests(client: AsyncOpenAI) -> AsyncOpenAI:
    """Make `client.chat.completions.create` send only what the API accepts."""
    completions = client.chat.completions
    if getattr(completions, "_oathbreaker", False):
        return client
    create = completions.create

    @functools.wraps(create)
    async def shaped_create(*args: Any, **kwargs: Any) -> Any:
        reasoning = kwargs.pop(_REASONING, ())
        request, stops = shape_request(kwargs, reasoning)
        response = await create(*args, **request)
        if stops:
            _warn_about_stop()
        if request.get("stream"):
            return _awatch_stream(_acut_stream(response, stops) if stops else response)
        return _raise_if_cut_off(_cut_response(response, stops) if stops else response)

    setattr(completions, "create", shaped_create)  # noqa: B010
    setattr(completions, "_oathbreaker", True)  # noqa: B010
    return client


class Oathbreaker(OpenAILike):
    """
    Oathbreaker AI LLM.

    [Oathbreaker AI](https://oathbreaker.ai) is a prepaid API with an
    OpenAI-style Chat Completions endpoint. This class sends each request in the
    form that endpoint accepts.

    Args:
        model (str):
            The model to use, such as `oathbreaker-glm-5.3`.
        api_key (str):
            Oathbreaker API key. Read from `OATHBREAKER_API_KEY` if not passed.
        api_base (str):
            API address. Read from `OATHBREAKER_BASE_URL` if not passed, and
            otherwise `https://oathbreaker.ai/v1`.
        max_tokens (int):
            The most tokens the model may write. Reasoning and the answer share
            this budget. The API uses 8,192 when it is not set.
        reasoning_effort (str):
            `"low"`, `"high"` or `"max"`.
        temperature (float):
            Sampling temperature, from 0 to 2. LlamaIndex's default is 0.1.
        timeout (float):
            Seconds to wait for a request. Defaults to 650, because a generation
            can run for up to ten minutes.
        max_retries (int):
            How often to repeat a failed request. Defaults to 0: a timeout does
            not show that nothing was charged, so check usage before repeating.
        context_window (int):
            The context window to plan with. Defaults to the model's own.

    Examples:
        `pip install llama-index-llms-oathbreaker`

        ```python
        from llama_index.llms.oathbreaker import Oathbreaker

        llm = Oathbreaker(model="oathbreaker-glm-5.3", max_tokens=2048)
        print(llm.complete("Reply with exactly: Oathbreaker connected."))
        ```

    """

    reasoning_effort: Optional[
        Literal["none", "minimal", "low", "medium", "high", "xhigh", "max"]
    ] = Field(
        default=None,
        description=(
            "How much the model reasons: low, high or max. The other OpenAI values "
            "are accepted and rounded down by the API."
        ),
    )
    timeout: float = Field(
        default=650.0,
        description="Seconds to wait for a request. A generation can run for ten minutes.",
        ge=0,
    )
    max_retries: int = Field(
        default=0,
        description=(
            "How often to repeat a failed request. A timeout does not show that "
            "nothing was charged, so the default is not to repeat."
        ),
        ge=0,
    )

    def __init__(
        self,
        model: str,
        api_key: Optional[str] = None,
        api_base: Optional[str] = None,
        *,
        timeout: float = 650.0,
        max_retries: int = 0,
        **kwargs: Any,
    ) -> None:
        api_key = api_key or os.environ.get("OATHBREAKER_API_KEY")
        if not api_key:
            msg = (
                "No Oathbreaker API key. Set OATHBREAKER_API_KEY or pass `api_key`. "
                "Create a key at https://oathbreaker.ai/dashboard"
            )
            raise ValueError(msg)
        kwargs.setdefault("context_window", context_window(model))
        kwargs.setdefault("is_chat_model", True)
        kwargs.setdefault("is_function_calling_model", True)
        super().__init__(
            model=model,
            api_key=api_key,
            api_base=api_base or os.environ.get("OATHBREAKER_BASE_URL") or API_BASE,
            timeout=timeout,
            max_retries=max_retries,
            **kwargs,
        )

    @classmethod
    def class_name(cls) -> str:
        """Get class name."""
        return "Oathbreaker"

    def _get_credential_kwargs(self, is_async: bool = False) -> Dict[str, Any]:
        kwargs = super()._get_credential_kwargs(is_async=is_async)
        kwargs["default_headers"] = _client_headers(self.api_key or "", self.default_headers)
        return kwargs

    def _get_client(self) -> SyncOpenAI:
        return _shape_requests(super()._get_client())

    def _get_aclient(self) -> AsyncOpenAI:
        return _ashape_requests(super()._get_aclient())

    def _get_model_kwargs(self, **kwargs: Any) -> Dict[str, Any]:
        all_kwargs = super()._get_model_kwargs(**kwargs)
        if self.reasoning_effort is not None:
            # The base class sends this for OpenAI's reasoning models only.
            all_kwargs.setdefault("reasoning_effort", self.reasoning_effort)
        return all_kwargs

    # LlamaIndex leaves reasoning out of the messages it writes. The API asks for
    # the reasoning behind a tool call to be sent back, so it is passed along.

    def _chat(self, messages: Sequence[ChatMessage], **kwargs: Any) -> ChatResponse:
        return super()._chat(messages, **_with_reasoning(messages, kwargs))

    def _stream_chat(self, messages: Sequence[ChatMessage], **kwargs: Any) -> ChatResponseGen:
        return super()._stream_chat(messages, **_with_reasoning(messages, kwargs))

    async def _achat(self, messages: Sequence[ChatMessage], **kwargs: Any) -> ChatResponse:
        return await super()._achat(messages, **_with_reasoning(messages, kwargs))

    async def _astream_chat(
        self, messages: Sequence[ChatMessage], **kwargs: Any
    ) -> ChatResponseAsyncGen:
        return await super()._astream_chat(messages, **_with_reasoning(messages, kwargs))


__all__: List[str] = ["Oathbreaker"]
