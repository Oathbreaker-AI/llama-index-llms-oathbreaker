# Changelog

## 0.1.1 (2026-12-05)

- Adds `oathbreaker-qwen4-35b-a3b` (Qwen4-35B-A3B Abliterated) to the model table: 32,768-token context and 24,576 max output, as `GET /v1/models` reports.
- A model added after this release plans with 32,768 tokens (was 65,536), still the smallest window the API serves.

## 0.1.0 (2026-12-03)

First release.

- `Oathbreaker`, a LlamaIndex LLM for the Oathbreaker AI API: chat, complete, stream, async, tool calling, agents, structured prediction and reasoning.
- Requests carry only the fields the API accepts. Fields that are `None`, such as the tools of an agent that has none, are left out; sampling fields the API does not list are left out with a warning; settings that would change the shape of the answer raise `UnsupportedByOathbreaker` before anything is sent.
- `reasoning_effort` is sent for every model, and takes `"max"`.
- The reasoning behind a tool call is sent back with it.
- Stop sequences are applied to the answer after it arrives, because the API has none.
- Only `OATHBREAKER_API_KEY` and `OATHBREAKER_BASE_URL` are read. Nothing from an OpenAI setup in the environment is sent to Oathbreaker.
- A failed request is sent once, and a request may take up to 650 seconds.
- An answer that reaches its output limit in the middle of a tool call raises `IncompleteToolCallError`, so that no agent runs a half-written call.
