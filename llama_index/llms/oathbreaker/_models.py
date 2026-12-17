"""The models Oathbreaker serves, with the limits a client should plan with.

The limits are the ones `GET https://oathbreaker.ai/v1/models` reports
(`context_length` and `max_output_tokens`). That endpoint needs no API key, and
`tests/test_model_list.py` compares this table with it.
"""

from __future__ import annotations

API_BASE = "https://oathbreaker.ai/v1"

# model id -> (context length in tokens, maximum output tokens)
MODELS: dict[str, tuple[int, int]] = {
    "oathbreaker-glm-5.3": (131_072, 32_768),
    "oathbreaker-glm-5.3-flash": (131_072, 32_768),
    "oathbreaker-deepseek-v4.1-flash": (262_144, 32_768),
    "oathbreaker-deepseek-v4.1-flash-fast": (65_536, 32_768),
    "oathbreaker-deepseek-v4.1-flash-1214": (262_144, 32_768),
    "oathbreaker-kimi-k3.1-pro": (524_288, 24_576),
    "oathbreaker-qwen4-35b-a3b": (65_536, 24_576),
}

# For a model added after this release. It is the smallest window the API
# serves today, so a request planned with it fits any current model.
DEFAULT_CONTEXT_WINDOW = 65_536


def context_window(model: str) -> int:
    """Return the context window to plan with for `model`, in tokens."""
    entry = MODELS.get(model)
    return entry[0] if entry else DEFAULT_CONTEXT_WINDOW
