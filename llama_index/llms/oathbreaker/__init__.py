"""LlamaIndex integration for Oathbreaker AI (https://oathbreaker.ai)."""

from llama_index.llms.oathbreaker._requests import OathbreakerWarning, UnsupportedByOathbreaker
from llama_index.llms.oathbreaker._version import __version__
from llama_index.llms.oathbreaker.base import IncompleteToolCallError, Oathbreaker

__all__ = [
    "IncompleteToolCallError",
    "Oathbreaker",
    "OathbreakerWarning",
    "UnsupportedByOathbreaker",
    "__version__",
]
