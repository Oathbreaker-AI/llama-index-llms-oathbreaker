"""Fixtures for the tests. Nothing here leaves this computer."""

from __future__ import annotations

from collections.abc import Iterator

import pytest
from mock_api import MockApi

from llama_index.llms.oathbreaker import Oathbreaker

# Settings a developer may have exported. A test must not pick them up, and
# must not send a real key anywhere.
_ENVIRONMENT = (
    "OATHBREAKER_API_KEY",
    "OATHBREAKER_BASE_URL",
    "OPENAI_API_KEY",
    "OPENAI_ADMIN_KEY",
    "OPENAI_API_BASE",
    "OPENAI_BASE_URL",
    "OPENAI_API_VERSION",
    "OPENAI_ORG_ID",
    "OPENAI_ORGANIZATION",
    "OPENAI_PROJECT_ID",
    "OPENAI_CUSTOM_HEADERS",
)


@pytest.fixture(autouse=True)
def clean_environment(request: pytest.FixtureRequest, monkeypatch: pytest.MonkeyPatch) -> None:
    if request.node.get_closest_marker("live"):
        return
    for name in _ENVIRONMENT:
        monkeypatch.delenv(name, raising=False)


@pytest.fixture
def api() -> Iterator[MockApi]:
    """A local stand-in for the API that records what it receives."""
    server = MockApi().start()
    yield server
    server.stop()


@pytest.fixture
def llm(api: MockApi) -> Oathbreaker:
    """An LLM that talks to the stand-in."""
    return Oathbreaker(model="oathbreaker-glm-5.3", api_key=api.key, api_base=api.base_url)
