"""The model table in this package against the live model list.

`GET https://oathbreaker.ai/v1/models` needs no API key and costs nothing. If
this test fails, Oathbreaker has added, removed or changed a model and
`llama_index/llms/oathbreaker/_models.py` needs the same change.
"""

from __future__ import annotations

import json
import urllib.request

import pytest

from llama_index.llms.oathbreaker._models import API_BASE, MODELS

pytestmark = pytest.mark.live


def test_the_model_table_matches_the_live_model_list() -> None:
    request = urllib.request.Request(
        f"{API_BASE}/models", headers={"User-Agent": "llama-index-llms-oathbreaker-tests"}
    )
    with urllib.request.urlopen(request, timeout=30) as response:
        live = {
            model["id"]: (model["context_length"], model["max_output_tokens"])
            for model in json.load(response)["data"]
        }
    assert live == MODELS
