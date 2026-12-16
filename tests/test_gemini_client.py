"""Uji klien Gemini dengan server tiruan (tanpa kuota): tangga format keluaran + penanganan error."""
import asyncio
import json
import sys
from pathlib import Path

import httpx
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from app.errors import GenerationError  # noqa: E402
from app.gemini_client import GeminiTextClient  # noqa: E402

OK = {"candidates": [{"content": {"parts": [{"text": '{"a": 1}'}]}}]}
SCHEMA = {"type": "object", "properties": {"a": {"type": "integer"}}}


def client(handler):
    return GeminiTextClient("key", "gemini-test", retries=1, transport=httpx.MockTransport(handler))


def run(c, schema=SCHEMA):
    return asyncio.run(c.generate_json("halo", schema))


def test_skema_diterima_sekali_panggil():
    seen = []

    def h(req):
        seen.append(json.loads(req.content)["generationConfig"])
        return httpx.Response(200, json=OK)

    assert json.loads(run(client(h))) == {"a": 1}
    assert len(seen) == 1
    assert seen[0]["responseMimeType"] == "application/json" and "responseJsonSchema" in seen[0]


def test_turun_tangga_saat_400():
    seen = []

    def h(req):
        cfg = json.loads(req.content)["generationConfig"]
        seen.append(cfg)
        return httpx.Response(400, json={"error": {"message": "bad"}}) if len(seen) < 3 else httpx.Response(200, json=OK)

    assert json.loads(run(client(h))) == {"a": 1}
    assert "responseJsonSchema" in seen[0] and "responseJsonSchema" not in seen[1] and "responseMimeType" not in seen[2]


def test_429_jadi_error_429():
    with pytest.raises(GenerationError) as e:
        run(client(lambda r: httpx.Response(429, json={})))
    assert e.value.status_code == 429
