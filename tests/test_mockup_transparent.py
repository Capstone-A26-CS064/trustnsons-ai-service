"""Uji endpoint mockup dengan generator tiruan: hasil harus PNG transparan (alpha) dan siluet padat.

Jalankan: pytest tests/test_mockup_transparent.py
(Butuh paket rembg; model penghapus latar diunduh otomatis sekali saja, ~180 MB.)
"""
import io
import os
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
FIXTURE = Path(__file__).parent / "fixture_heritage_white_bg.png"
TOKEN = "token-uji"


@pytest.fixture()
def client(tmp_path, monkeypatch):
    monkeypatch.setenv("ADMIN_SERVICE_TOKEN", TOKEN)
    monkeypatch.setenv("HF_TOKEN", "x")
    monkeypatch.setenv("STORAGE_DIR", str(tmp_path))
    monkeypatch.setenv("PUBLIC_BASE_URL", "http://testserver")
    monkeypatch.setenv("CATALOG_TRANSPARENT", "true")
    from fastapi.testclient import TestClient

    import app.main as m

    class FakeGen:
        last_seed = 1

        async def generate(self, prompt, images, seed=None):
            return FIXTURE.read_bytes()

    monkeypatch.setattr(m, "build_generator", lambda provider, settings: FakeGen())
    m.get_settings.cache_clear() if hasattr(m.get_settings, "cache_clear") else None
    with TestClient(m.app) as c:
        yield c


def _photo() -> bytes:
    from PIL import Image

    b = io.BytesIO()
    Image.new("RGB", (800, 800), (30, 30, 30)).save(b, "PNG")
    return b.getvalue()


def test_mockup_png_transparan(client):
    from PIL import Image

    r = client.post(
        "/v1/mockups",
        headers={"X-API-Key": TOKEN},
        files=[("photos", ("a.png", _photo(), "image/png"))],
        data={"product_name": "TNS Heritage", "provider": "huggingface"},
    )
    assert r.status_code == 200, r.text
    body = r.json()
    assert body["transparent"] is True
    img = client.get(body["image_url"].replace("http://testserver", ""))
    assert img.status_code == 200
    im = Image.open(io.BytesIO(img.content))
    assert im.mode == "RGBA" and im.size == (1024, 1024)
    a = im.getchannel("A")
    assert a.getpixel((0, 0)) == 0 and a.getpixel((1023, 1023)) == 0  # sudut transparan
    hist = a.histogram()
    opaque = hist[255] / (1024 * 1024)
    assert 0.35 < opaque < 0.75  # siluet padat, bukan berlubang atau kosong
    assert sum(hist[1:255]) / (1024 * 1024) < 0.05  # tepi halus saja, bukan setengah-tembus di mana-mana


def test_tanpa_token_ditolak(client):
    r = client.post("/v1/mockups", data={"product_name": "x"})
    assert r.status_code == 401
