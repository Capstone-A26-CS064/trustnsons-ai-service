"""Uji endpoint rekomendasi ukuran. Jalankan: pytest tests/test_size_api.py
Model dibaca dari models/ (atau folder di SIZE_MODEL_DIR); uji dilewati bila model belum ada."""
import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from app.size import service
from app.size.router import router

try:
    service.muat_artefak()
    MODEL_ADA = True
except service.ModelNotReady:
    MODEL_ADA = False

pytestmark = pytest.mark.skipif(not MODEL_ADA, reason="File model belum tersedia")

app = FastAPI()
app.include_router(router)
client = TestClient(app)


def post(**kw):
    return client.post("/size/recommend", json=kw)


def test_ukuran_chart_satu_ukuran():
    r = post(lebar_dada_cm=54, panjang_baju_cm=66)
    assert r.status_code == 200
    d = r.json()
    assert d["tersedia"] is True and d["ukuran_utama"] == "M" and d["mode"] == "satu_ukuran"


def test_proporsi_berbeda_tetap_ukuran_sama():
    assert post(lebar_dada_cm=54, panjang_baju_cm=74).json()["ukuran_utama"] == "M"


def test_di_antara_dua_ukuran():
    d = post(lebar_dada_cm=55, panjang_baju_cm=67).json()
    assert d["mode"] == "dua_ukuran" and len(d["rentang_ukuran"]) == 2


def test_dengan_tinggi_berat():
    d = post(lebar_dada_cm=55, panjang_baju_cm=67, tinggi_cm=175, berat_kg=68).json()
    assert d["sumber"] == "garmen+tinggi_berat"


def test_di_atas_xl_tidak_tersedia():
    d = post(lebar_dada_cm=63, panjang_baju_cm=75).json()
    assert d["tersedia"] is False and d["mode"] == "tidak_tersedia"


def test_kecil_tetap_s():
    d = post(lebar_dada_cm=46, panjang_baju_cm=60).json()
    assert d["tersedia"] is True and d["ukuran_utama"] == "S"


@pytest.mark.parametrize("payload", [
    dict(lebar_dada_cm=None, panjang_baju_cm=66),
    dict(lebar_dada_cm="", panjang_baju_cm=66),
    dict(lebar_dada_cm="abc", panjang_baju_cm=66),
    dict(lebar_dada_cm=5, panjang_baju_cm=66),
    dict(lebar_dada_cm=54, panjang_baju_cm=66, fit_preference="oversize"),
    dict(lebar_dada_cm=54, panjang_baju_cm=66, tinggi_cm=30, berat_kg=500),
    dict(lebar_dada_cm=True, panjang_baju_cm=66),
])
def test_input_tidak_valid_ditolak(payload):
    r = post(**payload)
    assert r.status_code == 422 and isinstance(r.json()["detail"], str) and r.json()["detail"]


def test_model_tidak_ada_mengembalikan_503(monkeypatch, tmp_path):
    monkeypatch.setenv("SIZE_MODEL_DIR", str(tmp_path))
    service.muat_artefak.cache_clear()
    try:
        assert post(lebar_dada_cm=54, panjang_baju_cm=66).status_code == 503
    finally:
        monkeypatch.undo()
        service.muat_artefak.cache_clear()
