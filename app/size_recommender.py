"""Rekomendasi ukuran S-XL Trust & Sons (Fortis Waffle Shirt) untuk endpoint FastAPI.

Logika di file ini adalah salinan fungsi `recommend_size` dari dua notebook, supaya hasil API
sama persis dengan hasil di notebook:

1. Metode "ukuran_baju" (utama, saran advisor) - notebooks/pipeline_ukuran_garmen.ipynb
   Input: lebar dada & panjang baju dari kemeja acuan pelanggan (+ tinggi/berat opsional).
   Model: models/garment_model.joblib + models/garment_meta.joblib
2. Metode "ukuran_badan" (cadangan) - notebooks/pipeline_rekomendasi_ukuran.ipynb
   Input: tinggi & berat badan.
   Model: models/size_model.joblib + models/size_meta.joblib

Kalau notebook diubah (ambang, aturan fit, dll.), ubah juga file ini.
Model diekspor dengan scikit-learn 1.7.2: versi yang sama dikunci di requirements.txt.
"""
import logging
import math
from functools import lru_cache
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

log = logging.getLogger("mockup.size")

MODELS_DIR = Path(__file__).resolve().parent.parent / "models"

# Ambang keyakinan model tinggi/berat. Tidak tersimpan di size_meta.joblib, jadi disalin dari
# notebook pipeline_rekomendasi_ukuran.ipynb (sel 12: AMBANG_KEYAKINAN = 0.5).
AMBANG_KEYAKINAN_BADAN = 0.5


class SizeInputError(ValueError):
    """Input pelanggan tidak valid -> HTTP 422."""


class SizeModelUnavailable(RuntimeError):
    """File model tidak ada / gagal dimuat -> HTTP 503."""


@lru_cache(maxsize=1)
def load_artifacts() -> dict:
    """Muat semua model sekali saja (dipanggil saat startup dan saat request pertama)."""
    try:
        return {
            "size_model": joblib.load(MODELS_DIR / "size_model.joblib"),
            "size_meta": joblib.load(MODELS_DIR / "size_meta.joblib"),
            "garment_model": joblib.load(MODELS_DIR / "garment_model.joblib"),
            "garment_meta": joblib.load(MODELS_DIR / "garment_meta.joblib"),
        }
    except Exception as e:  # noqa: BLE001 - file hilang, versi sklearn beda, dll.
        log.exception("gagal memuat model ukuran")
        raise SizeModelUnavailable(f"Model rekomendasi ukuran tidak dapat dimuat ({type(e).__name__}).") from e


def model_status() -> dict:
    try:
        load_artifacts()
        return {"loaded": True}
    except SizeModelUnavailable as e:
        load_artifacts.cache_clear()  # coba lagi di request berikutnya
        return {"loaded": False, "error": str(e)}


# ---------- validasi (pesan sama dengan notebook) ----------
def _angka(v, nama: str, wajib: bool = True) -> float | None:
    if v is None or (isinstance(v, str) and v.strip() == ""):
        if wajib:
            raise SizeInputError(f"{nama} tidak boleh kosong.")
        return None
    if isinstance(v, bool):
        raise SizeInputError(f"{nama} harus berupa angka, bukan boolean.")
    try:
        x = float(v)
    except (TypeError, ValueError):
        raise SizeInputError(f"{nama} harus berupa angka, diterima: {v!r}.")
    if not math.isfinite(x):
        raise SizeInputError(f"{nama} harus berupa angka yang valid (bukan NaN/tak hingga).")
    return x


def _dalam(x: float | None, rentang: tuple, nama: str, satuan: str) -> None:
    lo, hi = rentang
    if x is not None and not (lo <= x <= hi):
        raise SizeInputError(f"{nama} {x:g} {satuan} di luar rentang wajar {lo:g}-{hi:g} {satuan}.")


def _fit(fit_preference, pilihan: dict) -> str:
    if fit_preference is None or not isinstance(fit_preference, str) or fit_preference.strip() == "":
        raise SizeInputError(f"fit_preference tidak boleh kosong. Pilihan: {list(pilihan)}.")
    fit = fit_preference.strip().lower()
    if fit not in pilihan:
        raise SizeInputError(f"fit_preference {fit_preference!r} tidak dikenal. Pilihan: {list(pilihan)}.")
    return fit


def _proba(model, row: list[float], columns: list[str], n_kelas: int) -> np.ndarray:
    pr = model.predict_proba(pd.DataFrame([row], columns=columns))[0]
    p = np.zeros(n_kelas)
    for c, v in zip(model.classes_, pr):
        p[int(c)] = v
    return p


# ---------- metode 1: ukuran baju (garmen) ----------
def recommend_by_garment(lebar_dada_cm, panjang_baju_cm, tinggi_cm=None, berat_kg=None, fit_preference="regular") -> dict:
    a = load_artifacts()
    meta, model, prior = a["garment_meta"], a["garment_model"], a["size_model"]
    sizes, kelas, rentang = meta["sizes"], meta["kelas"], meta["rentang"]
    fit_shift, ambang, lam = meta["fit_shift"], meta["ambang_keyakinan"], meta["lambda_prior"]

    w = _angka(lebar_dada_cm, "Lebar dada")
    l = _angka(panjang_baju_cm, "Panjang baju")
    h = _angka(tinggi_cm, "Tinggi badan", wajib=False)
    b = _angka(berat_kg, "Berat badan", wajib=False)
    _dalam(w, rentang["lebar"], "Lebar dada", "cm")
    _dalam(l, rentang["panjang"], "Panjang baju", "cm")
    _dalam(h, rentang["tinggi"], "Tinggi badan", "cm")
    _dalam(b, rentang["berat"], "Berat badan", "kg")
    fit = _fit(fit_preference, fit_shift)

    p = _proba(model, [w, l], meta["fitur"], len(kelas))
    sumber = "garmen"
    if h is not None and b is not None and lam > 0:
        pp = _proba(prior, [h, b], ["height_cm", "weight_kg"], len(sizes))
        p[:4] = p[:4] * np.power(np.clip(pp, 1e-6, None), lam)
        p = p / p.sum()
        sumber = "garmen+tinggi_berat"

    # Preferensi fit: geser massa probabilitas antar S-XL (TIDAK_TERSEDIA tidak digeser)
    geser = np.zeros(len(kelas))
    geser[4] = p[4]
    for i in range(4):
        geser[min(max(i + fit_shift[fit], 0), 3)] += p[i]
    utama = int(np.argmax(geser))
    if utama == 4:
        return {"tersedia": False, "mode": "tidak_tersedia", "ukuran_utama": None,
                "keyakinan": round(float(geser[4]), 4), "ukuran_kedua": None, "rentang_ukuran": [],
                "arah": "di atas XL", "fit_preference": fit, "sumber": sumber,
                "pesan": "Ukuran untuk kemeja acuan tersebut tidak tersedia (perkiraan di atas XL). Ukuran yang dijual: S-XL."}
    tetangga = [i for i in (utama - 1, utama + 1) if 0 <= i < 4]
    kedua = max(tetangga, key=lambda i: (geser[i], (i - utama) * fit_shift[fit]))
    yakin = geser[utama] >= ambang
    pasangan = sorted([utama, kedua])
    out = {"tersedia": True, "mode": "satu_ukuran" if yakin else "dua_ukuran", "ukuran_utama": sizes[utama],
           "keyakinan": round(float(geser[utama]), 4), "ukuran_kedua": sizes[kedua],
           "rentang_ukuran": [sizes[utama]] if yakin else [sizes[i] for i in pasangan],
           "keyakinan_rentang": round(float(geser[utama] + geser[kedua]), 4), "fit_preference": fit, "sumber": sumber}
    if not yakin:
        out["pesan"] = f"Ukuran kemeja berada di antara {sizes[pasangan[0]]} dan {sizes[pasangan[1]]}."
    return out


# ---------- metode 2: ukuran badan (tinggi & berat) ----------
def _geser_probabilitas(proba: np.ndarray, shift: int) -> np.ndarray:
    baru = np.zeros(len(proba))
    for i, p in enumerate(proba):
        baru[min(max(i + shift, 0), len(proba) - 1)] += p
    return baru


def recommend_by_body(tinggi_cm, berat_kg, fit_preference="regular") -> dict:
    a = load_artifacts()
    meta, model = a["size_meta"], a["size_model"]
    sizes, fit_shift = meta["sizes"], meta["fit_shift"]

    h = _angka(tinggi_cm, "Tinggi badan")
    w = _angka(berat_kg, "Berat badan")
    _dalam(h, meta["input_h_range"], "Tinggi badan", "cm")
    _dalam(w, meta["input_w_range"], "Berat badan", "kg")
    fit = _fit(fit_preference, fit_shift)

    if w > meta["batas_berat_atas_kg"]:
        return {"tersedia": False, "mode": "tidak_tersedia", "ukuran_utama": None, "keyakinan": None,
                "ukuran_kedua": None, "rentang_ukuran": [], "fit_preference": fit, "arah": "di atas XL",
                "sumber": "batas_jangkauan",
                "pesan": "Ukuran untuk data tersebut tidak tersedia (perkiraan di atas XL). Ukuran yang dijual: S-XL."}

    proba = _proba(model, [h, w], meta["features"], len(sizes))
    geser = _geser_probabilitas(proba, fit_shift[fit])
    target_awal = int(np.argmax(proba)) + fit_shift[fit]
    catatan = None
    if target_awal > len(sizes) - 1:
        catatan = "Untuk fit longgar, XL adalah ukuran terbesar yang dijual; potongan mungkin kurang longgar."
    elif target_awal < 0:
        catatan = "Untuk fit slim, S adalah ukuran terkecil yang dijual; potongan mungkin kurang pas."
    if w < meta["catatan_berat_ringan_kg"]:
        catatan = "Badan lebih kecil dari rentang umum S; S tetap muat, tetapi potongan kemungkinan kebesaran."
    utama = int(np.argmax(geser))
    tetangga = [i for i in (utama - 1, utama + 1) if 0 <= i < len(sizes)]
    kedua = max(tetangga, key=lambda i: (geser[i], (i - utama) * fit_shift[fit]))
    pasangan = sorted([utama, kedua])
    yakin = float(geser[utama]) >= AMBANG_KEYAKINAN_BADAN
    hasil = {"tersedia": True, "mode": "satu_ukuran" if yakin else "dua_ukuran",
             "ukuran_utama": sizes[utama], "keyakinan": round(float(geser[utama]), 4),
             "ukuran_kedua": sizes[kedua],
             "rentang_ukuran": [sizes[utama]] if yakin else [sizes[i] for i in pasangan],
             "keyakinan_rentang": round(float(geser[utama] + geser[kedua]), 4),
             "fit_preference": fit, "sumber": "model_ml", "catatan": catatan}
    if not yakin:
        hasil["pesan"] = f"Model kurang yakin; ukuran paling cocok antara {sizes[pasangan[0]]} dan {sizes[pasangan[1]]}."
    return hasil


# ---------- pintu masuk untuk endpoint ----------
def size_chart(sizes: list[str]) -> list[dict]:
    """Dimensi size chart Fortis untuk ukuran yang direkomendasikan."""
    chart = load_artifacts()["garment_meta"]["chart"]
    rows = {u: (lb, pj) for u, lb, pj in zip(chart["ukuran"], chart["lebar_cm"], chart["panjang_cm"])}
    return [{"ukuran": s, "lebar_dada_cm": rows[s][0], "panjang_cm": rows[s][1]} for s in sizes if s in rows]


def recommend(lebar_dada_cm=None, panjang_baju_cm=None, tinggi_cm=None, berat_kg=None, fit_preference="regular") -> dict:
    """Pilih metode otomatis:
    - lebar_dada_cm + panjang_baju_cm diisi -> metode ukuran_baju (tinggi/berat jadi data tambahan)
    - hanya tinggi_cm + berat_kg diisi      -> metode ukuran_badan
    """
    ada_lebar, ada_panjang = lebar_dada_cm is not None, panjang_baju_cm is not None
    if ada_lebar != ada_panjang:
        raise SizeInputError("Lebar dada dan panjang baju harus diisi berpasangan.")
    if ada_lebar:
        out = recommend_by_garment(lebar_dada_cm, panjang_baju_cm, tinggi_cm, berat_kg, fit_preference)
        out["metode"] = "ukuran_baju"
    elif tinggi_cm is not None or berat_kg is not None:
        if tinggi_cm is None or berat_kg is None:
            raise SizeInputError("Tinggi badan dan berat badan harus diisi berpasangan.")
        out = recommend_by_body(tinggi_cm, berat_kg, fit_preference)
        out["metode"] = "ukuran_badan"
    else:
        raise SizeInputError("Isi lebar dada & panjang baju (disarankan), atau tinggi & berat badan.")
    out["size_chart"] = size_chart(out.get("rentang_ukuran") or [])
    return out
