"""Logika rekomendasi ukuran.

Input utama: lebar dada dan panjang baju dari kemeja yang nyaman dipakai pelanggan.
Input tambahan (opsional): tinggi dan berat badan.
Semua konstanta (size chart, ambang, aturan fit, rentang input) dibaca dari models/garment_meta.joblib,
jadi tidak ada angka yang ditulis ulang di sini. Logika sama dengan notebooks/pipeline_ukuran_garmen.ipynb.
"""
import os
from functools import lru_cache
from pathlib import Path

import joblib
import numpy as np
import pandas as pd


class SizeInputError(ValueError):
    """Input tidak valid (kosong, bukan angka, atau di luar rentang wajar)."""


class ModelNotReady(RuntimeError):
    """File model belum tersedia di folder models/."""


def _model_dir() -> Path:
    env = os.getenv("SIZE_MODEL_DIR")
    return Path(env) if env else Path(__file__).resolve().parents[2] / "models"


@lru_cache(maxsize=1)
def muat_artefak():
    """Muat model sekali saja. Model TB/BB (size_model.joblib) bersifat opsional."""
    d = _model_dir()
    try:
        garmen = joblib.load(d / "garment_model.joblib")
        meta = joblib.load(d / "garment_meta.joblib")
    except FileNotFoundError as e:
        raise ModelNotReady(f"File model tidak ditemukan di {d}. Jalankan notebook pelatihan atau atur SIZE_MODEL_DIR.") from e
    prior_path = d / "size_model.joblib"
    prior = joblib.load(prior_path) if prior_path.exists() else None
    return garmen, meta, prior


def _angka(v, nama, wajib=True):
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
    if not np.isfinite(x):
        raise SizeInputError(f"{nama} harus berupa angka yang valid.")
    return x


def _dalam(x, rentang, nama, satuan):
    lo, hi = rentang
    if x is not None and not (lo <= x <= hi):
        raise SizeInputError(f"{nama} {x:g} {satuan} di luar rentang wajar {lo:g}-{hi:g} {satuan}.")


def recommend(lebar_dada_cm, panjang_baju_cm, tinggi_cm=None, berat_kg=None, fit_preference="regular") -> dict:
    garmen, meta, prior = muat_artefak()
    sizes, kelas, fit_shift = meta["sizes"], meta["kelas"], meta["fit_shift"]
    rentang = meta["rentang"]

    w = _angka(lebar_dada_cm, "Lebar dada")
    l = _angka(panjang_baju_cm, "Panjang baju")
    h = _angka(tinggi_cm, "Tinggi badan", wajib=False)
    b = _angka(berat_kg, "Berat badan", wajib=False)
    _dalam(w, rentang["lebar"], "Lebar dada", "cm")
    _dalam(l, rentang["panjang"], "Panjang baju", "cm")
    _dalam(h, rentang["tinggi"], "Tinggi badan", "cm")
    _dalam(b, rentang["berat"], "Berat badan", "kg")
    fit = str(fit_preference).strip().lower() if fit_preference is not None else ""
    if fit not in fit_shift:
        raise SizeInputError(f"fit_preference {fit_preference!r} tidak dikenal. Pilihan: {list(fit_shift)}.")

    n_ukuran = len(sizes)
    p = np.zeros(len(kelas))
    pr = garmen.predict_proba(pd.DataFrame([[w, l]], columns=meta["fitur"]))[0]
    for c, v in zip(garmen.classes_, pr):
        p[int(c)] = v

    sumber = "garmen"
    if prior is not None and h is not None and b is not None and meta["lambda_prior"] > 0:
        pp = prior.predict_proba(pd.DataFrame([[h, b]], columns=["height_cm", "weight_kg"]))[0]
        p[:n_ukuran] = p[:n_ukuran] * np.power(np.clip(pp, 1e-6, None), meta["lambda_prior"])
        p = p / p.sum()
        sumber = "garmen+tinggi_berat"

    # Preferensi fit menggeser massa probabilitas antar ukuran; kelas TIDAK_TERSEDIA tidak digeser
    geser = np.zeros(len(kelas))
    geser[n_ukuran] = p[n_ukuran]
    for i in range(n_ukuran):
        geser[min(max(i + fit_shift[fit], 0), n_ukuran - 1)] += p[i]

    utama = int(np.argmax(geser))
    if utama == n_ukuran:
        return {"tersedia": False, "mode": "tidak_tersedia", "ukuran_utama": None,
                "keyakinan": round(float(geser[n_ukuran]), 4), "ukuran_kedua": None, "arah": "di atas XL",
                "fit_preference": fit, "sumber": sumber,
                "pesan": "Ukuran untuk kemeja acuan tersebut tidak tersedia (perkiraan di atas XL). Ukuran yang dijual: S-XL."}

    tetangga = [i for i in (utama - 1, utama + 1) if 0 <= i < n_ukuran]
    kedua = max(tetangga, key=lambda i: (geser[i], (i - utama) * fit_shift[fit]))
    yakin = geser[utama] >= meta["ambang_keyakinan"]
    pasangan = sorted([utama, kedua])
    hasil = {"tersedia": True, "mode": "satu_ukuran" if yakin else "dua_ukuran",
             "ukuran_utama": sizes[utama], "keyakinan": round(float(geser[utama]), 4), "ukuran_kedua": sizes[kedua],
             "rentang_ukuran": [sizes[utama]] if yakin else [sizes[i] for i in pasangan],
             "keyakinan_rentang": round(float(geser[utama] + geser[kedua]), 4),
             "fit_preference": fit, "sumber": sumber}
    if not yakin:
        hasil["pesan"] = f"Ukuran kemeja berada di antara {sizes[pasangan[0]]} dan {sizes[pasangan[1]]}."
    return hasil
