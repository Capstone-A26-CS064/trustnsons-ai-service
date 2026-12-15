"""Skema permintaan dan respons endpoint rekomendasi ukuran."""
from typing import Any, List, Optional

from pydantic import BaseModel, Field


class SizeRequest(BaseModel):
    # Tipe Any disengaja: validasi (kosong, bukan angka, di luar rentang) dilakukan di service
    # supaya pesan error berbahasa Indonesia dan seragam.
    lebar_dada_cm: Any = Field(None, description="Lebar dada kemeja acuan (datar, ketiak ke ketiak), cm. Wajib.")
    panjang_baju_cm: Any = Field(None, description="Panjang kemeja acuan (bahu ke ujung bawah), cm. Wajib.")
    tinggi_cm: Any = Field(None, description="Tinggi badan, cm. Opsional (data tambahan).")
    berat_kg: Any = Field(None, description="Berat badan, kg. Opsional (data tambahan).")
    fit_preference: Any = Field("regular", description="slim, regular, atau loose.")

    model_config = {"json_schema_extra": {"example": {"lebar_dada_cm": 54, "panjang_baju_cm": 66,
                                                       "tinggi_cm": 170, "berat_kg": 65, "fit_preference": "regular"}}}


class SizeResponse(BaseModel):
    tersedia: bool
    mode: str                                  # satu_ukuran | dua_ukuran | tidak_tersedia
    ukuran_utama: Optional[str] = None
    ukuran_kedua: Optional[str] = None
    rentang_ukuran: Optional[List[str]] = None
    keyakinan: Optional[float] = None
    keyakinan_rentang: Optional[float] = None
    fit_preference: Optional[str] = None
    sumber: Optional[str] = None
    arah: Optional[str] = None
    pesan: Optional[str] = None
