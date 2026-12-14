"""Prompt mockup katalog Trust & Sons.

Gaya target (TNS_Essence/Forthis/Heritage front & back): flat-lay dari atas, rapi dan
simetris, hampir memenuhi lebar frame persegi, latar putih murni tanpa bayangan.

v7 - prompt dibuat PENDEK, gaya instruksi edit:
- Model 4 langkah (LoRA Fast) tidak paham larangan; menyebut "patch/badge/label/tag",
  meski diawali "no", justru membuat model MENGGAMBAR patch. Kata-kata itu dihapus total.
- Nama produk tidak lagi masuk prompt (memancing model menulis teks acak); nama tetap
  dipakai untuk cache key dan metadata.
- Pembersihan latar/bayangan/posisi dikerjakan postprocess.py, bukan dibebankan ke prompt.

Mode referensi (layout):
- "single"   : satu foto referensi (default Hugging Face; close-up tidak dikirim).
- "separate" : beberapa gambar terpisah (Cloudflare FLUX.2, mendukung multi-gambar).
- "sheet"    : foto utama + close-up dalam SATU kanvas (Hugging Face, hanya bila
               HF_USE_SHEET=true; berisiko close-up disalin sebagai tempelan baru).

PROMPT_VERSION ikut cache key: ubah angkanya setiap prompt diubah.
"""
from typing import Literal

PROMPT_VERSION = "v7"

Layout = Literal["single", "separate", "sheet"]

VIEW_TEXT = {
    "front": "front side up, buttons closed",
    "back": "back side up",
}

BASE_PROMPT = """\
{intro}Edit this photo into a clean flat-lay e-commerce product photo of the \
{garment_type}{color_text}, {view_text}.

Keep the garment exactly as it is: the same shape, fabric, stripes and colors, and every \
existing print and embroidery in the same place, same size and same lettering. Change \
only the presentation: laid flat, straight and symmetrical, neatly pressed, centered and \
filling most of the square frame, on a plain pure white background with soft even \
lighting. Add nothing new to the garment.
{extra_line}{tail}"""

INTRO = {
    "single": "",
    "separate": "",
    "sheet": (
        "The left panel is the garment photo to edit; the narrow right column only shows "
        "zoomed-in views of designs already on that garment.\n\n"
    ),
}

TAIL = {
    "single": "",
    "separate": (
        "The other input images are zoomed-in views of designs already on the garment; "
        "use them only to keep that lettering sharp.\n"
    ),
    "sheet": "The result shows only the single garment, without the right column.\n",
}


def layout_for(provider: str, n_images: int, hf_sheet: bool = False) -> Layout:
    """Tentukan mode referensi dari penyedia, jumlah foto, dan HF_USE_SHEET."""
    if n_images <= 1:
        return "single"
    if provider == "huggingface":
        return "sheet" if hf_sheet else "single"
    return "separate"


def build_prompt(
    *,
    product_name: str | None = None,  # sengaja tidak dipakai di prompt (lihat docstring)
    garment_type: str,
    view: str = "front",
    color: str | None = None,
    extra_notes: str | None = None,
    layout: Layout = "single",
) -> str:
    color_text = f" in {color}" if color else ""
    extra_line = f"{extra_notes}\n" if extra_notes else ""
    return BASE_PROMPT.format(
        intro=INTRO[layout],
        garment_type=garment_type,
        color_text=color_text,
        view_text=VIEW_TEXT[view],
        extra_line=extra_line,
        tail=TAIL[layout],
    )
