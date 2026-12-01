"""Prompt mockup katalog Trust & Sons.

Gaya target (mengikuti contoh katalog tim): kemeja tampak depan, ghost mannequin
(tanpa manekin/model), terpusat, latar studio putih polos, patch/logo tetap utuh.

Dua mode referensi (layout):
- "single"   : satu foto referensi.
- "separate" : beberapa gambar terpisah (Cloudflare FLUX.2, mendukung multi-gambar).
- "sheet"    : foto utama + close-up logo digabung jadi SATU gambar (Hugging Face,
               API image-to-image hanya menerima satu gambar). Panel kiri = foto utama,
               kolom kanan = close-up logo.

Prompt ditulis dengan kalimat positif ("hanya baju yang ada di frame"). Pengecualian v5:
model menambah label leher dan menempelkan close-up sebagai patch tambahan, jadi
ada kalimat eksplisit bahwa close-up bukan patch baru dan bagian dalam kerah polos.
PROMPT_VERSION ikut cache key: ubah angkanya setiap prompt diubah.
"""
from typing import Literal

PROMPT_VERSION = "v5"

Layout = Literal["single", "separate", "sheet"]

VIEW_TEXT = {
    "front": "Straight front view, buttons or zipper fully closed and neatly aligned",
    "back": "Straight back view, seen from behind",
}

SAME_AS = {
    "single": "exactly the same garment as in the reference image",
    "separate": "exactly the same garment as in the first reference image",
    "sheet": "exactly the same garment as in the large main photo of the reference sheet",
}

SHEET_INTRO = (
    "The input is a reference sheet: the large left panel is the main photo of the "
    "garment, and the narrow right column holds zoomed-in close-ups of logos that "
    "already appear on the garment in the main photo. The close-ups are only a guide "
    "for sharpness and spelling, not extra patches to add.\n\n"
)

BASE_PROMPT = """\
{intro}A clean e-commerce catalog photo of a {garment_type}{color_text}, product name \
"{product_name}", {same_as}. Ghost mannequin style: the garment is filled out with \
natural volume as if worn by an invisible body, and the only thing in the frame is the \
garment itself, in flat catalog style.

{view_text}. The garment is centered, perfectly straight and symmetrical, filling about \
80 percent of the frame, with the full garment visible including both sleeves and the \
bottom hem. Copy the construction of the reference precisely: the same boxy relaxed fit, \
sleeve length, collar lying flat and neat with a plain inner collar and no neck \
label or size tag, button placket, chest pockets with flaps \
and buttons, and hem proportions. Fine woven twill fabric with a subtle visible texture, \
crisp clean stitching, sleeves hanging naturally.

Seamless pure white studio background, soft even diffused lighting, a very soft subtle \
shadow beneath the garment. Square composition, sharp focus, high detail.

Logo fidelity: every logo, patch, embroidery and print on the main photo stays in the \
same position, size, shape, colors and spelling. Woven patches keep their raised stitched \
border and embroidered lettering. Embroidered logos keep their thin, clean thread lines. \
Copy all lettering letter for letter exactly as shown in the reference. Each logo appears \
on the garment exactly once, in the same spot as in the main photo, and the garment \
carries no other patches, badges, labels or tags.
{extra_line}{tail}"""

TAIL = {
    "single": "",
    "separate": (
        "Additional reference images, if any, are close-ups of logos that already appear "
        "on the garment in the first image: use them only to keep those details sharp and "
        "accurate, never as extra patches.\n"
    ),
    "sheet": (
        "The result is one single square image showing only the finished garment on the "
        "white background. The reference sheet layout does not appear in the result: no "
        "side column, no divider line and no close-up photos.\n"
    ),
}


def layout_for(provider: str, n_images: int) -> Layout:
    """Tentukan mode referensi dari penyedia dan jumlah foto."""
    if n_images <= 1:
        return "single"
    return "sheet" if provider == "huggingface" else "separate"


def build_prompt(
    *,
    product_name: str,
    garment_type: str,
    view: str = "front",
    color: str | None = None,
    extra_notes: str | None = None,
    layout: Layout = "single",
) -> str:
    color_text = f" in {color}" if color else ""
    extra_line = f"Specific details: {extra_notes}\n" if extra_notes else ""
    return BASE_PROMPT.format(
        intro=SHEET_INTRO if layout == "sheet" else "",
        garment_type=garment_type,
        product_name=product_name,
        color_text=color_text,
        same_as=SAME_AS[layout],
        view_text=VIEW_TEXT[view],
        extra_line=extra_line,
        tail=TAIL[layout],
    )
