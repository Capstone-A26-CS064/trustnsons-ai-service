"""Potong produk dari latar menjadi PNG transparan (RGBA).

Alur: model gambar menghasilkan produk di latar putih -> rembg (model isnet-general-use)
menandai area produk -> mask dirapikan (lubang diisi, noise dibuang, tepi dihaluskan, sisa
warna putih di tepi dibuang) -> produk dipusatkan di kanvas persegi transparan.

Mengapa mask dirapikan sendiri: alpha mentah dari rembg sering "berlubang" pada kain bergaris
atau bermotif halus (sebagian kain jadi tembus pandang). Kita hanya memakainya untuk mencari
SILUET produk, lalu menjadikannya padat.

Tanpa bayangan: bayangan lantai tidak masuk siluet, jadi otomatis hilang.
"""
from __future__ import annotations

import io
import logging
import os
import threading

import numpy as np
from PIL import Image
from scipy import ndimage as ndi

log = logging.getLogger("tns.cutout")

MODEL_NAME = os.getenv("CUTOUT_MODEL", "isnet-general-use")
MASK_THRESHOLD = 12     # alpha mentah di atas ini dianggap bagian produk (sengaja rendah, lalu lubang diisi)
MIN_PART_RATIO = 0.02   # komponen terpisah lebih kecil dari 2% komponen terbesar dibuang (noise)
CLOSE_PX = 7            # tutup celah sempit (garis antar-bagian) pada siluet
EDGE_ERODE_PX = 2       # kikis tepi supaya sisa latar putih tidak ikut
EDGE_BLUR = 1.0         # sigma blur tepi (anti-alias)
MIN_AREA = 0.02         # siluet < 2% frame = gagal terdeteksi
BG_TOL = 10             # selisih maks. dari putih murni yang masih dianggap latar polos
LIGHT_LUMA = 170        # median kecerahan kain di atas ini = baju terang (krem/putih)
HALO_LUMA = 200         # piksel lebih terang dari ini + hampir tak berwarna = kandidat sisa latar/halo
HALO_CHROMA = 16
HALO_THICK_PX = 5       # hanya gumpalan setebal ini yang dibuang; garis tipis (motif/benang putih) aman
MAX_UPSCALE = 1.6

_session = None
_lock = threading.Lock()


class CutoutError(RuntimeError):
    """Pemotongan latar gagal (model tidak ada / produk tidak terdeteksi)."""


def _get_session():
    global _session
    with _lock:
        if _session is None:
            try:
                from rembg import new_session
            except ImportError as e:  # pragma: no cover
                raise CutoutError("Paket 'rembg' belum terpasang (pip install -r requirements.txt).") from e
            _session = new_session(MODEL_NAME)
        return _session


def preload() -> None:
    """Muat model lebih awal (dipanggil saat startup agar request pertama tidak lambat)."""
    _get_session()


def _raw_matte(img_rgb: Image.Image) -> np.ndarray:
    from rembg import remove

    out = remove(img_rgb, session=_get_session(), only_mask=True)
    return np.asarray(out.convert("L"))


def _solid_mask(matte: np.ndarray) -> np.ndarray:
    m = matte > MASK_THRESHOLD
    if CLOSE_PX > 1:
        m = ndi.binary_closing(m, structure=np.ones((CLOSE_PX, CLOSE_PX)), border_value=0)
    m = ndi.binary_fill_holes(m)
    lab, n = ndi.label(m)
    if n == 0:
        return m
    sizes = ndi.sum(m, lab, range(1, n + 1))
    keep = [i + 1 for i, s in enumerate(sizes) if s >= sizes.max() * MIN_PART_RATIO]
    return np.isin(lab, keep)


def _background(rgb: np.ndarray) -> np.ndarray:
    """Latar polos: piksel (hampir) putih yang tersambung ke tepi gambar."""
    diff = (255 - rgb.astype(np.int16)).max(axis=2)
    white = diff <= BG_TOL
    lab, n = ndi.label(white)
    if n == 0:
        return np.zeros(white.shape, bool)
    border = np.unique(np.concatenate([lab[0], lab[-1], lab[:, 0], lab[:, -1]]))
    return np.isin(lab, border[border > 0])


def _halo(arr: np.ndarray, color_fg: np.ndarray) -> np.ndarray:
    """Gumpalan abu-abu terang di tepi baju gelap (sisa latar/bayangan) yang tersambung ke latar."""
    a = arr.astype(np.int16)
    luma = a @ np.array([0.299, 0.587, 0.114])
    chroma = a.max(axis=2) - a.min(axis=2)
    cand = (luma > HALO_LUMA) & (chroma <= HALO_CHROMA)
    cand = ndi.binary_opening(cand, structure=np.ones((HALO_THICK_PX, HALO_THICK_PX)))
    linked = cand | ~color_fg
    lab, n = ndi.label(linked)
    if n == 0:
        return np.zeros(cand.shape, bool)
    border = np.unique(np.concatenate([lab[0], lab[-1], lab[:, 0], lab[:, -1]]))
    out = np.isin(lab, border[border > 0]) & cand
    return ndi.binary_dilation(out, iterations=2)


def _components_touching(mask: np.ndarray, anchor: np.ndarray) -> np.ndarray:
    lab, n = ndi.label(mask)
    if n == 0:
        return mask
    hit = np.unique(lab[anchor & mask])
    return np.isin(lab, hit[hit > 0])


def _product_mask(rgb: Image.Image) -> np.ndarray:
    arr = np.asarray(rgb)
    matte = _raw_matte(rgb)
    solid = _solid_mask(matte)
    color_fg = ~_background(arr)
    core = matte > 40
    luma = arr.astype(np.float32) @ np.array([0.299, 0.587, 0.114], np.float32)
    region = solid & color_fg
    light = region.any() and float(np.median(luma[region])) >= LIGHT_LUMA
    if light:
        # rembg sering menganggap kain krem/putih sebagai latar; pakai warna, dibatasi pada
        # bagian yang tersambung ke deteksi rembg (bayangan terpisah tidak ikut)
        m = _components_touching(color_fg, core)
    else:
        # kain gelap: siluet rembg, dikurangi sisa latar putih yang terbawa
        m = solid & color_fg
        m &= ~_halo(arr, color_fg)
    m = ndi.binary_closing(m, structure=np.ones((CLOSE_PX, CLOSE_PX)), border_value=0)
    m = ndi.binary_fill_holes(m)
    lab, n = ndi.label(m)
    if n:
        sizes = ndi.sum(m, lab, range(1, n + 1))
        m = np.isin(lab, [i + 1 for i, v in enumerate(sizes) if v >= sizes.max() * MIN_PART_RATIO])
    return m


def cutout(img: Image.Image) -> Image.Image:
    """RGB (latar putih) -> RGBA dengan latar transparan, ukuran sama."""
    rgb = img.convert("RGB")
    solid = _product_mask(rgb)
    if solid.mean() < MIN_AREA:
        raise CutoutError("Produk tidak terdeteksi pada gambar hasil.")

    # warna: tepi diambil dari piksel terdalam terdekat (membuang halo putih di pinggir)
    core = ndi.binary_erosion(solid, iterations=EDGE_ERODE_PX)
    if not core.any():
        core = solid
    arr = np.asarray(rgb)
    idx = ndi.distance_transform_edt(~core, return_distances=False, return_indices=True)
    filled = arr[idx[0], idx[1]]
    colour = np.where(core[..., None], arr, filled)

    alpha = ndi.gaussian_filter(core.astype(np.float32), EDGE_BLUR)
    alpha = np.clip((alpha - 0.05) / 0.9, 0, 1)
    alpha[~ndi.binary_dilation(core, iterations=3)] = 0
    rgba = np.dstack([colour, (alpha * 255).round().astype(np.uint8)])
    return Image.fromarray(rgba, "RGBA")


def normalize_transparent(
    img: Image.Image, fill_w: float = 0.94, fill_h: float = 0.90, size: int | None = None
) -> Image.Image:
    """Potong latar, lalu pusatkan produk di kanvas persegi TRANSPARAN (aturan ukuran = katalog)."""
    cut = cutout(img)
    bbox = cut.getchannel("A").point(lambda v: 255 if v > 8 else 0).getbbox()
    w, h = cut.size
    side = size or max(w, h)
    if not bbox:
        raise CutoutError("Produk tidak terdeteksi pada gambar hasil.")
    crop = cut.crop(bbox)
    cw, ch = crop.size
    scale = min(fill_w * side / cw, fill_h * side / ch, MAX_UPSCALE * side / max(w, h))
    new = (max(1, round(cw * scale)), max(1, round(ch * scale)))
    crop = crop.resize(new, Image.LANCZOS)
    canvas = Image.new("RGBA", (side, side), (0, 0, 0, 0))
    canvas.alpha_composite(crop, ((side - new[0]) // 2, (side - new[1]) // 2))
    return canvas


def to_png_bytes(img: Image.Image) -> bytes:
    b = io.BytesIO()
    img.save(b, "PNG")  
    return b.getvalue()
