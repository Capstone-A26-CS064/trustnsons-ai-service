"""Klien Hugging Face Space (ZeroGPU) prithivMLmods/Qwen-Image-Edit-2509-LoRAs-Fast.

Space ini menjalankan Qwen-Image-Edit-2509 + LoRA "Fast" (4 langkah) dan satu LoRA gaya
yang WAJIB dipilih. Endpoint: /edit_image (gradio_client), hanya menerima SATU gambar
sebagai data URL base64, jadi foto utama + close-up digabung menjadi reference sheet.

Kuota: ZeroGPU dihitung per akun HF (token di HF_TOKEN). Akun gratis hanya beberapa
menit GPU per hari, jadi error kuota diteruskan sebagai 429 tanpa dicoba ulang.
"""
import asyncio
import base64
import concurrent.futures
import io
import json
import logging
import re

from PIL import Image, ImageDraw, UnidentifiedImageError

from .errors import GenerationError

log = logging.getLogger("mockup.huggingface")

WHITE = (255, 255, 255)
MAIN_PANEL_RATIO = 0.7  # lebar panel foto utama pada kanvas referensi (sisanya kolom close-up)
API_NAME = "/edit_image"

# Nilai default UI Space (index.html): seed 0 + acak, guidance 1.0, 4 langkah.
SPACE_DEFAULTS = {"seed": 0, "randomize_seed": True, "guidance_scale": 1.0, "steps": 4}


def _fit(img: Image.Image, w: int, h: int) -> Image.Image:
    """Muat gambar ke kotak w x h tanpa distorsi, sisanya putih."""
    img = img.copy()
    img.thumbnail((w, h), Image.LANCZOS)
    canvas = Image.new("RGB", (w, h), WHITE)
    canvas.paste(img, ((w - img.width) // 2, (h - img.height) // 2))
    return canvas


def build_reference(images: list[bytes], size: int) -> bytes:
    """Satukan foto menjadi SATU kanvas persegi (Space hanya menerima 1 gambar).

    1 foto  : foto di-padding putih menjadi 1:1.
    2-3 foto: panel kiri (70%) = foto utama, kolom kanan (30%) = close-up logo, dipisah garis tipis.
    """
    imgs = [Image.open(io.BytesIO(b)).convert("RGB") for b in images[:3]]
    if len(imgs) == 1:
        canvas = _fit(imgs[0], size, size)
    else:
        main_w = int(size * MAIN_PANEL_RATIO)
        col_w = size - main_w
        canvas = Image.new("RGB", (size, size), WHITE)
        canvas.paste(_fit(imgs[0], main_w, size), (0, 0))
        extras = imgs[1:]
        cell_h = size // len(extras)
        for i, im in enumerate(extras):
            canvas.paste(_fit(im, col_w, cell_h), (main_w, i * cell_h))
        draw = ImageDraw.Draw(canvas)
        draw.line([(main_w, 0), (main_w, size)], fill=(200, 200, 200), width=3)
    buf = io.BytesIO()
    canvas.save(buf, "JPEG", quality=92)
    return buf.getvalue()


def _square_white(img: Image.Image) -> Image.Image:
    """Hasil dibuat persegi dengan padding putih (tanpa memotong lengan/ujung baju)."""
    w, h = img.size
    if w == h:
        return img
    s = max(w, h)
    canvas = Image.new("RGB", (s, s), WHITE)
    canvas.paste(img, ((s - w) // 2, (s - h) // 2))
    return canvas


def _decode_output(result) -> bytes:
    """Hasil Space: {"image": "data:image/png;base64,...", "seed": n}. Dibaca defensif."""
    if isinstance(result, (list, tuple)) and result:
        result = result[0]
    if isinstance(result, str) and result.lstrip().startswith("{"):
        result = json.loads(result)
    if isinstance(result, dict):
        result = result.get("image")
    if not isinstance(result, str) or not result:
        raise GenerationError("Model tidak mengembalikan gambar. Coba foto/instruksi lain.", 422)
    b64 = result.split(",", 1)[1] if result.startswith("data:") else result
    return base64.b64decode(b64)


class _Retryable(Exception):
    """Gangguan sementara (GPU tidak tersedia, koneksi putus): boleh dicoba sekali lagi."""


def _map_error(e: Exception) -> Exception:
    """Petakan error gradio_client/Space ke GenerationError (final) atau _Retryable."""
    msg = str(e)
    low = msg.lower()
    if "quota" in low or "gpu limit" in low:
        wait = re.search(r"retry in ([0-9:]+(?:\s*days?,\s*[0-9:]+)?)", msg, re.I)
        extra = f" Coba lagi dalam {wait.group(1)}." if wait else " Coba lagi besok."
        return GenerationError(
            "Kuota GPU gratis Hugging Face (ZeroGPU) untuk akun ini sudah habis." + extra, 429
        )
    if any(k in low for k in ("401", "403", "unauthorized", "invalid token", "invalid user token")):
        return GenerationError("Token Hugging Face ditolak. Periksa HF_TOKEN (cukup tipe read).", 503)
    if "configuration not found" in low or "failed to load adapter" in low:
        return GenerationError("LoRA di HF_SPACE_LORA tidak dikenal oleh Space. Cek .env.", 502)
    if any(k in low for k in ("paused", "sleeping", "building", "runtime_error", "could not fetch config",
                              "invalid state", "not running")):
        return GenerationError("Space Hugging Face sedang tidak aktif (tidur/dijeda/error). Coba lagi nanti.", 503)
    return _Retryable(f"{type(e).__name__}: {msg[:200]}")


class HuggingFaceImageGenerator:
    def __init__(
        self,
        token: str,
        space: str,
        lora: str,
        timeout_s: int = 300,
        retries: int = 1,
        max_input_px: int = 1024,
    ):
        if not space:
            raise GenerationError("HF_SPACE belum diatur di server.", 503)
        if not token:
            log.warning("HF_TOKEN kosong: memakai kuota ZeroGPU anonim (sangat kecil).")
        self._token = token or None
        self._space = space
        self._lora = lora
        self._timeout = timeout_s
        self._retries = retries
        self._max_px = max_input_px

    def _call(self, ref: bytes, prompt: str) -> bytes:
        from gradio_client import Client  # impor lambat: hanya dibutuhkan penyedia ini

        try:
            client = Client(self._space, token=self._token, verbose=False)
            job = client.submit(
                image_b64="data:image/jpeg;base64," + base64.b64encode(ref).decode(),
                prompt=prompt,
                lora_adapter=self._lora,
                api_name=API_NAME,
                **SPACE_DEFAULTS,
            )
            try:
                result = job.result(timeout=self._timeout)
            except concurrent.futures.TimeoutError:
                job.cancel()
                raise TimeoutError("timeout")
        except TimeoutError:
            raise
        except Exception as e:  # noqa: BLE001 - dipetakan ke pesan yang ramah
            raise _map_error(e) from e

        out = Image.open(io.BytesIO(_decode_output(result))).convert("RGB")
        out = _square_white(out)
        buf = io.BytesIO()
        out.save(buf, "PNG")
        return buf.getvalue()

    async def generate(self, prompt: str, images: list[bytes]) -> bytes:
        try:
            ref = await asyncio.to_thread(build_reference, images, self._max_px)
        except (UnidentifiedImageError, OSError):
            raise GenerationError("Foto input tidak dapat diproses.", 422)

        last = "unknown"
        for attempt in range(self._retries + 1):
            try:
                return await asyncio.to_thread(self._call, ref, prompt)
            except GenerationError:
                raise
            except TimeoutError:
                # tidak dicoba ulang: menunggu lagi hanya membakar kuota GPU
                raise GenerationError("Layanan gambar terlalu lama merespons.", 504)
            except (_Retryable, UnidentifiedImageError, OSError, ValueError) as e:
                last = str(e)[:200]
                log.warning("hf-space gagal (percobaan %s): %s", attempt + 1, last)
                if attempt < self._retries:
                    await asyncio.sleep(2 ** (attempt + 1))

        raise GenerationError("Layanan gambar Hugging Face sedang sibuk. Coba lagi nanti.", 503)
