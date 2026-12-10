import asyncio
import base64
import io
import logging

import httpx
from PIL import Image

from .errors import GenerationError

log = logging.getLogger("mockup.cloudflare")
API_BASE = "https://api.cloudflare.com/client/v4/accounts"


def _shrink(jpeg_bytes: bytes, max_px: int) -> bytes:
    """Perkecil gambar input agar tidak melewati batas ukuran model."""
    img = Image.open(io.BytesIO(jpeg_bytes)).convert("RGB")
    img.thumbnail((max_px, max_px))
    buf = io.BytesIO()
    img.save(buf, "JPEG", quality=92)
    return buf.getvalue()


class CloudflareImageGenerator:
    def __init__(
        self,
        account_id: str,
        api_token: str,
        model: str,
        timeout_s: int = 90,
        retries: int = 2,
        max_input_px: int = 512,
        transport: httpx.AsyncBaseTransport | None = None,  # untuk tes
    ):
        if not account_id or not api_token:
            raise GenerationError(
                "CLOUDFLARE_ACCOUNT_ID / CLOUDFLARE_API_TOKEN belum diatur di server.", 503
            )
        self._url = f"{API_BASE}/{account_id}/ai/run/{model}"
        self._headers = {"Authorization": f"Bearer {api_token}"}
        self._timeout = timeout_s
        self._retries = retries
        self._max_px = max_input_px
        self._transport = transport

    last_seed: int | None = None  # FLUX.2 klein di Workers AI tidak mendokumentasikan seed

    async def generate(self, prompt: str, images: list[bytes], seed: int | None = None) -> bytes:
        # seed diabaikan: parameter ini tidak ada di skema model Cloudflare
        # FLUX.2 klein: multipart, field input_image_0..3 (maks 4 gambar referensi)
        files = {
            f"input_image_{i}": (f"ref{i}.jpg", _shrink(img, self._max_px), "image/jpeg")
            for i, img in enumerate(images[:4])
        }
        data = {"prompt": prompt, "width": "1024", "height": "1024"}

        last: str | None = None
        for attempt in range(self._retries + 1):
            try:
                async with httpx.AsyncClient(timeout=self._timeout, transport=self._transport) as c:
                    resp = await c.post(self._url, headers=self._headers, data=data, files=files)
            except httpx.TimeoutException:
                last = "timeout"
            except httpx.HTTPError as e:
                last = type(e).__name__
            else:
                if resp.status_code == 200:
                    return self._extract_image(resp)
                self._raise_for_status(resp)  # 4xx: berhenti. 5xx: lanjut retry
                last = f"http {resp.status_code}"
            log.warning("cloudflare gagal (percobaan %s): %s", attempt + 1, last)
            await asyncio.sleep(2 ** attempt)

        if last == "timeout":
            raise GenerationError("Layanan gambar terlalu lama merespons.", 504)
        raise GenerationError("Layanan gambar sedang sibuk. Coba lagi nanti.", 503)

    @staticmethod
    def _error_text(resp: httpx.Response) -> str:
        try:
            errs = resp.json().get("errors") or []
            return "; ".join(str(e.get("message", e)) for e in errs)[:200]
        except Exception:
            return resp.text[:200]

    def _raise_for_status(self, resp: httpx.Response) -> None:
        code = resp.status_code
        if code == 429:
            raise GenerationError(
                "Kuota harian Cloudflare habis (reset 00:00 UTC). Coba lagi nanti.", 429
            )
        if code in (401, 403):
            raise GenerationError(
                "Token Cloudflare ditolak. Periksa CLOUDFLARE_API_TOKEN dan izin Workers AI.", 503
            )
        if 400 <= code < 500:
            raise GenerationError(f"Cloudflare menolak permintaan: {self._error_text(resp)}", 502)
        # 5xx: biarkan pemanggil mencoba ulang

    @staticmethod
    def _extract_image(resp: httpx.Response) -> bytes:
        if resp.headers.get("content-type", "").startswith("image/"):
            return resp.content
        body = resp.json()
        result = body.get("result", body) if isinstance(body, dict) else {}
        b64 = result.get("image") if isinstance(result, dict) else None
        if not b64:
            raise GenerationError("Model tidak mengembalikan gambar. Coba foto/instruksi lain.", 422)
        return base64.b64decode(b64)
