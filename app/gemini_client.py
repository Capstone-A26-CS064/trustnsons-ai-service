"""Klien teks Gemini API (REST lewat httpx, tanpa SDK tambahan).

Format permintaan mengikuti dokumentasi structured output Gemini:
  POST https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent
  header x-goog-api-key, generationConfig.responseFormat.text = {mimeType, schema}
Bila server menolak field responseFormat (400), dicoba sekali lagi tanpa skema; prompt
sudah meminta JSON dan jawabannya diurai secara defensif.
"""
import asyncio
import logging

import httpx

from .errors import GenerationError

log = logging.getLogger("mockup.gemini")
API_BASE = "https://generativelanguage.googleapis.com/v1beta/models"


class GeminiTextClient:
    def __init__(
        self,
        api_key: str,
        model: str,
        timeout_s: int = 30,
        retries: int = 1,
        transport: httpx.AsyncBaseTransport | None = None,  # untuk tes
    ):
        if not api_key:
            raise GenerationError("GEMINI_API_KEY belum diatur di server.", 503)
        self.model = model
        self._url = f"{API_BASE}/{model}:generateContent"
        self._headers = {"x-goog-api-key": api_key, "Content-Type": "application/json"}
        self._timeout = timeout_s
        self._retries = retries
        self._transport = transport

    @staticmethod
    def _error_text(resp: httpx.Response) -> str:
        try:
            return str(resp.json().get("error", {}).get("message", ""))[:200]
        except Exception:  # noqa: BLE001
            return resp.text[:200]

    @staticmethod
    def _extract_text(body: dict) -> str:
        cands = body.get("candidates") or []
        if not cands:
            reason = (body.get("promptFeedback") or {}).get("blockReason")
            raise GenerationError(f"Gemini tidak memberi jawaban{f' ({reason})' if reason else ''}.", 422)
        parts = (cands[0].get("content") or {}).get("parts") or []
        text = "".join(p.get("text", "") for p in parts)
        if not text.strip():
            raise GenerationError("Gemini mengembalikan jawaban kosong.", 422)
        return text

    async def generate_json(self, prompt: str, schema: dict | None = None) -> str:
        """Kirim prompt, kembalikan teks jawaban (diharapkan JSON)."""
        gen_cfg: dict = {"temperature": 0.4}
        if schema:
            gen_cfg["responseFormat"] = {"text": {"mimeType": "application/json", "schema": schema}}
        payload = {"contents": [{"role": "user", "parts": [{"text": prompt}]}], "generationConfig": gen_cfg}

        last = "unknown"
        for attempt in range(self._retries + 1):
            try:
                async with httpx.AsyncClient(timeout=self._timeout, transport=self._transport) as c:
                    resp = await c.post(self._url, headers=self._headers, json=payload)
            except httpx.TimeoutException:
                raise GenerationError("Gemini terlalu lama merespons. Ringkasan dibuat tanpa AI.", 504)
            except httpx.HTTPError as e:
                last = type(e).__name__
            else:
                code = resp.status_code
                if code == 200:
                    return self._extract_text(resp.json())
                if code == 400 and "responseFormat" in gen_cfg:
                    log.warning("Gemini menolak responseFormat, coba tanpa skema: %s", self._error_text(resp))
                    gen_cfg.pop("responseFormat")
                    continue
                if code == 429:
                    raise GenerationError(
                        "Kuota gratis Gemini API sedang habis atau terlalu banyak permintaan. Coba lagi nanti.", 429
                    )
                if code in (401, 403):
                    raise GenerationError("GEMINI_API_KEY ditolak. Periksa key di Google AI Studio.", 503)
                if code == 404:
                    raise GenerationError(f"Model Gemini '{self.model}' tidak ditemukan. Cek GEMINI_MODEL.", 502)
                if 400 <= code < 500:
                    raise GenerationError(f"Gemini menolak permintaan: {self._error_text(resp)}", 502)
                last = f"http {code}"
            log.warning("gemini gagal (percobaan %s): %s", attempt + 1, last)
            if attempt < self._retries:
                await asyncio.sleep(2 ** attempt)
        raise GenerationError("Layanan Gemini sedang sibuk. Coba lagi nanti.", 503)
