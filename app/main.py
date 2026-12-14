import asyncio
import hashlib
import io
import json
import logging
import re
import secrets
import uuid
from datetime import date
from pathlib import Path
from typing import Literal

from fastapi import Depends, FastAPI, File, Form, HTTPException, UploadFile
from fastapi.security import HTTPAuthorizationCredentials, HTTPBearer
from fastapi.responses import FileResponse
from PIL import Image, UnidentifiedImageError
from pydantic import BaseModel

from .config import Settings, get_settings
from .cloudflare_client import CloudflareImageGenerator
from .errors import GenerationError
from .huggingface_client import HuggingFaceImageGenerator
from .postprocess import normalize_catalog, to_rgb_white
from .prompts import PROMPT_VERSION, build_prompt, layout_for

MIN_SIDE_PX = 512
MIN_SIDE_CLOSEUP_PX = 128
MAX_SIDE_PX = 2048
ALLOWED_FORMATS = {"JPEG", "PNG", "WEBP"}

app = FastAPI(title="Trust & Sons - AI Service (Mockup)")
log = logging.getLogger("mockup.api")

_budget_lock = asyncio.Lock()
_budget: dict = {"day": date.today(), "counts": {}}  # hitungan per penyedia


# ---------- dependencies ----------
bearer_scheme = HTTPBearer(auto_error=False)  # memunculkan tombol "Authorize" di /docs


def require_admin(
    creds: HTTPAuthorizationCredentials | None = Depends(bearer_scheme),
    settings: Settings = Depends(get_settings),
) -> None:
    """Dipanggil server-to-server oleh backend Express setelah admin login."""
    expected = settings.admin_token
    token = creds.credentials if creds else ""
    if not expected or not secrets.compare_digest(token.encode(), expected.encode()):
        raise HTTPException(401, "Tidak berwenang.")


def build_generator(provider: str, settings: Settings):
    """Buat generator untuk penyedia pilihan (huggingface atau cloudflare). Dipakai juga smoke_test."""
    if provider == "huggingface":
        return HuggingFaceImageGenerator(
            settings.hf_token,
            settings.hf_space,
            settings.hf_lora,
            settings.hf_timeout_s,
            max_input_px=settings.hf_max_input_px,
            guidance_scale=settings.hf_guidance,
            steps=settings.hf_steps,
        )
    if provider == "cloudflare":
        return CloudflareImageGenerator(
            settings.cf_account_id,
            settings.cf_api_token,
            settings.cf_model,
            settings.request_timeout_s,
            max_input_px=settings.cf_max_input_px,
        )
    raise GenerationError(f"Penyedia '{provider}' tidak dikenal.", 422)


# ---------- schemas ----------
class MockupResponse(BaseModel):
    id: str
    status: Literal["pending_review"]  # admin meninjau sebelum tampil di katalog
    image_url: str
    cached: bool
    provider: str
    model: str
    prompt_version: str
    seed: int | None = None  # kirim lagi sebagai 'seed' untuk mengulang hasil yang disukai


# ---------- helpers ----------
def _storage(settings: Settings) -> Path:
    p = Path(settings.storage_dir) / "mockups"
    p.mkdir(parents=True, exist_ok=True)
    return p


def _clean_text(value: str | None, max_len: int) -> str | None:
    if not value:
        return None
    value = re.sub(r"[\x00-\x1f\x7f\"]", " ", value).strip()
    return value[:max_len] or None


async def _read_and_validate(f: UploadFile, settings: Settings, min_side: int = MIN_SIDE_PX) -> bytes:
    raw = await f.read(settings.max_upload_mb * 1024 * 1024 + 1)
    if len(raw) > settings.max_upload_mb * 1024 * 1024:
        raise HTTPException(413, f"Ukuran file melebihi {settings.max_upload_mb} MB.")
    try:
        img = Image.open(io.BytesIO(raw))
        fmt = img.format
        img.load()
    except (UnidentifiedImageError, OSError):
        raise HTTPException(415, f"'{f.filename}' bukan file gambar yang valid.")
    if fmt not in ALLOWED_FORMATS:
        raise HTTPException(415, "Format harus JPG, PNG, atau WEBP.")
    if min(img.size) < min_side:
        raise HTTPException(
            422, f"'{f.filename}': resolusi terlalu kecil (minimal {min_side}px pada sisi terpendek)."
        )
    # normalisasi: buang EXIF/metadata, batasi ukuran, hemat token
    img = to_rgb_white(img)  # PNG transparan -> latar putih (bukan hitam)
    img.thumbnail((MAX_SIDE_PX, MAX_SIDE_PX))
    buf = io.BytesIO()
    img.save(buf, "JPEG", quality=92)
    return buf.getvalue()


def _reset_if_new_day() -> None:
    today = date.today()
    if _budget["day"] != today:
        _budget.update(day=today, counts={})


async def _consume_budget(settings: Settings, provider: str) -> None:
    async with _budget_lock:
        _reset_if_new_day()
        used = _budget["counts"].get(provider, 0)
        if used >= settings.daily_limit(provider):
            raise HTTPException(
                429, f"Batas pembuatan mockup hari ini untuk penyedia '{provider}' tercapai."
            )
        _budget["counts"][provider] = used + 1


async def _refund_budget(provider: str) -> None:
    """Gagal di penyedia = tidak dihitung, supaya jatah harian yang kecil tidak terbuang."""
    async with _budget_lock:
        _reset_if_new_day()
        if _budget["counts"].get(provider, 0) > 0:
            _budget["counts"][provider] -= 1


# ---------- routes ----------
@app.get("/health")
def health():
    return {"status": "ok"}


@app.get("/v1/providers", dependencies=[Depends(require_admin)])
def list_providers(settings: Settings = Depends(get_settings)):
    """Daftar penyedia untuk dropdown 'pakai HF atau Cloudflare' di panel admin."""
    used = _budget["counts"] if _budget["day"] == date.today() else {}
    return {
        "default": settings.default_provider,
        "providers": [
            {
                "id": "huggingface",
                "label": f"Hugging Face Space (Qwen-Image-Edit-2509, LoRA {settings.hf_lora})",
                "model": settings.model_for("huggingface"),
                "configured": bool(settings.hf_space),
                "daily_limit": settings.daily_limit("huggingface"),
                "used_today": used.get("huggingface", 0),
            },
            {
                "id": "cloudflare",
                "label": "Cloudflare Workers AI (FLUX.2 klein)",
                "model": settings.cf_model,
                "configured": bool(settings.cf_account_id and settings.cf_api_token),
                "daily_limit": settings.daily_limit("cloudflare"),
                "used_today": used.get("cloudflare", 0),
            },
        ],
    }


@app.post("/v1/mockups", response_model=MockupResponse, dependencies=[Depends(require_admin)])
async def create_mockup(
    photos: list[UploadFile] = File(
        ...,
        description="1-3 foto: foto utama + close-up logo/patch",
        json_schema_extra={"items": {"type": "string", "format": "binary"}},
    ),
    product_name: str = Form(...),
    garment_type: str = Form("short-sleeve work shirt"),
    color: str | None = Form(None),
    view: Literal["front", "back"] = Form("front"),
    extra_notes: str | None = Form(None),
    provider: Literal["huggingface", "cloudflare"] | None = Form(
        None, description="Penyedia gambar. Kosong = IMAGE_PROVIDER di .env"
    ),
    force: bool = Form(False, description="True = abaikan cache dan buat ulang (seed acak bila seed kosong)"),
    seed: int | None = Form(
        None, ge=0, le=2**31 - 1,
        description="Seed tetap untuk mengulang hasil (hanya Hugging Face). Kosong = HF_SEED / acak bila force",
    ),
    settings: Settings = Depends(get_settings),
):
    if not 1 <= len(photos) <= 3:
        raise HTTPException(422, "Unggah 1 sampai 3 foto.")
    name = _clean_text(product_name, 80)
    if not name:
        raise HTTPException(422, "product_name wajib diisi.")
    chosen = provider or settings.default_provider
    model = settings.model_for(chosen)

    images = [
        await _read_and_validate(p, settings, MIN_SIDE_PX if i == 0 else MIN_SIDE_CLOSEUP_PX)
        for i, p in enumerate(photos)
    ]
    meta_in = dict(
        name=name,
        garment=_clean_text(garment_type, 80) or "garment",
        color=_clean_text(color, 40),
        view=view,
        notes=_clean_text(extra_notes, 300),
    )

    h = hashlib.sha256()
    for img in images:
        h.update(hashlib.sha256(img).digest())
    h.update(json.dumps(meta_in, sort_keys=True).encode())
    layout = layout_for(chosen, len(images), settings.hf_use_sheet)
    h.update(f"{chosen}|{model}|{PROMPT_VERSION}|{layout}|{settings.catalog_postprocess}".encode())
    if seed is not None:
        h.update(f"|seed={seed}".encode())  # seed eksplisit = hasil berbeda = cache sendiri
    key = h.hexdigest()[:16]

    store = _storage(settings)
    cache_meta = store / f"{key}.json"
    if cache_meta.exists() and not force:
        m = json.loads(cache_meta.read_text())
        return MockupResponse(**m, cached=True)

    try:
        generator = build_generator(chosen, settings)
    except GenerationError as e:
        raise HTTPException(e.status_code, str(e))

    await _consume_budget(settings, chosen)
    prompt = build_prompt(
        product_name=meta_in["name"],
        garment_type=meta_in["garment"],
        view=view,
        color=meta_in["color"],
        extra_notes=meta_in["notes"],
        layout=layout,
    )
    # mode "single": close-up tidak dikirim ke model (hanya foto utama)
    gen_images = images[:1] if layout == "single" else images
    try:
        if seed is not None:
            use_seed = seed
        elif force or settings.hf_seed < 0:
            use_seed = None  # acak
        else:
            use_seed = settings.hf_seed
        out_bytes = await generator.generate(prompt, gen_images, seed=use_seed)
    except GenerationError as e:
        await _refund_budget(chosen)
        raise HTTPException(e.status_code, str(e))
    except Exception as e:  # noqa: BLE001 - jangan jadi "Internal Server Error" kosong
        log.exception("generate gagal tak terduga (%s)", chosen)
        await _refund_budget(chosen)
        raise HTTPException(502, f"Error tak terduga di penyedia '{chosen}': {type(e).__name__}: {str(e)[:200]}")

    try:
        out = Image.open(io.BytesIO(out_bytes)).convert("RGB")
    except (UnidentifiedImageError, OSError):
        await _refund_budget(chosen)
        raise HTTPException(502, "Hasil dari model bukan gambar yang valid.")
    if settings.catalog_postprocess:
        try:
            out = await asyncio.to_thread(
                normalize_catalog,
                out,
                settings.catalog_fill_w,
                settings.catalog_fill_h,
                settings.catalog_output_px,
            )
        except Exception:  # noqa: BLE001 - pascaproses opsional: pakai hasil mentah
            log.exception("pascaproses katalog gagal, hasil mentah dipakai")

    mockup_id = f"{key}-{uuid.uuid4().hex[:6]}"
    out.save(store / f"{mockup_id}.png", "PNG")
    result = dict(
        id=mockup_id,
        status="pending_review",
        image_url=f"{settings.public_base_url}/files/{mockup_id}.png",
        provider=chosen,
        model=model,
        prompt_version=PROMPT_VERSION,
        seed=generator.last_seed,
    )
    cache_meta.write_text(json.dumps(result))
    return MockupResponse(**result, cached=False)


@app.get("/files/{name}")
def get_file(name: str, settings: Settings = Depends(get_settings)):
    """Gambar mockup. Nama acak (hash+uuid) dan divalidasi agar tidak bisa path traversal."""
    if not re.fullmatch(r"[0-9a-f]{16}-[0-9a-f]{6}\.png", name):
        raise HTTPException(404, "Tidak ditemukan.")
    path = _storage(settings) / name
    if not path.exists():
        raise HTTPException(404, "Tidak ditemukan.")
    return FileResponse(path, media_type="image/png")
