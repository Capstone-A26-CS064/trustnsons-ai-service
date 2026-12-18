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

from contextlib import asynccontextmanager

from fastapi import Depends, FastAPI, File, Form, HTTPException, Request, UploadFile
from fastapi.encoders import jsonable_encoder
from fastapi.exceptions import RequestValidationError
from fastapi.responses import FileResponse, JSONResponse
from fastapi.security import APIKeyHeader, HTTPAuthorizationCredentials, HTTPBearer
from PIL import Image, UnidentifiedImageError
from pydantic import BaseModel, ConfigDict, Field, field_validator

from .config import Settings, get_settings
from .cloudflare_client import CloudflareImageGenerator
from .errors import GenerationError
from .gemini_client import GeminiTextClient
from .huggingface_client import HuggingFaceImageGenerator
from .cutout import CutoutError, normalize_transparent, preload as preload_cutout
from .postprocess import normalize_catalog, to_rgb_white
from .prompts import PROMPT_VERSION, build_prompt, layout_for
from .sales import (
    OUTPUT_SCHEMA,
    SUMMARY_PROMPT_VERSION,
    SalesSummaryRequest,
    SalesSummaryResponse,
    build_summary_prompt,
    compute_stats,
    facts_for_prompt,
    parse_model_json,
    template_summary,
)
from . import size_recommender
from .size_recommender import SizeInputError, SizeModelUnavailable

MIN_SIDE_PX = 512
MIN_SIDE_CLOSEUP_PX = 128
MAX_SIDE_PX = 2048
ALLOWED_FORMATS = {"JPEG", "PNG", "WEBP"}

log = logging.getLogger("mockup.api")


@asynccontextmanager
async def lifespan(_: FastAPI):
    # muat model ukuran saat server start, supaya request pertama tidak lambat
    status = size_recommender.model_status()
    if not status["loaded"]:
        log.error("model ukuran belum siap: %s", status.get("error"))
    if get_settings().catalog_transparent:
        try:  # muat model penghapus latar sekarang, bukan saat mockup pertama
            await asyncio.to_thread(preload_cutout)
        except Exception:  # noqa: BLE001 - mockup tetap jalan (latar putih) bila gagal
            log.exception("model penghapus latar gagal dimuat")
    yield


app = FastAPI(
    title="Trust & Sons - AI Service",
    description=(
        "Layanan AI terpisah untuk backend Express: rekomendasi ukuran (model ML), mockup "
        "katalog (Generative AI), dan ringkasan penjualan harian (Gemini). Semua endpoint /v1/* hanya bisa dipanggil dengan token layanan "
        "(header `Authorization: Bearer <token>` atau `X-API-Key: <token>`)."
    ),
    version="1.1.0",
    lifespan=lifespan,
)


@app.exception_handler(RequestValidationError)
async def _validation_error(_: Request, exc: RequestValidationError):
    """Error 422 dibuat jadi satu kalimat di 'detail' (backend Express menampilkannya apa adanya)."""
    pesan = []
    for e in exc.errors():
        loc = ".".join(str(x) for x in e.get("loc", []) if x not in ("body", "query", "path"))
        tipe = e.get("type", "")
        if tipe == "missing":
            msg = "wajib diisi"
        elif tipe in ("float_parsing", "float_type", "int_parsing", "int_type"):
            msg = "harus berupa angka"
        elif tipe == "literal_error":
            msg = f"harus salah satu dari {e.get('ctx', {}).get('expected', '')}"
        else:
            msg = e.get("msg", "tidak valid")
        pesan.append(f"{loc}: {msg}" if loc else msg)
    return JSONResponse(status_code=422, content={"detail": "; ".join(pesan) or "Input tidak valid.", "errors": jsonable_encoder(exc.errors())})

_budget_lock = asyncio.Lock()
_budget: dict = {"day": date.today(), "counts": {}}  # hitungan per penyedia


# ---------- dependencies ----------
bearer_scheme = HTTPBearer(auto_error=False)  # memunculkan tombol "Authorize" di /docs
api_key_scheme = APIKeyHeader(name="X-API-Key", auto_error=False)


def require_admin(
    creds: HTTPAuthorizationCredentials | None = Depends(bearer_scheme),
    api_key: str | None = Depends(api_key_scheme),
    settings: Settings = Depends(get_settings),
) -> None:
    """Token layanan: hanya backend Express (server-to-server) yang memegangnya.

    Diterima lewat `Authorization: Bearer <token>` atau `X-API-Key: <token>`.
    Pengguna (admin/pelanggan) tidak pernah memanggil layanan ini langsung."""
    expected = settings.admin_token
    if not expected:
        raise HTTPException(503, "ADMIN_SERVICE_TOKEN belum diatur di server AI.")
    token = (creds.credentials if creds else "") or (api_key or "")
    if not token or not secrets.compare_digest(token.encode(), expected.encode()):
        raise HTTPException(401, "Tidak berwenang: token layanan AI salah atau tidak dikirim.")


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
    transparent: bool = False  # true = PNG dengan latar transparan (alpha); false = latar putih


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


class SizeRecommendationRequest(BaseModel):
    """Isi lebar_dada_cm + panjang_baju_cm (disarankan), ATAU tinggi_cm + berat_kg."""

    model_config = ConfigDict(json_schema_extra={"examples": [
        {"lebar_dada_cm": 55, "panjang_baju_cm": 67, "tinggi_cm": 170, "berat_kg": 65, "fit_preference": "regular"},
        {"tinggi_cm": 170, "berat_kg": 65, "fit_preference": "regular"},
    ]})

    lebar_dada_cm: float | None = Field(None, description="Lebar dada kemeja acuan (ketiak ke ketiak), cm. Rentang 35-75")
    panjang_baju_cm: float | None = Field(None, description="Panjang kemeja acuan, cm. Rentang 50-90")
    tinggi_cm: float | None = Field(None, description="Tinggi badan, cm. Rentang 140-210")
    berat_kg: float | None = Field(None, description="Berat badan, kg. Rentang 35-150")
    fit_preference: Literal["slim", "regular", "loose"] = Field("regular", description="Preferensi potongan")

    @field_validator("fit_preference", mode="before")
    @classmethod
    def _lower(cls, v):
        return v.strip().lower() if isinstance(v, str) else v


class SizeChartRow(BaseModel):
    ukuran: str
    lebar_dada_cm: float
    panjang_cm: float


class SizeRecommendationResponse(BaseModel):
    tersedia: bool
    mode: Literal["satu_ukuran", "dua_ukuran", "tidak_tersedia"]
    metode: Literal["ukuran_baju", "ukuran_badan"]
    ukuran_utama: str | None
    keyakinan: float | None
    ukuran_kedua: str | None
    rentang_ukuran: list[str]
    keyakinan_rentang: float | None = None
    fit_preference: str
    sumber: str
    pesan: str | None = None
    catatan: str | None = None
    arah: str | None = None
    size_chart: list[SizeChartRow]


# ---------- routes ----------
@app.get("/health")
def health(settings: Settings = Depends(get_settings)):
    """Tanpa token. Dipakai backend/hosting untuk cek server hidup dan model siap."""
    store = Path(settings.storage_dir) / "mockups"
    try:
        n_png = sum(1 for _ in store.glob("*.png")) if store.exists() else 0
    except OSError:
        n_png = -1
    return {
        "status": "ok",
        "size_model": size_recommender.model_status(),
        # untuk memeriksa penyimpanan mockup (bukan rahasia)
        "storage": {"dir": str(store), "exists": store.exists(), "png_files": n_png},
    }


@app.post(
    "/v1/size-recommendation",
    response_model=SizeRecommendationResponse,
    response_model_exclude_none=True,
    dependencies=[Depends(require_admin)],
)
def size_recommendation(req: SizeRecommendationRequest):
    """Rekomendasi ukuran S-XL Fortis Waffle Shirt.

    - **Metode ukuran_baju** (disarankan): pelanggan mengukur kemeja yang pas di badannya
      (lebar dada & panjang). Tinggi & berat opsional sebagai data tambahan.
    - **Metode ukuran_badan**: hanya tinggi & berat badan (akurasi lebih rendah, ~52%).

    `mode`: `satu_ukuran` bila model yakin, `dua_ukuran` bila ragu (tampilkan `rentang_ukuran`),
    `tidak_tersedia` bila perkiraan di atas XL."""
    try:
        return size_recommender.recommend(
            lebar_dada_cm=req.lebar_dada_cm,
            panjang_baju_cm=req.panjang_baju_cm,
            tinggi_cm=req.tinggi_cm,
            berat_kg=req.berat_kg,
            fit_preference=req.fit_preference,
        )
    except SizeInputError as e:
        raise HTTPException(422, str(e))
    except SizeModelUnavailable as e:
        size_recommender.load_artifacts.cache_clear()
        raise HTTPException(503, str(e))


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
    h.update(f"{chosen}|{model}|{PROMPT_VERSION}|{layout}|{settings.catalog_postprocess}|{settings.catalog_transparent}".encode())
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
    transparent = False
    if settings.catalog_transparent:
        try:
            out = await asyncio.to_thread(
                normalize_transparent,
                out,
                settings.catalog_fill_w,
                settings.catalog_fill_h,
                settings.catalog_output_px,
            )
            transparent = True
        except Exception as e:  # noqa: BLE001 - jangan gagalkan mockup; turun ke latar putih
            log.exception("pemotongan latar gagal (%s), memakai latar putih", type(e).__name__)
    if not transparent and settings.catalog_postprocess:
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
        transparent=transparent,
    )
    cache_meta.write_text(json.dumps(result))
    return MockupResponse(**result, cached=False)


@app.post("/v1/sales-summary", response_model=SalesSummaryResponse, dependencies=[Depends(require_admin)])
async def sales_summary(req: SalesSummaryRequest, settings: Settings = Depends(get_settings)):
    """Ringkasan penjualan harian (Gemini API). Dipanggil backend Express dengan transaksi hari itu.

    Angka dihitung di server; Gemini hanya menulis narasinya. Bila Gemini gagal, tetap
    200 dengan ringkasan template, ai_generated=false, dan alasan di 'note'."""
    day = req.date or date.today()
    stats = compute_stats(req)

    if not req.transactions:
        return SalesSummaryResponse(
            date=day, ai_generated=False, model=None, prompt_version=SUMMARY_PROMPT_VERSION,
            stats=stats, note="Tidak ada transaksi, ringkasan dibuat tanpa AI.",
            **template_summary(req, stats),
        )

    note = None
    try:
        client = GeminiTextClient(settings.gemini_api_key, settings.gemini_model, settings.gemini_timeout_s)
        prompt = build_summary_prompt(facts_for_prompt(req, day, stats))
        text = await client.generate_json(prompt, OUTPUT_SCHEMA)
        content = parse_model_json(text)
        return SalesSummaryResponse(
            date=day, ai_generated=True, model=settings.gemini_model,
            prompt_version=SUMMARY_PROMPT_VERSION, stats=stats, **content,
        )
    except GenerationError as e:
        note = str(e)
    except ValueError as e:  # jawaban model tidak bisa diurai
        log.warning("jawaban Gemini tidak valid: %s", e)
        note = "Jawaban AI tidak bisa dibaca, ringkasan dibuat tanpa AI."
    except Exception as e:  # noqa: BLE001
        log.exception("ringkasan Gemini gagal tak terduga")
        note = f"Error tak terduga di Gemini ({type(e).__name__}), ringkasan dibuat tanpa AI."

    return SalesSummaryResponse(
        date=day, ai_generated=False, model=None, prompt_version=SUMMARY_PROMPT_VERSION,
        stats=stats, note=note, **template_summary(req, stats),
    )


@app.get("/files/{name}")
def get_file(name: str, settings: Settings = Depends(get_settings)):
    """Gambar mockup. Nama acak (hash+uuid) dan divalidasi agar tidak bisa path traversal."""
    if not re.fullmatch(r"[0-9a-f]{16}-[0-9a-f]{6}\.png", name):
        raise HTTPException(404, "Tidak ditemukan.")
    path = _storage(settings) / name
    if not path.exists():
        raise HTTPException(404, "Tidak ditemukan.")
    return FileResponse(path, media_type="image/png")