import os
from dataclasses import dataclass
from dotenv import load_dotenv

load_dotenv()

PROVIDERS = ("huggingface", "cloudflare")


def _int(name: str, default: int) -> int:
    return int(os.getenv(name, str(default)))


@dataclass(frozen=True)
class Settings:
    # Penyedia default bila klien tidak memilih: "huggingface" atau "cloudflare"
    provider: str = os.getenv("IMAGE_PROVIDER", "huggingface").strip().lower()

    # Hugging Face Space (ZeroGPU): Qwen-Image-Edit-2509 + LoRA, dipanggil via gradio_client
    hf_token: str = os.getenv("HF_TOKEN", "")  # token read akun gratis -> kuota ZeroGPU akun
    hf_space: str = os.getenv("HF_SPACE", "prithivMLmods/Qwen-Image-Edit-2509-LoRAs-Fast").strip()
    # LoRA wajib dipilih di Space ini; Light-Restoration = cahaya studio rata, bayangan hilang
    hf_lora: str = os.getenv("HF_SPACE_LORA", "Light-Restoration").strip()
    # sisi kanvas reference sheet; Space mengubah sisi terpanjang ke 1024 px
    hf_max_input_px: int = _int("HF_MAX_INPUT_PX", 1024)
    hf_timeout_s: int = _int("HF_TIMEOUT_S", 300)  # termasuk antre di ZeroGPU
    # false (default) = hanya foto utama yang dikirim ke Space. true = foto utama + close-up
    # digabung jadi reference sheet (risiko: close-up disalin sebagai tempelan baru di baju).
    hf_use_sheet: bool = os.getenv("HF_USE_SHEET", "false").strip().lower() in ("1", "true", "yes")
    # Seed default tetap -> hasil konsisten & bisa diulang. -1 = selalu acak.
    # force=true tanpa seed = seed acak (agar "buat ulang" memberi variasi baru).
    hf_seed: int = _int("HF_SEED", 42)
    # LoRA Fast didistilasi untuk guidance 1.0 dan 4 langkah; ubah hanya bila perlu.
    hf_guidance: float = float(os.getenv("HF_GUIDANCE", "1.0"))
    hf_steps: int = _int("HF_STEPS", 4)

    # Pascaproses katalog (semua penyedia): latar putih murni, baju di tengah, ukuran seragam
    catalog_postprocess: bool = os.getenv("CATALOG_POSTPROCESS", "true").strip().lower() in ("1", "true", "yes")
    catalog_fill_w: float = float(os.getenv("CATALOG_FILL_W", "0.94"))  # lebar baju / lebar frame
    catalog_fill_h: float = float(os.getenv("CATALOG_FILL_H", "0.90"))  # tinggi maksimal
    catalog_output_px: int = _int("CATALOG_OUTPUT_PX", 1024)
    # true = hasil PNG TRANSPARAN (latar dihapus dengan rembg). false = latar putih seperti sebelumnya.
    catalog_transparent: bool = os.getenv("CATALOG_TRANSPARENT", "true").strip().lower() in ("1", "true", "yes")

    # Cloudflare Workers AI
    cf_account_id: str = os.getenv("CLOUDFLARE_ACCOUNT_ID", "")
    cf_api_token: str = os.getenv("CLOUDFLARE_API_TOKEN", "")
    cf_model: str = os.getenv("CLOUDFLARE_IMAGE_MODEL", "@cf/black-forest-labs/flux-2-klein-4b")
    # Catatan rilis Cloudflare: gambar input harus lebih kecil dari 512x512 (verifikasi di halaman model)
    cf_max_input_px: int = _int("CLOUDFLARE_MAX_INPUT_PX", 512)

    # Gemini API (teks, free tier) untuk ringkasan penjualan harian
    gemini_api_key: str = os.getenv("GEMINI_API_KEY", "")
    gemini_model: str = os.getenv("GEMINI_MODEL", "gemini-3.5-flash-lite").strip()
    gemini_timeout_s: int = _int("GEMINI_TIMEOUT_S", 30)

    admin_token: str = os.getenv("ADMIN_SERVICE_TOKEN", "")
    # Batas harian TERPISAH per penyedia, agar batas kecil HF tidak ikut membatasi Cloudflare.
    # HF: kuota ZeroGPU akun gratis hanya cukup untuk beberapa gambar per hari.
    max_daily_hf: int = _int("MAX_DAILY_GENERATIONS_HF", 3)
    # Cloudflare: tetap seperti sebelumnya (MAX_DAILY_GENERATIONS lama masih dibaca).
    max_daily_cf: int = _int("MAX_DAILY_GENERATIONS_CF", _int("MAX_DAILY_GENERATIONS", 20))
    max_upload_mb: int = _int("MAX_UPLOAD_MB", 8)
    storage_dir: str = os.getenv("STORAGE_DIR", "./storage")
    public_base_url: str = os.getenv("PUBLIC_BASE_URL", "http://localhost:8000").rstrip("/")
    request_timeout_s: int = 90  # Cloudflare

    @property
    def default_provider(self) -> str:
        return self.provider if self.provider in PROVIDERS else "huggingface"

    def model_for(self, provider: str) -> str:
        """Nama model untuk penyedia tertentu (masuk cache key dan respons)."""
        if provider == "cloudflare":
            return self.cf_model
        return f"{self.hf_space}:{self.hf_lora}:cfg{self.hf_guidance}:s{self.hf_steps}"

    def daily_limit(self, provider: str) -> int:
        return self.max_daily_cf if provider == "cloudflare" else self.max_daily_hf


def get_settings() -> Settings:
    return Settings()
