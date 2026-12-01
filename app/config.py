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

    # Cloudflare Workers AI
    cf_account_id: str = os.getenv("CLOUDFLARE_ACCOUNT_ID", "")
    cf_api_token: str = os.getenv("CLOUDFLARE_API_TOKEN", "")
    cf_model: str = os.getenv("CLOUDFLARE_IMAGE_MODEL", "@cf/black-forest-labs/flux-2-klein-4b")
    # Catatan rilis Cloudflare: gambar input harus lebih kecil dari 512x512 (verifikasi di halaman model)
    cf_max_input_px: int = _int("CLOUDFLARE_MAX_INPUT_PX", 512)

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
        return f"{self.hf_space}:{self.hf_lora}"

    def daily_limit(self, provider: str) -> int:
        return self.max_daily_cf if provider == "cloudflare" else self.max_daily_hf


def get_settings() -> Settings:
    return Settings()
