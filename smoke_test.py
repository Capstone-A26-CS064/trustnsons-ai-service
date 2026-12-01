"""Uji nyata ke penyedia gambar (memakai kuota/kredit).
Pemakaian:
  python smoke_test.py foto_produk.jpg "TNS Legacy #Navy" [closeup_logo.jpg ...] [--provider huggingface|cloudflare]
Hasil disimpan ke smoke_out_<provider>.png untuk dinilai manual (logo terbaca? desain berubah?).
Catatan: 1 panggilan huggingface memakai kuota GPU harian akun HF (akun gratis: beberapa gambar/hari)."""
import argparse, asyncio, io
from PIL import Image
from app.config import get_settings
from app.main import build_generator
from app.prompts import build_prompt, layout_for


def prep(path):
    img = Image.open(path).convert("RGB"); img.thumbnail((2048, 2048))
    b = io.BytesIO(); img.save(b, "JPEG", quality=92); return b.getvalue()


async def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("photo"); ap.add_argument("name"); ap.add_argument("closeups", nargs="*")
    ap.add_argument("--provider", choices=["huggingface", "cloudflare"])
    a = ap.parse_args()
    s = get_settings()
    provider = a.provider or s.default_provider
    images = [prep(p) for p in [a.photo, *a.closeups]]
    prompt = build_prompt(product_name=a.name, garment_type="short-sleeve work shirt",
                          layout=layout_for(provider, len(images)))
    out = await build_generator(provider, s).generate(prompt, images)
    fn = f"smoke_out_{provider}.png"
    open(fn, "wb").write(out); print(f"OK ({provider}, {s.model_for(provider)}) -> {fn}")


if __name__ == "__main__":
    asyncio.run(main())
