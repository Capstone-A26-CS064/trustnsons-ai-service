"""Uji nyata ke penyedia gambar (memakai kuota/kredit).
Pemakaian:
  python smoke_test.py foto_produk.png "TNS Legacy #Navy" [closeup_logo.png ...]
      [--provider huggingface|cloudflare] [--view front|back] [--garment "..."] [--seed 42]
Hasil disimpan ke smoke_out_<provider>.png (sudah dipascaproses seperti di API) untuk dinilai
manual: logo terbaca? desain berubah? mirip foto katalog?
Catatan: 1 panggilan huggingface memakai kuota GPU harian akun HF (akun gratis: beberapa gambar/hari)."""
import argparse, asyncio, io
from PIL import Image
from app.config import get_settings
from app.main import build_generator
from app.cutout import normalize_transparent
from app.postprocess import normalize_catalog, to_rgb_white
from app.prompts import build_prompt, layout_for


def prep(path):
    img = to_rgb_white(Image.open(path)); img.thumbnail((2048, 2048))
    b = io.BytesIO(); img.save(b, "JPEG", quality=92); return b.getvalue()


async def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("photo"); ap.add_argument("name"); ap.add_argument("closeups", nargs="*")
    ap.add_argument("--provider", choices=["huggingface", "cloudflare"])
    ap.add_argument("--view", choices=["front", "back"], default="front")
    ap.add_argument("--garment", default="short-sleeve work shirt")
    ap.add_argument("--seed", type=int, help="kosong = HF_SEED dari .env (-1 = acak)")
    a = ap.parse_args()
    s = get_settings()
    provider = a.provider or s.default_provider
    images = [prep(p) for p in [a.photo, *a.closeups]]
    layout = layout_for(provider, len(images), s.hf_use_sheet)
    if layout == "single":
        images = images[:1]  # close-up tidak dikirim (sama seperti API)
    prompt = build_prompt(product_name=a.name, garment_type=a.garment, view=a.view,
                          layout=layout)
    seed = a.seed if a.seed is not None else (None if s.hf_seed < 0 else s.hf_seed)
    gen = build_generator(provider, s)
    out = Image.open(io.BytesIO(await gen.generate(prompt, images, seed=seed)))
    out = out.convert("RGB")
    if s.catalog_transparent:
        out = normalize_transparent(out, s.catalog_fill_w, s.catalog_fill_h, s.catalog_output_px)
    elif s.catalog_postprocess:
        out = normalize_catalog(out, s.catalog_fill_w, s.catalog_fill_h, s.catalog_output_px)
    fn = f"smoke_out_{provider}.png"
    out.save(fn, "PNG")
    print(f"OK ({provider}, {s.model_for(provider)}, seed={gen.last_seed}) -> {fn}")


if __name__ == "__main__":
    asyncio.run(main())
