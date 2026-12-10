"""Rapikan hasil model agar seragam dengan foto katalog Trust & Sons.

Ciri katalog yang ditiru (TNS_*_front/back.png):
- latar putih murni #FFFFFF, tanpa bayangan/lantai;
- persegi 1:1, baju di tengah;
- baju hampir memenuhi lebar frame (~94%), tinggi maksimal ~90%.

Langkah ini deterministik (tanpa AI), jadi tidak memakai kuota dan berlaku untuk semua penyedia.
"""
from PIL import Image, ImageChops, ImageFilter

WHITE = (255, 255, 255)
SNAP_TOL = 12      # piksel yang semua kanalnya >= 243 dianggap latar -> putih murni
OBJECT_TOL = 24    # selisih dari putih di atas ini dianggap bagian baju
MIN_AREA = 0.15    # bbox lebih kecil dari ini = deteksi gagal (mis. baju putih di latar putih)
MAX_UPSCALE = 1.6  # jangan membesarkan berlebihan (gambar jadi lembek)


SHADOW_GAP = 3    # baris kosong minimal antara baju dan bayangan "melayang" di bawahnya


def to_rgb_white(img: Image.Image) -> Image.Image:
    """RGB dengan area transparan menjadi PUTIH (convert("RGB") biasa membuatnya hitam)."""
    if img.mode in ("RGBA", "LA") or (img.mode == "P" and "transparency" in img.info):
        rgba = img.convert("RGBA")
        bg = Image.new("RGBA", rgba.size, WHITE + (255,))
        return Image.alpha_composite(bg, rgba).convert("RGB")
    return img.convert("RGB")


def _row_runs(mask: Image.Image) -> list[list[int]]:
    """Blok baris yang berisi piksel mask; celah < SHADOW_GAP baris digabung."""
    w, h = mask.size
    runs, start = [], None
    for y in range(h + 1):
        on = y < h and mask.crop((0, y, w, y + 1)).getbbox() is not None
        if on and start is None:
            start = y
        elif not on and start is not None:
            if runs and start - runs[-1][1] < SHADOW_GAP:
                runs[-1][1] = y
            else:
                runs.append([start, y])
            start = None
    return runs


def _drop_floating_shadow(img: Image.Image, diff: Image.Image, obj: Image.Image):
    """Buang bayangan elips di bawah baju; kembalikan bbox baju saja.

    Bayangan selalu lebih pucat dari kain gelap, jadi baris dipindai dengan ambang
    setengah kepekatan median baju. Untuk baju terang (krem/putih) ambangnya rendah
    sehingga bayangan tidak terpisah dan dibiarkan (aman: tidak ada yang terhapus)."""
    bbox = obj.getbbox()
    if not bbox:
        return None
    hist = diff.histogram(mask=obj)
    total, acc, median = sum(hist), 0, 0
    for v, n in enumerate(hist):
        acc += n
        if acc * 2 >= total:
            median = v
            break
    strong_t = max(OBJECT_TOL, median // 2)
    if strong_t <= OBJECT_TOL:
        return bbox
    strong = diff.point(lambda v: 255 if v > strong_t else 0).filter(ImageFilter.MedianFilter(5))
    runs = _row_runs(strong)
    if len(runs) < 2:
        return bbox
    main = max(runs, key=lambda r: r[1] - r[0])
    below = [r for r in runs if r[0] >= main[1]]
    w, h = img.size
    # bayangan: tidak pernah sepekat kain (maks < 85% median) -> putihkan semua di bawah baju
    if below and all(diff.crop((0, r[0], w, r[1])).getextrema()[1] < median * 0.85 for r in below):
        cut = main[1] + SHADOW_GAP
        img.paste(WHITE, (0, cut, w, h))
        box = obj.crop((0, 0, w, cut)).getbbox()
        return box or bbox
    return bbox


def _max_diff_from_white(img: Image.Image) -> Image.Image:
    r, g, b = ImageChops.difference(img, Image.new("RGB", img.size, WHITE)).split()
    return ImageChops.lighter(ImageChops.lighter(r, g), b)


def normalize_catalog(
    img: Image.Image, fill_w: float = 0.94, fill_h: float = 0.90, size: int | None = None
) -> Image.Image:
    img = to_rgb_white(img)
    diff = _max_diff_from_white(img)

    # 1) latar hampir putih -> putih murni
    snap = diff.point(lambda v: 255 if v <= SNAP_TOL else 0)
    img = img.copy()
    img.paste(WHITE, mask=snap)

    side = size or max(img.size)
    # 2) cari batas baju; median filter membuang bintik/noise kecil
    obj = diff.point(lambda v: 255 if v > OBJECT_TOL else 0).filter(ImageFilter.MedianFilter(5))
    bbox = _drop_floating_shadow(img, diff, obj)
    w, h = img.size
    if not bbox or (bbox[2] - bbox[0]) * (bbox[3] - bbox[1]) < MIN_AREA * w * h:
        # deteksi tidak meyakinkan: cukup jadikan persegi tanpa mengubah skala
        canvas = Image.new("RGB", (max(w, h),) * 2, WHITE)
        canvas.paste(img, ((canvas.width - w) // 2, (canvas.height - h) // 2))
        return canvas.resize((side, side), Image.LANCZOS) if canvas.width != side else canvas

    # 3) potong, skala ke target, tempel di tengah kanvas persegi putih
    crop = img.crop(bbox)
    cw, ch = crop.size
    scale = min(fill_w * side / cw, fill_h * side / ch, MAX_UPSCALE * side / max(w, h))
    new = (max(1, round(cw * scale)), max(1, round(ch * scale)))
    crop = crop.resize(new, Image.LANCZOS)
    canvas = Image.new("RGB", (side, side), WHITE)
    canvas.paste(crop, ((side - new[0]) // 2, (side - new[1]) // 2))
    return canvas
