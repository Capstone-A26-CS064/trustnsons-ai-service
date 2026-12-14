"""Ringkasan penjualan harian dengan Gemini (API proprietary, free tier teks).

Pembagian kerja:
- Angka (omzet, jumlah order, produk terlaris, jam ramai, perbandingan) DIHITUNG di Python.
  LLM tidak diminta berhitung, supaya tidak ada angka karangan.
- Gemini hanya menulis narasi: judul, ringkasan, sorotan, dan saran, dengan prompt
  terstruktur (instruksi + contoh few-shot) agar gaya bahasanya konsisten dengan usaha.
- Bila Gemini gagal (kuota gratis habis, lambat, key salah), endpoint tetap mengembalikan
  angka + ringkasan dari template, dengan ai_generated=false dan pesan yang jelas.
"""
import json
from collections import defaultdict
from datetime import date as Date

from pydantic import BaseModel, ConfigDict, Field, field_validator

SUMMARY_PROMPT_VERSION = "s1"
MAX_TRANSACTIONS = 5000


# ---------- skema request/response ----------
class SaleItem(BaseModel):
    order_id: str | None = Field(None, max_length=64, description="Sama untuk item dalam satu order")
    time: str | None = Field(None, description="Jam transaksi HH:MM (opsional)")
    product: str = Field(..., min_length=1, max_length=100)
    variant: str | None = Field(None, max_length=60, description="Mis. ukuran/warna")
    qty: int = Field(..., ge=1, le=10_000)
    unit_price: int = Field(..., ge=0, le=1_000_000_000, description="Harga satuan dalam Rupiah")
    channel: str | None = Field(None, max_length=40, description="Mis. offline, website, shopee")

    @field_validator("time")
    @classmethod
    def _check_time(cls, v: str | None) -> str | None:
        if v is None:
            return v
        parts = v.split(":")
        if len(parts) < 2 or not (parts[0].isdigit() and parts[1][:2].isdigit()):
            raise ValueError("format jam harus HH:MM")
        h, m = int(parts[0]), int(parts[1][:2])
        if not (0 <= h <= 23 and 0 <= m <= 59):
            raise ValueError("jam di luar rentang 00:00-23:59")
        return f"{h:02d}:{m:02d}"


class PreviousDay(BaseModel):
    revenue: int = Field(..., ge=0)
    orders: int = Field(..., ge=0)


class SalesSummaryRequest(BaseModel):
    # contoh yang VALID untuk tombol "Try it out" di /docs
    model_config = ConfigDict(json_schema_extra={"examples": [{
        "date": "2026-12-13",
        "business_name": "Trust & Sons",
        "transactions": [
            {"order_id": "A1", "time": "10:15", "product": "TNS Heritage", "variant": "L",
             "qty": 2, "unit_price": 350000, "channel": "website"},
            {"order_id": "A1", "time": "10:15", "product": "TNS Forthis", "variant": "M",
             "qty": 1, "unit_price": 420000, "channel": "website"},
            {"order_id": "A2", "time": "19:40", "product": "TNS Essence White",
             "qty": 1, "unit_price": 350000, "channel": "offline"},
        ],
        "previous_day": {"revenue": 1200000, "orders": 2},
    }]})

    date: Date | None = Field(None, description="Tanggal penjualan. Kosong = hari ini (jam server)")
    business_name: str = Field("Trust & Sons", min_length=1, max_length=80)
    transactions: list[SaleItem] = Field(..., max_length=MAX_TRANSACTIONS)
    previous_day: PreviousDay | None = Field(None, description="Opsional, untuk perbandingan")


class ProductStat(BaseModel):
    product: str
    qty: int
    revenue: int
    share_pct: float


class SalesStats(BaseModel):
    revenue: int
    orders: int
    items_sold: int
    avg_order_value: int
    top_products: list[ProductStat]
    by_channel: dict[str, int]
    peak_hour: str | None
    revenue_change_pct: float | None
    orders_change_pct: float | None


class SalesSummaryResponse(BaseModel):
    date: Date
    ai_generated: bool
    model: str | None
    prompt_version: str
    headline: str
    summary: str
    highlights: list[str]
    recommendations: list[str]
    stats: SalesStats
    note: str | None = None  # alasan bila ringkasan dibuat tanpa AI


# ---------- perhitungan (deterministik) ----------
def rupiah(n: int) -> str:
    return "Rp" + f"{n:,}".replace(",", ".")


def _pct_change(now: int, before: int) -> float | None:
    if before <= 0:
        return None
    return round((now - before) * 100 / before, 1)


def compute_stats(req: SalesSummaryRequest) -> SalesStats:
    txs = req.transactions
    revenue = sum(t.qty * t.unit_price for t in txs)
    items = sum(t.qty for t in txs)
    order_ids = {t.order_id for t in txs if t.order_id}
    # item tanpa order_id dihitung sebagai order sendiri-sendiri
    orders = len(order_ids) + sum(1 for t in txs if not t.order_id)

    per_product: dict[str, list[int]] = defaultdict(lambda: [0, 0])
    per_channel: dict[str, int] = defaultdict(int)
    per_hour: dict[str, int] = defaultdict(int)
    for t in txs:
        per_product[t.product][0] += t.qty
        per_product[t.product][1] += t.qty * t.unit_price
        per_channel[t.channel or "tidak disebut"] += t.qty * t.unit_price
        if t.time:
            per_hour[t.time[:2] + ":00"] += t.qty * t.unit_price

    top = sorted(per_product.items(), key=lambda kv: (-kv[1][1], -kv[1][0], kv[0]))[:5]
    prev = req.previous_day
    return SalesStats(
        revenue=revenue,
        orders=orders,
        items_sold=items,
        avg_order_value=round(revenue / orders) if orders else 0,
        top_products=[
            ProductStat(
                product=p, qty=q, revenue=r, share_pct=round(r * 100 / revenue, 1) if revenue else 0.0
            )
            for p, (q, r) in top
        ],
        by_channel=dict(sorted(per_channel.items(), key=lambda kv: -kv[1])),
        peak_hour=max(per_hour.items(), key=lambda kv: kv[1])[0] if per_hour else None,
        revenue_change_pct=_pct_change(revenue, prev.revenue) if prev else None,
        orders_change_pct=_pct_change(orders, prev.orders) if prev else None,
    )


def facts_for_prompt(req: SalesSummaryRequest, day: Date, s: SalesStats) -> dict:
    """Fakta yang boleh dipakai model, dengan angka SUDAH diformat (model tidak berhitung)."""
    facts = {
        "usaha": req.business_name,
        "tanggal": day.isoformat(),
        "omzet": rupiah(s.revenue),
        "jumlah_order": s.orders,
        "barang_terjual": s.items_sold,
        "rata_rata_per_order": rupiah(s.avg_order_value),
        "produk_terlaris": [
            {"produk": p.product, "terjual": p.qty, "omzet": rupiah(p.revenue), "porsi": f"{p.share_pct}%"}
            for p in s.top_products
        ],
        "omzet_per_kanal": {k: rupiah(v) for k, v in s.by_channel.items()},
    }
    if s.peak_hour:
        facts["jam_paling_ramai"] = s.peak_hour
    if s.revenue_change_pct is not None:
        facts["perubahan_omzet_vs_kemarin"] = f"{s.revenue_change_pct:+}%"
    if s.orders_change_pct is not None:
        facts["perubahan_order_vs_kemarin"] = f"{s.orders_change_pct:+}%"
    return facts


# ---------- prompt terstruktur (instruksi + few-shot) ----------
OUTPUT_SCHEMA = {
    "type": "object",
    "properties": {
        "headline": {"type": "string"},
        "summary": {"type": "string"},
        "highlights": {"type": "array", "items": {"type": "string"}},
        "recommendations": {"type": "array", "items": {"type": "string"}},
    },
    "required": ["headline", "summary", "highlights", "recommendations"],
}

_EXAMPLE_FACTS = {
    "usaha": "Trust & Sons",
    "tanggal": "2026-12-01",
    "omzet": "Rp4.200.000",
    "jumlah_order": 9,
    "barang_terjual": 12,
    "rata_rata_per_order": "Rp466.667",
    "produk_terlaris": [
        {"produk": "TNS Heritage", "terjual": 5, "omzet": "Rp1.750.000", "porsi": "41.7%"},
        {"produk": "TNS Essence White", "terjual": 4, "omzet": "Rp1.400.000", "porsi": "33.3%"},
    ],
    "omzet_per_kanal": {"website": "Rp2.800.000", "offline": "Rp1.400.000"},
    "jam_paling_ramai": "19:00",
    "perubahan_omzet_vs_kemarin": "+16.7%",
}
_EXAMPLE_OUTPUT = {
    "headline": "Omzet Rp4.200.000, naik 16.7% dari kemarin",
    "summary": (
        "Hari ini Trust & Sons mencatat 9 order dengan 12 barang terjual dan omzet Rp4.200.000. "
        "TNS Heritage jadi bintang hari ini dengan porsi 41.7% dari omzet, dan pembeli paling "
        "ramai datang sekitar pukul 19:00."
    ),
    "highlights": [
        "TNS Heritage terlaris: 5 pcs, Rp1.750.000",
        "Website menyumbang Rp2.800.000, lebih besar dari toko offline",
        "Rata-rata belanja Rp466.667 per order",
    ],
    "recommendations": [
        "Pastikan stok TNS Heritage aman untuk besok karena permintaannya paling tinggi.",
        "Jadwalkan unggahan promo menjelang pukul 19:00, saat pembeli paling aktif.",
    ],
}

PROMPT_TEMPLATE = """\
Kamu adalah asisten laporan penjualan untuk usaha fashion lokal {usaha}.
Tugasmu: menulis ringkasan penjualan harian untuk pemilik usaha, dalam Bahasa Indonesia yang \
ramah, ringkas, dan percaya diri, seperti rekan kerja yang melapor ke pemilik toko.

Aturan:
1. Gunakan HANYA angka dan nama yang ada di FAKTA. Jangan menghitung ulang, membulatkan, \
atau menambah angka baru. Tulis Rupiah persis seperti di FAKTA.
2. headline: satu kalimat pendek (maks. 12 kata) berisi angka terpenting.
3. summary: 2-3 kalimat.
4. highlights: 2-4 poin singkat.
5. recommendations: 1-3 saran praktis yang bisa dilakukan besok, berdasarkan FAKTA.
6. Bila ada perbandingan dengan kemarin, sebutkan naik/turunnya dengan jujur dan tenang.
7. Balas hanya dengan JSON berkunci: headline, summary, highlights, recommendations.

CONTOH
FAKTA:
{example_facts}
JAWABAN:
{example_output}

SEKARANG
FAKTA:
{facts}
JAWABAN:
"""


def build_summary_prompt(facts: dict) -> str:
    return PROMPT_TEMPLATE.format(
        usaha=facts["usaha"],
        example_facts=json.dumps(_EXAMPLE_FACTS, ensure_ascii=False, indent=1),
        example_output=json.dumps(_EXAMPLE_OUTPUT, ensure_ascii=False, indent=1),
        facts=json.dumps(facts, ensure_ascii=False, indent=1),
    )


def parse_model_json(text: str) -> dict:
    """Ambil JSON dari jawaban model (tahan terhadap ```json ... ``` dan teks tambahan)."""
    start, end = text.find("{"), text.rfind("}")
    if start < 0 or end <= start:
        raise ValueError("jawaban model bukan JSON")
    data = json.loads(text[start : end + 1])
    out = {
        "headline": str(data.get("headline", "")).strip(),
        "summary": str(data.get("summary", "")).strip(),
        "highlights": [str(x).strip() for x in data.get("highlights") or [] if str(x).strip()][:4],
        "recommendations": [str(x).strip() for x in data.get("recommendations") or [] if str(x).strip()][:3],
    }
    if not out["headline"] or not out["summary"]:
        raise ValueError("jawaban model tidak lengkap")
    return out


# ---------- ringkasan cadangan tanpa AI ----------
def template_summary(req: SalesSummaryRequest, s: SalesStats) -> dict:
    if not req.transactions:
        return {
            "headline": "Belum ada penjualan tercatat hari ini",
            "summary": f"Belum ada transaksi {req.business_name} yang tercatat untuk tanggal ini.",
            "highlights": [],
            "recommendations": ["Cek kembali apakah transaksi hari ini sudah tercatat di sistem."],
        }
    headline = f"Omzet {rupiah(s.revenue)} dari {s.orders} order"
    if s.revenue_change_pct is not None:
        arah = "naik" if s.revenue_change_pct >= 0 else "turun"
        headline += f", {arah} {abs(s.revenue_change_pct)}% dari kemarin"
    summary = (
        f"Hari ini {req.business_name} mencatat {s.orders} order dengan {s.items_sold} barang terjual "
        f"dan omzet {rupiah(s.revenue)} (rata-rata {rupiah(s.avg_order_value)} per order)."
    )
    highlights = []
    if s.top_products:
        t = s.top_products[0]
        highlights.append(f"{t.product} terlaris: {t.qty} pcs, {rupiah(t.revenue)} ({t.share_pct}%)")
    if s.by_channel:
        k, v = next(iter(s.by_channel.items()))
        highlights.append(f"Kanal terbesar: {k} ({rupiah(v)})")
    if s.peak_hour:
        highlights.append(f"Jam paling ramai: sekitar pukul {s.peak_hour}")
    return {"headline": headline, "summary": summary, "highlights": highlights, "recommendations": []}
