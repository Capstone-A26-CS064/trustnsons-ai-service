# Trust & Sons – AI Service (FastAPI)

Layanan AI terpisah untuk capstone **A26-CS064**. Semua endpoint `/v1/*` **hanya dipanggil oleh backend Express** (`trustnsons-backend`) dengan token layanan. Frontend dan pengguna tidak pernah memanggilnya langsung.

| Fitur                      | Endpoint                       | Teknologi                                                                       |
| -------------------------- | ------------------------------ | ------------------------------------------------------------------------------- |
| Rekomendasi ukuran S–XL    | `POST /v1/size-recommendation` | Model ML scikit-learn (Logistic Regression) dari data tim Data Science          |
| Mockup foto katalog        | `POST /v1/mockups`             | Generative AI: Qwen-Image-Edit-2509 (HF Space) / flux-2-klein-4b (Cloudflare)   |
| Ringkasan penjualan harian | `POST /v1/sales-summary`       | Generative AI: Gemini API - gemini-3.5-flash-lite (proprietary, free tier teks) |

Detail pelatihan dan evaluasi model ukuran: [`docs/model-rekomendasi-ukuran.md`](docs/model-rekomendasi-ukuran.md).

---

## Demo layanan

- Dokumentasi API (Swagger): https://yakhansa--trustnsons-ai.us-east.modal.run/docs
- Health check: https://yakhansa--trustnsons-ai.us-east.modal.run/health

Semua endpoint `/v1/*` butuh token layanan (`X-API-Key`) dan hanya dipanggil oleh backend. Request pertama bisa lambat karena cold start.

---

## Arsitektur antar-repo

```
trustnsons-frontend ──(Axios)──► trustnsons-backend (Express)  ──► PostgreSQL (produk, ai_logs)
                                    │ cek JWT admin (untuk mockup)
                                    │ header X-API-Key: <token layanan>
                                    ▼
                          trustnsons-ai-service (repo ini, URL publik sendiri)
                            ├─ POST /v1/size-recommendation → models/*.joblib
                            ├─ POST /v1/mockups             → HF Space / Cloudflare
                            ├─ POST /v1/sales-summary       → Gemini API
                            ├─ GET  /v1/providers
                            ├─ GET  /files/{id}.png          (gambar hasil mockup)
                            └─ GET  /health                  (tanpa token)

trustnsons-data-science ── dataset_ukuran_tns.csv ──► notebooks/ (repo ini) ──► models/*.joblib
```

Ketiga repo **tidak saling meng-import kode**. Hubungannya hanya lewat HTTP. Yang dibagi antar-repo hanya dua nilai di `.env`:

| Repo AI (`.env`)      | Repo backend (`.env`) | Isi                                 |
| --------------------- | --------------------- | ----------------------------------- |
| `ADMIN_SERVICE_TOKEN` | `FASTAPI_AI_API_KEY`  | **Nilai sama**, string acak panjang |
| `PUBLIC_BASE_URL`     | `FASTAPI_AI_URL`      | URL publik layanan AI               |

---

## Keamanan: "hanya bisa dipanggil admin"

1. **Layanan AI** menolak semua permintaan `/v1/*` tanpa token layanan (401). Token diterima lewat `X-API-Key: <token>` atau `Authorization: Bearer <token>`. Hanya backend yang menyimpan token ini.
2. **Backend Express** menentukan siapa yang boleh memakai fitur:
   - Mockup: hanya admin yang login (JWT, `verifyAdminToken`).
   - Rekomendasi ukuran: pembeli di halaman produk, tanpa login, tetapi tetap lewat backend.

Buat token dengan:

```
python -c "import secrets; print(secrets.token_hex(32))"
```

---

## Endpoint

Dokumentasi interaktif (Swagger) ada di **`/docs`**. Klik **Authorize** dan isi token di `X-API-Key` atau `HTTPBearer`.

### `POST /v1/size-recommendation`

Dua metode, dipilih otomatis dari field yang diisi:

| Metode                             | Field                                                                                                        | Model                                                        |
| ---------------------------------- | ------------------------------------------------------------------------------------------------------------ | ------------------------------------------------------------ |
| `ukuran_baju` (disarankan advisor) | `lebar_dada_cm` (35–75) + `panjang_baju_cm` (50–90); opsional `tinggi_cm` + `berat_kg` sebagai data tambahan | `garment_model.joblib` (+ `size_model.joblib` sebagai prior) |
| `ukuran_badan`                     | `tinggi_cm` (140–210) + `berat_kg` (35–150)                                                                  | `size_model.joblib`                                          |

`fit_preference`: `slim` / `regular` (default) / `loose`.

```
// request
{"lebar_dada_cm": 55, "panjang_baju_cm": 67, "tinggi_cm": 170, "berat_kg": 65, "fit_preference": "regular"}

// respons
{
  "tersedia": true,
  "mode": "dua_ukuran",
  "metode": "ukuran_baju",
  "ukuran_utama": "L",
  "keyakinan": 0.5758,
  "ukuran_kedua": "M",
  "rentang_ukuran": ["M", "L"],
  "keyakinan_rentang": 0.992,
  "fit_preference": "regular",
  "sumber": "garmen+tinggi_berat",
  "pesan": "Ukuran kemeja berada di antara M dan L.",
  "size_chart": [
    {"ukuran": "M", "lebar_dada_cm": 54, "panjang_cm": 66},
    {"ukuran": "L", "lebar_dada_cm": 56, "panjang_cm": 68}
  ]
}
```

- `mode`: `satu_ukuran` (model yakin), `dua_ukuran` (ragu, tampilkan `rentang_ukuran`), `tidak_tersedia` (perkiraan di atas XL, `tersedia: false`).
- Logika di `app/size_recommender.py` adalah salinan fungsi `recommend_size` dari kedua notebook. Hasilnya sudah dicocokkan dengan contoh di notebook (mis. 170 cm / 65 kg → XL 0,4393, rentang L–XL 0,8386).

### `POST /v1/mockups` (multipart/form-data)

Field: `photos` (1–3 file), `product_name` (wajib), `garment_type`, `color`, `view` (`front`/`back`), `extra_notes`, `provider` (`huggingface`/`cloudflare`), `force`, `seed`. Respons: `id`, `status: "pending_review"`, `image_url`, `cached`, `provider`, `model`, `prompt_version`, `seed`, `transparent`.

**Hasil berupa PNG transparan (RGBA).** Model gambar membuat produk di latar putih, lalu `app/cutout.py` menghapus latar dengan rembg (`isnet-general-use`), mengisi lubang siluet, membuang sisa halo putih, dan memusatkan produk di kanvas 1024×1024 tanpa bayangan. `transparent: true` menandakan hasil transparan. Bila pemotongan gagal, layanan turun ke latar putih (`transparent: false`) dan mencatat error di log. Matikan dengan `CATALOG_TRANSPARENT=false`. Bisa memakan waktu **sampai ±5 menit** (antre GPU gratis).

### `POST /v1/sales-summary`

Backend mengirim transaksi hari itu (diambil dari tabel `orders` + `order_items`). Semua angka (omzet, jumlah order, produk terlaris, jam ramai, perubahan dibanding kemarin) **dihitung di Python**. Gemini hanya menulis narasinya dengan prompt terstruktur (aturan + contoh few-shot). Kalau Gemini gagal (kuota, timeout, key salah), respons tetap 200 dengan ringkasan template, `ai_generated: false`, dan alasannya di `note`.

```
// request
{"date": "2026-12-14", "transactions": [
  {"order_id": "TNS-001", "time": "10:15", "product": "TNS Heritage", "variant": "L / Hitam", "qty": 2, "unit_price": 185000, "channel": "Website"}
], "previous_day": {"revenue": 370000, "orders": 1}}
```

Respons: `headline`, `summary`, `highlights`, `recommendations`, `stats`, `ai_generated`, `model`, `note`. Butuh `GEMINI_API_KEY` (gratis dari Google AI Studio) di `.env`.

### Error

Semua error berbentuk `{"detail": "pesan dalam Bahasa Indonesia"}`. Khusus 422, ada tambahan `errors` (rincian per field).

| Kode            | Arti                                                                    |
| --------------- | ----------------------------------------------------------------------- |
| 401             | Token layanan salah / tidak dikirim                                     |
| 413 / 415       | Foto terlalu besar / bukan JPG-PNG-WEBP                                 |
| 422             | Input tidak valid (di luar rentang, pasangan field tidak lengkap, dll.) |
| 429             | Batas harian aplikasi atau kuota GPU gratis habis                       |
| 502 / 503 / 504 | Penyedia gambar bermasalah / model ukuran gagal dimuat / terlalu lama   |

---

## Menjalankan lokal

Butuh Python 3.14 (sesuai `.python-version`).

Windows (PowerShell):

```
py -3.14 -m venv venv
venv\Scripts\activate
pip install -r requirements.txt
copy .env.example .env      # isi ADMIN_SERVICE_TOKEN, HF_TOKEN, GEMINI_API_KEY, dll.
uvicorn app.main:app --reload --port 8000
```

macOS / Linux:

```
python3.14 -m venv venv
source venv/bin/activate
pip install -r requirements.txt
cp .env.example .env
uvicorn app.main:app --reload --port 8000
```

Lalu buka `http://localhost:8000/health`. `size_model.loaded` harus `true`.

> **scikit-learn dikunci di 1.7.2**, versi yang dipakai saat model diekspor. Versi lain memunculkan `InconsistentVersionWarning` dan hasilnya berisiko berbeda. Kalau notebook dijalankan ulang dengan versi lain, ubah angka di `requirements.txt`. Versi ini tersedia untuk Python 3.14 (Windows, Linux, macOS). Versi Python proyek dikunci di `.python-version`.

Uji backend + AI bersamaan secara lokal: jalankan layanan ini di port 8000, lalu di `.env` backend isi `FASTAPI_AI_URL=http://127.0.0.1:8000` dan `FASTAPI_AI_API_KEY=<token yang sama>`.

### Tautan Model ML

Keempat artefak model (`.joblib`) sudah tersedia langsung di folder `models/` repositori ini dan juga dicadangkan di Google Drive untuk kebutuhan pengumpulan:

- **Folder Google Drive Model ML:** https://drive.google.com/drive/folders/1irenxwJEmiOsVljrKgg7Z47KKKMo8BVu?usp=sharing
- **Isi file:** `garment_model.joblib`, `garment_meta.joblib`, `size_model.joblib`, `size_meta.joblib` (diekspor dengan `scikit-learn 1.7.2`).
- **Cara pakai:** Unduh keempat file tersebut lalu letakkan di folder `models/` pada root repositori sebelum menjalankan server FastAPI.
---

## Deploy (Modal, tanpa Docker)

Layanan ini berjalan di [Modal](https://modal.com) lewat `modal_app.py`. Image Modal memakai **Python 3.12** (punya wheel untuk semua paket, termasuk scikit-learn 1.7.2), sedangkan pengembangan lokal memakai versi di `.python-version`.

1. `pip install modal` lalu `modal setup` (login sekali).
2. Di dashboard Modal buat **Secret** bernama `trustnsons-ai` (Secrets → Create → Custom) berisi isi `.env` (lihat `.env.example`), minimal: `ADMIN_SERVICE_TOKEN`, `HF_TOKEN`, `GEMINI_API_KEY`, `CLOUDFLARE_ACCOUNT_ID`, `CLOUDFLARE_API_TOKEN`, `PUBLIC_BASE_URL`. Variabel lain boleh dibiarkan default.
3. `modal deploy modal_app.py`. URL hasil deploy berbentuk `https://<workspace>--trustnsons-ai.<region>.modal.run`.
4. Isi `PUBLIC_BASE_URL` di Secret dengan URL itu (tanpa `/` di akhir), mis. `https://yakhansa--trustnsons-ai.us-east.modal.run`, lalu deploy ulang.
5. Uji `https://<url>/health` dan `https://<url>/docs`.
6. Di backend isi `FASTAPI_AI_URL=https://<url>` dan `FASTAPI_AI_API_KEY=<token yang sama>`.

Catatan:

- Container **tidur** 2 menit setelah request terakhir (`scaledown_window=120`), jadi request pertama setelah itu bisa lambat (cold start).
- Foto mockup disimpan di **Modal Volume** `trustnsons-storage` (`/data/storage`), sehingga tetap ada setelah container mati. Isi Volume di-commit otomatis tiap 15 detik oleh `modal_app.py`. Gambar yang disetujui admin tetap disalin backend ke database lewat `POST /api/v1/ai/mockups/:id/apply`.
- Container memakai memori 3 GB karena rembg (onnxruntime) memakai sekitar 1,3 GB saat memotong latar. Model penghapus latar diunduh saat build image, bukan saat cold start.
- Batas harian penyedia gambar dihitung di memori dan di-reset saat container restart. Perlakukan sebagai pengaman, bukan angka resmi.
- `max_containers=1` supaya hitungan batas harian dan file tidak tercecer di beberapa container.
- Pantau kredit di menu **Usage** Modal.

---

## Pengujian

```
pip install -r requirements.txt
pytest tests/test_mockup_transparent.py   # uji hasil mockup transparan (generator tiruan, tanpa kuota)
python smoke_test.py foto_produk.png "TNS Heritage"   # uji nyata mockup (memakai kuota)
```

Saat pertama kali dijalankan, rembg mengunduh model penghapus latar (±180 MB), jadi butuh internet dan prosesnya agak lama.

---

## Struktur

```
app/
├── main.py               # endpoint, autentikasi token layanan, validasi, error handler
├── size_recommender.py   # rekomendasi ukuran (salinan logika notebook) + pemuatan model
├── sales.py              # hitung statistik penjualan + susun prompt ringkasan
├── gemini_client.py      # panggil Gemini API untuk narasi ringkasan
├── config.py             # konfigurasi dari .env
├── errors.py             # kelas error layanan
├── huggingface_client.py # mockup via HF Space
├── cloudflare_client.py  # mockup via Cloudflare Workers AI
├── prompts.py            # prompt mockup
├── cutout.py             # hapus latar (rembg) -> PNG transparan
└── postprocess.py        # pascaproses latar putih (cadangan)
models/                   # size_model, garment_model (+ *_meta) .joblib
notebooks/                # pipeline_rekomendasi_ukuran.ipynb, pipeline_ukuran_garmen.ipynb
data/                     # dataset_ukuran_tns.csv (dari repo data science), ukuran_garmen_referensi.csv
docs/                     # dokumentasi model ukuran
tests/                    # test_mockup_transparent.py + fixture gambar
modal_app.py              # konfigurasi deploy Modal
.python-version, requirements.txt, .env.example, smoke_test.py
```
