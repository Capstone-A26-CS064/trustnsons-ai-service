# Trust & Sons AI Service

Layanan AI untuk capstone Asah 2026 (tim A26-CS064) bersama UMKM **Trust & Sons** (brand fashion, produk limited per batch). Layanan ini dipanggil oleh backend utama dan berisi dua fitur AI.

## Fitur
| Fitur | Keterangan | Dokumentasi |
|---|---|---|
| Rekomendasi ukuran (S/M/L/XL) | Input utama lebar dada dan panjang baju dari kemeja yang nyaman dipakai pelanggan; tinggi dan berat badan sebagai data tambahan. Keluaran: satu atau dua ukuran, tingkat keyakinan, atau "ukuran tidak tersedia". | [docs/model-rekomendasi-ukuran.md](docs/model-rekomendasi-ukuran.md) |
| Pembuat mockup produk (Generative AI) | Khusus admin; menghasilkan mockup produk dari foto produk. | [Diisi Triya] |

## Struktur folder
| Folder / file | Isi |
|---|---|
| `app/` | Kode layanan FastAPI |
| `notebooks/` | Notebook pelatihan model ukuran (`pipeline_ukuran_garmen.ipynb`, `pipeline_rekomendasi_ukuran.ipynb`) |
| `models/` | Artefak model (`garment_model.joblib`, `garment_meta.joblib`, `size_model.joblib`, `size_meta.joblib`, `size_preprocessor.joblib`) |
| `data/` | Dataset ukuran (`dataset_ukuran_tns.csv`) dan data referensi size chart merek lain (`ukuran_garmen_referensi.csv`) |
| `docs/` | Dokumentasi model |
| `.env.example` | Contoh variabel lingkungan (jangan commit `.env` atau API key) |
| `smoke_test.py` | Uji cepat layanan |

## Sumber data
- Dataset publik Kaggle `tourist55/clothessizeprediction`, dibersihkan oleh anggota tim Data Science (Putu).
- Size chart Fortis Waffle Shirt (Trust & Sons).
- Size chart ukuran pakaian dari 8 sumber publik (tautan di `data/ukuran_garmen_referensi.csv`).

Detail sumber, metode, hasil, dan keterbatasan ada di [docs/model-rekomendasi-ukuran.md](docs/model-rekomendasi-ukuran.md).

## Library
Python, FastAPI, scikit-learn, pandas, numpy, scipy, joblib. Versi dikunci di `requirements.txt` [(scikit-learn 1.7.2 saat model diekspor)].

## Menjalankan layanan
[Diisi Triya: instalasi dependensi, pengaturan `.env`, perintah menjalankan server, dan daftar endpoint beserta contoh permintaan.]

## Tim
Muhammad Rafli Pernanda dan Triya Khairun Nisa (Next-Gen AI Engineer), Muhammad Rasyid dan Putu Adelio Krisna Putra Nada (Data Science), Dilla Maharani dan Widya Ayu Anggraini (AI Full-Stack).
