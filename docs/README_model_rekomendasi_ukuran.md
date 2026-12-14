# Model Rekomendasi Ukuran – Trust & Sons (Fortis Waffle Shirt)

Bagian Machine Learning dari capstone Asah 2026 (A26-CS064). Model menerima **tinggi badan (cm), berat badan (kg), dan preferensi fit** (`slim`, `regular`, `loose`), lalu mengembalikan ukuran **S/M/L/XL**, tingkat keyakinan, dan ukuran terdekat kedua.

## Masalah yang diselesaikan
Produk Trust & Sons dirilis terbatas per batch, sehingga pelanggan sulit memilih ukuran tanpa mencoba. Model ini memberi saran ukuran (satu ukuran bila yakin, dua ukuran berdekatan bila ragu) dalam waktu singkat (sekitar 2 ms per permintaan, batas proyek 5 detik) dan menolak input kosong, bukan angka, atau di luar rentang wajar dengan pesan yang jelas.

## Sumber data
| Data | Sumber | Catatan |
|---|---|---|
| Dataset ukuran pakaian | Kaggle `tourist55/clothessizeprediction` | Dibersihkan oleh Putu (Data Science) menjadi `dataset_ukuran_tns.csv`, 88.157 baris |
| Size chart Fortis Waffle Shirt | Trust & Sons | S 64/52, M 66/54, L 68/56, XL 70/58 cm (diasumsikan panjang baju / lebar dada); dipakai hanya untuk pembanding berbasis aturan |
| Data pembeli batch sebelumnya | Trust & Sons | **Tidak dipakai**: hanya mencatat ukuran yang dibeli, tanpa tinggi dan berat |

Pembersihan data: tinggi 140-210 cm, berat 35-150 kg. Label dataset publik dipetakan ke ukuran yang dijual toko: S/M/L/XL tetap, XXL digabung ke XL (69 baris), XXS dan XXXL dibuang. Kolom usia dan BMI tidak dipakai sebagai fitur.

Distribusi kelas setelah harmonisasi: S 24,8%, M 33,6%, L 19,9%, XL 21,7% (rasio terbesar : terkecil 1,69).

## Library
Python, pandas, numpy, scikit-learn, matplotlib, seaborn, joblib. Versi dikunci di `requirements.txt` [isi versi scikit-learn yang dipakai saat ekspor model].

## Metode
- **Fitur:** tinggi dan berat, di-standardisasi (`StandardScaler`) di dalam `Pipeline` sehingga hanya di-fit pada data latih.
- **Split:** 80/20 per grup (tinggi, berat), karena 80% baris adalah duplikat; ini mencegah titik data yang sama muncul di data latih dan data uji.
- **Ketidakseimbangan kelas:** diperiksa, ditangani dengan `class_weight="balanced"`.
- **Pemilihan model:** CV 3-fold (per grup) dengan F1 macro pada data latih, bukan pada data uji.
- **Tuning:** `RandomizedSearchCV` pada model terbaik.

## Hasil (data uji, 17.619 baris)
| Model | CV F1 macro | Akurasi | F1 macro | Waktu inferensi |
|---|---|---|---|---|
| Logistic Regression | 0,512 | 0,520 | 0,502 | 2,0 ms |
| Random Forest | 0,483 | 0,499 | 0,500 | 46,7 ms |
| Gradient Boosting | 0,496 | 0,509 | 0,492 | 4,0 ms |
| **Logistic Regression (tuned, C=0,1)** | **0,512** | **0,520** | **0,502** | **1,9 ms** |

F1 per kelas (model terpilih): S 0,670 · M 0,466 · L 0,279 · XL 0,591.

**Alasan memilih Logistic Regression:** CV F1 macro tertinggi, paling sederhana, paling cepat, dan probabilitasnya stabil untuk tingkat keyakinan. Selisih antar model hanya 1-2 poin, sehingga ketiganya praktis setara. Tuning tidak mengubah hasil.

**Target akurasi 80% tidak tercapai.** Angka sebenarnya 52,0%. Penyebabnya adalah label dataset publik yang saling tumpang tindih: orang dengan tinggi dan berat yang sama sering berlabel ukuran berbeda. Batas atas akurasi untuk model apa pun dengan dua fitur ini sekitar 53,6% (dihitung dari grup tinggi-berat dengan minimal 5 pengamatan, mencakup 99,6% baris), sehingga model sudah mendekati batas tersebut. Kelas L paling lemah karena letaknya di tengah, sering tertukar dengan M dan XL.

Diagnostik tambahan (hasil eksekusi yang sama): ukuran sebenarnya masuk dua ukuran teratas model pada **82,6%** kasus, dan prediksi meleset paling jauh satu ukuran pada **90,6%** kasus. Ini lebih mencerminkan manfaat nyata karena API menampilkan dua ukuran.

## Kebijakan rekomendasi: satu ukuran bila yakin, dua ukuran bila ragu
Karena label dataset publik saling tumpang tindih, jawaban satu ukuran sering meleset satu tingkat. Karena itu keluaran mengikuti keyakinan model (`AMBANG_KEYAKINAN = 0,5`, ditetapkan di awal dan tidak di-tune pada data uji):
- **Keyakinan >= 0,5:** `mode: satu_ukuran`, satu ukuran.
- **Keyakinan < 0,5:** `mode: dua_ukuran`, dua ukuran berdekatan (mis. "L dan XL") di `rentang_ukuran`, beserta `pesan` dan `keyakinan_rentang`.

Hasil pada data uji (fit regular), "hit" berarti ukuran sebenarnya termasuk dalam yang ditampilkan:

| Ambang keyakinan | Kasus dijawab satu ukuran | Akurasi bila satu ukuran | Hit bila dua ukuran | Hit total | Rata-rata ukuran ditampilkan |
|---|---|---|---|---|---|
| 0 (selalu satu) | 100% | 52,0% | - | 52,0% | 1,00 |
| 0,4 | 57,2% | 57,7% | 73,2% | 64,4% | 1,43 |
| **0,5 (dipakai)** | **43,0%** | **64,0%** | **74,5%** | **70,0%** | **1,57** |
| 0,6 | 23,2% | 70,8% | 78,6% | 76,8% | 1,77 |
| 0,7 | 12,0% | 75,0% | 80,6% | 80,0% | 1,88 |
| selalu dua ukuran | 0% | - | 82,6% | 82,6% | 2,00 |

Metrik tambahan (jawaban satu ukuran): QWK 0,682, meleset paling jauh satu ukuran pada 90,6% kasus. Target 80% hanya tercapai bila hampir semua jawaban berupa dua ukuran, sehingga tabel ini dilaporkan apa adanya bersama akurasi satu ukuran 52,0%.

## Fit dan jangkauan ukuran
- **Preferensi fit** tidak ada di dataset publik, sehingga tidak ada label fit yang dipalsukan. Fit diterapkan setelah prediksi dengan menggeser probabilitas: `slim` -1, `regular` 0, `loose` +1 ukuran (dibatasi di S dan XL). Aturan ini asumsi desain dan belum divalidasi dengan data pembeli.
- **Di atas XL:** berat lebih dari 79 kg (persentil 99 berat kelas XL di data) dikembalikan sebagai `tersedia: false` beserta pesan "ukuran tidak tersedia". Batas ini dapat diubah dan perlu dikalibrasi dengan masukan toko.
- **Di bawah S:** tetap direkomendasikan S dengan catatan kemungkinan kebesaran (berat di bawah 45 kg).

## Pembanding berbasis aturan (cadangan)
Rekomendasi dari size chart lewat estimasi lingkar dada (asumsi, belum terkalibrasi) ditambah kelonggaran per fit. Pada data uji akurasinya hanya **25,4%** dan 98% prediksinya jatuh di ukuran S, sehingga **belum layak dipakai sebagai fallback** sebelum dikalibrasi dengan data pembeli (tinggi, berat, ukuran, kecocokan).

## Keterbatasan
- Label dataset publik bukan ukuran Trust & Sons, sehingga akurasi mengukur kemiripan dengan label publik, bukan kecocokan pada kemeja ini.
- Hanya dua fitur (tinggi dan berat), bentuk tubuh tidak tertangkap, dan label saling tumpang tindih.
- Data pembeli sebelumnya tidak memuat tinggi/berat, sehingga validasi dengan pembeli nyata belum bisa dilakukan.
- Aturan fit, batas berat atas, dan jembatan size chart masih asumsi.
- Tingkat keyakinan di luar rentang data latih bisa terlalu tinggi dan sebaiknya tidak ditampilkan apa adanya ke pelanggan.
- Filter umur pada file data belum sepenuhnya diterapkan (masih ada umur di atas 60); tidak berpengaruh karena umur tidak dipakai.

## Cara menjalankan dan ekspor
1. Letakkan `dataset_ukuran_tns.csv` di folder yang sama dengan `pipeline_rekomendasi_ukuran.ipynb`, lalu jalankan semua sel.
2. Notebook menyimpan `size_model.joblib` (pipeline lengkap), `size_preprocessor.joblib`, dan `size_meta.joblib` (ukuran, aturan fit, batas berat, rentang input).
3. Layanan FastAPI memuat `size_model.joblib` dengan `joblib.load` dan memanggil `recommend_size(height_cm, weight_kg, fit_preference)`. Gunakan versi scikit-learn yang sama dengan saat ekspor.

## Contoh keluaran
```python
recommend_size(170, 65, "regular")
# {'tersedia': True, 'mode': 'dua_ukuran', 'ukuran_utama': 'XL', 'keyakinan': 0.4393, 'ukuran_kedua': 'L',
#  'rentang_ukuran': ['L', 'XL'], 'keyakinan_rentang': 0.8386, 'pesan': 'Model kurang yakin; ukuran paling cocok antara L dan XL.'}
recommend_size(170, 95, "regular")
# {'tersedia': False, 'mode': 'tidak_tersedia', 'ukuran_utama': None, 'arah': 'di atas XL', 'pesan': 'Ukuran untuk data tersebut tidak tersedia ...'}
recommend_size(30, 500, "regular")
# ValueError: Tinggi badan 30 cm di luar rentang wajar 140-210 cm.
```
