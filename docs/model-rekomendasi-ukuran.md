# Model Rekomendasi Ukuran – Trust & Sons (Fortis Waffle Shirt)

Bagian Machine Learning dari capstone Asah 2026 (A26-CS064). Model menyarankan ukuran **S/M/L/XL** beserta tingkat keyakinan, atau menyatakan **ukuran tidak tersedia** untuk badan di atas XL.

## Masalah yang diselesaikan
Produk Trust & Sons dirilis terbatas per batch, sehingga pelanggan sulit memilih ukuran tanpa mencoba. Awalnya model hanya memakai tinggi dan berat badan. Setelah eksplorasi data dan masukan advisor, kami menyimpulkan dua fitur itu kurang relevan dan terlalu sedikit (lihat Eksplorasi Model 1). Input utama kini **lebar dada dan panjang baju** dari kemeja yang sudah nyaman dipakai pelanggan, dicocokkan ke size chart Fortis. **Tinggi dan berat badan menjadi data tambahan.**

| Ukuran | Panjang (cm) | Lebar dada (cm) |
|---|---|---|
| S | 64 | 52 |
| M | 66 | 54 |
| L | 68 | 56 |
| XL | 70 | 58 |

Toleransi chart 1-2 cm. Waktu inferensi di bawah 5 detik (terukur sekitar 2 ms).

## Arsitektur dua model
1. **Model ukuran pakaian (input utama)**: lebar dada dan panjang baju -> probabilitas ukuran. Notebook: `notebooks/pipeline_ukuran_garmen.ipynb`.
2. **Model tinggi dan berat badan (data tambahan)**: dilatih dari dataset publik nyata. Probabilitasnya digabung dengan bobot kecil (`LAMBDA_PRIOR = 0,3`) hanya bila tinggi dan berat diisi, sehingga bertindak sebagai penengah saat ukuran jatuh di antara dua ukuran. Notebook: `notebooks/pipeline_rekomendasi_ukuran.ipynb`.

Keluaran akhir: **satu ukuran** bila keyakinan >= 0,7, **dua ukuran berdekatan** (misalnya "M atau L") bila ragu, dan **tidak tersedia** bila di atas XL. Fit `slim`/`regular`/`loose` menggeser hasil -1/0/+1 ukuran dan dibatasi di S dan XL; badan lebih kecil dari S tetap mendapat S.

## Sumber data
| Data | Sumber | Dipakai untuk |
|---|---|---|
| Dataset ukuran pakaian | Kaggle `tourist55/clothessizeprediction`, dibersihkan Putu (Data Science) menjadi `dataset_ukuran_tns.csv`, 88.157 baris | Model 2 (tinggi, berat) |
| Size chart Fortis Waffle Shirt | Trust & Sons | Label dan aturan Model 1 |
| Size chart ukuran pakaian merek lain, 49 baris dari 8 sumber publik | Google GCI, Vistaprint AU, Lingokids, CustomInk (3 chart), Otago (2 chart); tautan dan tanggal akses di `data/ukuran_garmen_referensi.csv` | Kalibrasi proporsi data sintetis dan uji kewajaran |
| Data pembeli batch sebelumnya | Trust & Sons | **Tidak dipakai**: hanya mencatat ukuran yang dibeli, tanpa tinggi dan berat |

## Library
Python, pandas, numpy, scikit-learn, scipy, matplotlib, seaborn, joblib. Versi dikunci di `requirements.txt` [(scikit-learn 1.7.2 saat model diekspor; layanan FastAPI harus memakai versi yang sama)].

## Model ukuran pakaian (input utama)

### Data latih
Tidak ada dataset publik berisi ukuran pakaian berlabel ukuran Trust & Sons, sehingga data latih **dibangkitkan secara sintetis dari size chart** (opsi "data sintetis dari size chart" pada Project Plan). Sebanyak 40.000 kemeja acuan dibangkitkan: lebar 48-64 cm, panjang = lebar + selisih yang rata-ratanya 19,7 cm dan simpangan baku 4,1 cm (dikalibrasi dari data merek lain). Label ditentukan oleh aturan chart (lebar dominan, bobot panjang 0,25; lebar di atas XL + 1,5 cm -> tidak tersedia), lalu pada fitur ditambahkan galat ukur pelanggan (simpangan baku 0,75 cm untuk lebar, 1,0 cm untuk panjang).

Sebaran kelas: S 29,7%, M 12,7%, L 12,4%, XL 17,2%, tidak tersedia 28,0% (ketidakseimbangan ditangani dengan `class_weight="balanced"`).

### Perbandingan model (data uji 8.000 sampel, galat ukur default)
| Model | Akurasi | F1 macro | CV F1 macro | Inferensi |
|---|---|---|---|---|
| **Logistic Regression** | **0,847** | **0,816** | **0,812** | 1,8 ms |
| kNN | 0,845 | 0,805 | 0,806 | 5,7 ms |
| Random Forest | 0,839 | 0,803 | 0,805 | 86,1 ms |
| Gradient Boosting | 0,842 | 0,810 | 0,806 | 16,7 ms |
| Aturan chart langsung (tanpa ML) | 0,854 | 0,815 | - | 0 ms |

Model dipilih lewat cross-validation pada data latih (bukan data uji) dengan aturan kesederhanaan: jika selisih F1 macro kurang dari 0,005 dari terbaik, dipilih model paling sederhana. Logistic Regression terpilih (parameter terbaik C=1): paling sederhana, paling cepat, dan probabilitasnya stabil untuk tingkat keyakinan. **Aturan chart langsung mencapai angka yang setara**, jadi nilai tambah ML ada pada probabilitas keyakinan, kebijakan dua ukuran, dan penggabungan dengan tinggi-berat, bukan pada akurasi mentah.

### Ketahanan terhadap galat ukur pelanggan
Jarak antar ukuran Fortis hanya 2 cm, sehingga ketepatan sangat bergantung pada cara pelanggan mengukur:

| Galat ukur lebar (simpangan baku) | Akurasi | Ukuran benar masuk dua teratas |
|---|---|---|
| 0,5 cm | 88,8% | 99,9% |
| 0,75 cm | 84,6% | 98,9% |
| 1,0 cm | 80,3% | 97,4% |
| 1,5 cm | 72,4% | 93,1% |
| 2,0 cm | 65,6% | 88,1% |

Petunjuk mengukur di form (kemeja diratakan, lebar dari ketiak ke ketiak, panjang dari bahu ke ujung bawah) karena itu penting.

### Kebijakan satu atau dua ukuran
| Ambang keyakinan | Dijawab satu ukuran | Akurasi bila satu ukuran | Hit total | Rata-rata ukuran ditampilkan |
|---|---|---|---|---|
| 0,5 | 99,9% | 84,7% | 84,8% | 1,00 |
| 0,6 | 90,1% | 88,3% | 88,3% | 1,09 |
| **0,7 (dipakai)** | **79,7%** | **91,1%** | **91,0%** | **1,18** |
| 0,8 | 65,6% | 94,4% | 93,4% | 1,31 |
| selalu dua ukuran | 0% | - | 95,4% | 1,74 |

Hit = ukuran sebenarnya termasuk dalam yang ditampilkan. Ambang 0,7 dipilih dari tabel ini sebagai kompromi antara ketepatan dan jumlah ukuran yang ditampilkan.

### Uji kewajaran pada kemeja nyata
49 kemeja dari size chart merek lain dimasukkan ke model. Ukuran Fortis yang disarankan **tidak pernah mengecil seiring bertambahnya ukuran kemeja di 8 dari 8 sumber**. Catatan penting: kaos berlabel XL di merek lain rata-rata berlebar 60,6 cm, lebih lebar dari XL Fortis (58 cm), sehingga 7 dari 8 kemeja acuan berlabel XL mendapat "tidak tersedia". Ini sesuai keputusan bahwa di atas XL tidak direkomendasikan, tetapi ambang (`BATAS_TT_CM = 1,5`) dapat dilonggarkan bila toko ingin menampilkan "XL (agak ketat)".

## Model tinggi dan berat badan (data tambahan)
Dilatih dari `dataset_ukuran_tns.csv` (88.157 baris; XXL digabung ke XL, XXS dan XXXL dibuang; tinggi 140-210 cm, berat 35-150 kg). Split 80/20 per grup (tinggi, berat) karena 77% baris data mentah duplikat. Tiga model dibandingkan dengan tuning:

| Model | CV F1 macro | Akurasi | F1 macro |
|---|---|---|---|
| **Logistic Regression** (tuned, C=0,1) | 0,512 | 0,520 | 0,502 |
| Random Forest | 0,483 | 0,499 | 0,500 |
| Gradient Boosting | 0,496 | 0,509 | 0,492 |

### Eksplorasi dan alasan dijadikan data tambahan
- Dari 88.157 baris hanya ada 613 kombinasi (tinggi, berat) unik, dan 53,8% di antaranya punya tiga label ukuran berbeda atau lebih.
- Batas atas akurasi untuk dua fitur ini sekitar 53,6%; model sudah 52,0%. Fitur polinomial, model ordinal, kNN, class weight, label mayoritas per titik, dan tambahan umur hanya bergerak sekitar 1 poin. Split acak yang bocor pun tidak menaikkan akurasi (sekitar 53%).
- Target awal 80% pada Project Plan tidak tercapai untuk model ini. Setelah eksplorasi, target disesuaikan: akurasi top-1 >= 50% (hasil 52,0%), F1 macro >= 0,50 (hasil 0,502), dan ukuran benar masuk dua ukuran berdekatan >= 80% (hasil 82,6%). Metrik ketiga dilaporkan terpisah, bukan pengganti akurasi satu ukuran.
- Literatur sejalan: orang dengan tubuh mirip bisa memilih ukuran berbeda karena preferensi fit, dan prediktor fit terkuat pada data sejenis adalah jenis pakaiannya, yang tidak ada di dataset ini.

## Contoh keluaran
```python
recommend_size(54, 66)
# {'tersedia': True, 'mode': 'satu_ukuran', 'ukuran_utama': 'M', 'keyakinan': 0.8618, 'ukuran_kedua': 'L', 'rentang_ukuran': ['M'], ...}

recommend_size(55, 67)
# {'tersedia': True, 'mode': 'dua_ukuran', 'rentang_ukuran': ['M', 'L'], 'pesan': 'Ukuran kemeja berada di antara M dan L.', ...}

recommend_size(55, 67, tinggi_cm=175, berat_kg=68)
# {'mode': 'dua_ukuran', 'ukuran_utama': 'L', 'sumber': 'garmen+tinggi_berat', ...}

recommend_size(63, 75)
# {'tersedia': False, 'mode': 'tidak_tersedia', 'arah': 'di atas XL', 'pesan': 'Ukuran untuk kemeja acuan tersebut tidak tersedia ...'}

recommend_size(5, 66)
# ValueError: Lebar dada 5 cm di luar rentang wajar 35-75 cm.
```

### Kontrak masukan dan keluaran
- Masukan: `lebar_dada_cm` (wajib, 35-75), `panjang_baju_cm` (wajib, 50-90), `tinggi_cm` dan `berat_kg` (opsional, 140-210 dan 35-150), `fit_preference` (`slim`/`regular`/`loose`, bawaan `regular`).
- Keluaran: `tersedia`, `mode` (`satu_ukuran`/`dua_ukuran`/`tidak_tersedia`), `ukuran_utama`, `ukuran_kedua`, `rentang_ukuran`, `keyakinan`, `keyakinan_rentang`, `sumber`, `pesan`.
- Input kosong, bukan angka, atau di luar rentang ditolak dengan pesan kesalahan yang jelas.

## Kasus uji
| Jenis | Masukan | Hasil yang diharapkan |
|---|---|---|
| Valid | lebar 54, panjang 66 | M, satu ukuran |
| Valid | lebar 54, panjang 74 (proporsi berbeda) | M (lebar yang menentukan) |
| Valid | "56", "68", fit "Loose" | XL |
| Antara dua ukuran | lebar 55, panjang 67 | dua ukuran: M dan L |
| Antara dua ukuran + TB/BB | lebar 55, panjang 67, 175 cm, 68 kg | dua ukuran, L condong lebih tinggi |
| Kecil | lebar 46, panjang 60 | S |
| Di atas XL | lebar 63, panjang 75 | ukuran tidak tersedia |
| Tidak valid | lebar kosong atau "abc" | ditolak, pesan jelas |
| Tidak valid | lebar 5 cm | ditolak, di luar rentang |
| Tidak valid | fit "oversize" | ditolak, pilihan fit ditampilkan |
| Tidak valid | tinggi 30 cm dan berat 500 kg | ditolak |

## Keterbatasan
- Data latih Model ukuran pakaian **sintetis** dan labelnya berasal dari aturan chart, sehingga akurasinya bukan akurasi di dunia nyata melainkan ketahanan terhadap galat ukur. Belum divalidasi dengan pengukuran kemeja atau pembeli nyata.
- Bobot lebar terhadap panjang (0,25), batas tidak tersedia (1,5 cm), dan galat ukur pelanggan adalah asumsi.
- Data referensi merek lain berupa kaos (bukan kemeja waffle) dari 8 sumber, hanya dipakai untuk kalibrasi proporsi.
- Model tinggi dan berat dibatasi label dataset publik yang saling tumpang tindih (batas atas akurasi sekitar 53,6%); bobot `LAMBDA_PRIOR` adalah asumsi desain.
- Data pembeli batch sebelumnya tidak memuat ukuran badan atau pakaian, sehingga validasi dengan pembeli menjadi langkah lanjutan.
- Tingkat keyakinan di luar rentang data latih bisa terlalu tinggi.

## Cara menjalankan
1. Letakkan `dataset_ukuran_tns.csv` di `data/`, lalu jalankan `notebooks/pipeline_rekomendasi_ukuran.ipynb` (menghasilkan `models/size_*.joblib`).
2. Jalankan `notebooks/pipeline_ukuran_garmen.ipynb` dari folder `notebooks/` (menghasilkan `models/garment_model.joblib` dan `models/garment_meta.joblib`).
3. Layanan FastAPI memuat `models/garment_model.joblib` dan `models/size_model.joblib` dengan `joblib.load`; gunakan versi scikit-learn yang sama dengan saat ekspor.
