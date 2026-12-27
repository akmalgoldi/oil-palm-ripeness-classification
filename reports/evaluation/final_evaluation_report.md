# Laporan Evaluasi Akhir, Error Analysis, Robustness Test & Seleksi Model Final (Tahap 3)

**Nama:** Akmal Goldi Bazarghan | **NIM:** 23106050028  
**Proyek:** Klasifikasi Tingkat Kematangan TBS Kelapa Sawit  
**Tahap:** 3 — Model Evaluation & Final Model Selection  
**Cakupan Evaluasi:** 8 konfigurasi model lintas 3 keluarga arsitektur (*CNN from Scratch* Exp 1–5, *Pretrained CNN* Exp 6A–6B, *Vision Transformer* Exp 7)  
**Model Terpilih Final:** **`Exp 7: ViT-Base (google/vit-base-patch16-224)`** (dengan **`Exp 6B: MobileNetV2 FT`** sebagai *lightweight fallback* perangkat terbatas)

---

## 1. Protokol Evaluasi

Seluruh kandidat model dievaluasi menggunakan protokol yang seragam dan bebas kebocoran data:

1. **Test Set Resmi (`test.csv`, 718 citra):** Split pengujian resmi dari dataset publik (*seed* 42, distribusi kelas proporsional 5 kelas ordinal).
2. **Test Set Bersih (`test_clean.csv`, 705 citra):** Subset pengujian tanpa 13 citra *near-duplicate* untuk memastikan metrik tidak terdongkrak kebocoran sampel.
3. **Uji Signifikansi Statistik (McNemar Exact Test):** Membandingkan prediksi berpasangan (*paired predictions*) dari dua finalis teratas (`MobileNetV2 6B` vs `ViT-Base Exp 7`) pada 718 citra uji yang persis sama.
4. **Deep Error Analysis:** Analisis jarak kesalahan ordinal (`|Aktual - Prediksi|`), *disagreement cases* antar model, dan simulasi *confidence threshold* untuk alur *human-in-the-loop* di pabrik.
5. **Robustness / Simulated Real-World Stress Test:** Menguji kedua finalis pada 7 gangguan kondisi lapangan terbuka (bayangan gelap 0,65×, terik matahari 1,35×, kontras rendah 0,70×, blur ringan r=1,5, blur sedang r=2,5, rotasi kamera ±15°, dan kompresi JPEG Q=30) serta mengukur latensi inferensi aktual (ms/citra) di CPU dan GPU.

---

## 2. Tabel Perbandingan Lengkap Seluruh Model (Exp 1 hingga Exp 7)

![Perbandingan Lengkap Exp 1 hingga Exp 7](../figures/exp7_vit_vs_all_comparison.png)

*Gambar 1 — Progresi Test Accuracy dan Macro F1-Score dari CNN Scratch (Exp 1–5), Transfer Learning MobileNetV2 (Exp 6A–6B), hingga Vision Transformer (Exp 7).*

| Eksperimen & Model | Keluarga Arsitektur | Resolusi | Parameter | Ckpt Val Acc | Ckpt Gap | Test Acc (718) | Macro F1 | Test Loss | Ukuran Bobot |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Exp 1: Baseline CNN | CNN Scratch | 128×128 | 8,41 juta | 58,95% | 22,97% | 61,42% | 0,5920 | 1,1063 | 96,27 MiB |
| Exp 2: CNN + Augmentasi | CNN Scratch | 128×128 | 8,41 juta | 54,26% | 12,63% | 52,09% | 0,4756 | 1,0827 | 96,27 MiB |
| Exp 3: CNN + Dropout 0,5 | CNN Scratch | 128×128 | 8,41 juta | 61,51% | 28,73% | 64,07% | 0,6425 | 1,1470 | 96,27 MiB |
| Exp 4: CNN + Batch Norm | CNN Scratch | 128×128 | 8,41 juta | 61,79% | 32,79% | 63,51% | 0,5860 | 1,0537 | 96,30 MiB |
| Exp 5: CNN + LR 0,0001* | CNN Scratch | 128×128 | 8,41 juta | 57,67% | 25,23% | 60,17% | 0,5896 | 0,9334 | 96,27 MiB |
| Exp 6A: MobileNetV2 FE | Pretrained CNN | 224×224 | 2,26 juta | 81,68% | **3,81%** | 82,87% | 0,8438 | 0,4768 | **9,25 MiB** |
| Exp 6B: MobileNetV2 FT | Pretrained CNN | 224×224 | 2,26 juta | 84,23% | 8,55% | 85,38% | 0,8629 | 0,4104 | 20,78 MiB |
| **Exp 7: ViT-Base FT** | **Vision Transformer** | **224×224** | **85,80 juta** | **93,32%** | **6,40%** | **92,34%** | **0,9298** | **0,2235** | 327,33 MiB |

*\*Catatan Exp 5: Secara seleksi validasi, `LR 0,001` (= Baseline Exp 1, Test Acc 61,42%) unggul; baris di atas menampilkan varian non-baseline terbaik (`LR 0,0001`) yang mencetak Test Loss terendah (0,9334) di antara seluruh CNN Scratch.*

Lintasan evaluasi memperlihatkan dua lompatan kualitas yang jelas:

1. **CNN Scratch → Pretrained CNN (Exp 3 → Exp 6B):** Akurasi uji melonjak +21,31% (64,07% → 85,38%), Macro F1 naik +0,2204, dan *checkpoint gap* turun cukup besar dari 28,73% ke 8,55%.
2. **Pretrained CNN → Vision Transformer (Exp 6B → Exp 7):** Akurasi uji kembali melompat **+6,96%** (85,38% → **92,34%**), Macro F1 naik **+0,0669** (0,8629 → **0,9298**), Test Loss terpangkas nyaris separuh (0,4104 → **0,2235**), dan *checkpoint gap* mengecil lagi menjadi **6,40%**.

---

## 3. Evaluasi Head-to-Head Finalis: MobileNetV2 6B vs ViT-Base Exp 7

![Perbandingan Confusion Matrix dan F1 per Kelas](../figures/final_top2_confusion_and_f1.png)

*Gambar 2 — Perbandingan langsung Confusion Matrix Exp 6B MobileNetV2 (kiri, 105 kesalahan) vs Exp 7 ViT-Base (tengah, 55 kesalahan) serta F1-Score di kelima kelas kematangan (kanan).*

### 3.1 Uji Signifikansi Statistik (McNemar Exact Test)

Pada 718 citra uji resmi yang sama persis:

- **Sama-sama benar:** 595 citra (82,9%)
- **Hanya ViT benar, MobileNetV2 salah:** **68 citra**
- **Hanya MobileNetV2 benar, ViT salah:** **18 citra**
- **Sama-sama salah (kasus tersulit):** 37 citra (5,2%)

Statistik McNemar (terkoreksi kontinuitas) bernilai **27,9186** dengan *exact two-sided p-value* **`5,29 × 10^-8`** (jauh di bawah ambang 0,001). Ini membuktikan secara statistik bahwa keunggulan ViT-Base atas MobileNetV2 6B bersifat nyata dan bukan kebetulan sampling.

### 3.2 Keunggulan di Seluruh 5 Kelas

ViT-Base mengalahkan MobileNetV2 6B di **kelima kelas pada 718 citra uji**:

- `0Immature`: F1 0,9391 → **0,9593** (Precision **100,0%** pada 718 citra uji; tidak ada tandan mentah yang salah prediksi positif).
- `1PartiallyRipe`: F1 0,8260 → **0,9051** (+0,0791; recall naik dari 83,6% ke **96,2%**).
- `2FullyRipe`: F1 0,8484 → **0,9276** (+0,0793; precision naik dari 83,9% ke **94,5%**).
- `3OverRipe`: F1 0,7876 → **0,8808** (+0,0933; kelas tersulit pada CNN akhirnya naik jauh di atas 88%).
- `4Decayed` (kelas minoritas 3,62:1): F1 0,9134 → **0,9764** (recall **98,4%**, 62 dari 63 tandan busuk tertangkap).

---

## 4. Deep Error Analysis: Kapan dan Mengapa Model Gagal?

![Analisis Kesalahan Ordinal dan Distribusi Confidence](../figures/final_error_deep_dive.png)

*Gambar 3 — Kiri: distribusi jarak kesalahan ordinal `|Aktual - Prediksi|` antara MobileNetV2 6B dan ViT-Base. Kanan: distribusi skor confidence ViT-Base untuk prediksi benar (rata-rata 97,9%) vs salah (rata-rata 80,6%).*

### 4.1 Analisis Jarak Kesalahan Ordinal

Karena tingkat kematangan TBS bersifat berurutan (`0 → 1 → 2 → 3 → 4`), tingkat keparahan kesalahan sangat menentukan risiko ekonomi di pabrik:

| Metrik Kesalahan Ordinal (718 Citra) | MobileNetV2 6B | **ViT-Base Exp 7** | Interpretasi Operasional |
| :--- | :---: | :---: | :--- |
| Total Kesalahan | 105 (14,62%) | **55 (7,66%)** | Kesalahan berkurang 47,6% |
| Off-by-1 (Salah 1 tingkat tetangga) | 82 | **40** | Kesalahan batas transisi wajar |
| Off-by-2 (Salah 2 tingkat) | 21 | **15** | Perlu kewaspadaan QC |
| Off-by-3+ (Kesalahan ekstrem) | 2 | **0** | Tidak ditemukan kesalahan ekstrem pada 718 citra uji |
| Mean Absolute Error (MAE ordinal) | 0,1811 | **0,0975** | Rata-rata meleset <0,1 tingkat |
| Akurasi dalam ±1 Tingkat (`Within-1`) | 96,80% | **97,91%** | 703 dari 718 berada di batas ±1 |

### 4.2 Inspeksi Visual Kasus Kunci & Kasus Tersulit Bersama

![Analisis Kasus Disagreement dan Shared Hard Errors](../figures/final_disagreement_cases.png)

*Gambar 4 — Baris atas (hijau): contoh 4 dari 68 kasus di mana ViT memperbaiki kesalahan MobileNetV2 6B. Baris bawah (merah): contoh 4 dari 37 kasus tersulit di mana kedua model sama-sama gagal.*

Pola kegagalan utama yang teridentifikasi dari 37 kasus *shared errors*:

1. **Ambiguitas Biologis di Batas Transisi (`1PartiallyRipe` ↔ `2FullyRipe` & `3OverRipe` ↔ `4Decayed`):** Tandan `3OverRipe` yang brondolannya nyaris habis dan duri mulai mengering tampak hampir identik dengan `4Decayed` (baris bawah kolom 4, kedua model menebak `4Decayed` dengan keyakinan 86,7% dan 98,8%).
2. **Anomali Warna/Luka Permukaan:** Tandan berlabel `0Immature` yang menampilkan daging buah oranye terbuka atau brondolan merah di tengah (baris bawah kolom 3) membuat kedua model menebak lebih matang.
3. **Bayangan Tajam pada Eksokarp:** Bagian buah merah-oranye yang jatuh di area bayangan gelap membuat proporsi area matang terlihat lebih sedikit sehingga `2FullyRipe` bergeser ke `1PartiallyRipe` (baris bawah kolom 2).

### 4.3 Kalibrasi Ambang Confidence di Validasi & Verifikasi di Test Set (Tahap 4)

Agar tidak terjadi *test-set peeking*, ambang *confidence* dikalibrasi terlebih dahulu pada **data validasi (`val.csv`, 704 citra)**, lalu hasil akhirnya diverifikasi pada **data uji (`test.csv`, 718 citra)**. Pada `val.csv` (PyTorch FP32, akurasi awal 93,32%), rata-rata *confidence* prediksi benar adalah **97,47%** dibanding **81,13%** pada prediksi salah:

| Ambang Confidence ViT (`val.csv`, 704) | Cakupan Otomatis | Akurasi Otomatis | Foto Dirujuk ke Grader Manual | Proporsi Error di Foto Rujukan |
| :---: | :---: | :---: | :---: | :---: |
| ≥ 70% | 95,45% (672 foto) | 95,09% | 32 foto (4,55%) | 43,75% |
| **≥ 80% *(Dipilih)*** | **93,47% (658 foto)** | **95,74%** | **46 foto (6,53%)** | **41,30%** |
| ≥ 90% | 89,20% (628 foto) | 96,97% | 76 foto (10,80%) | 36,84% |

Ambang **≥ 80%** dipilih sebagai titik seimbang pada `val.csv` (di atas 95,7% akurasi otomatis dengan hanya 6,5% foto dirujuk manual; menaikkan batas ke 90% menambah beban rujukan hampir 1,7× lipat). Setelah dikunci, verifikasi akhir pada **`test.csv` (`718` citra)** menunjukkan konsistensi tinggi (rata-rata *confidence* benar 97,89% vs salah 80,57%):

| Verifikasi Akhir Ambang (`test.csv`, 718) | Cakupan Otomatis | Akurasi Otomatis | Foto Dirujuk ke Grader Manual | Proporsi Error di Foto Rujukan |
| :---: | :---: | :---: | :---: | :---: |
| ≥ 70% | 96,52% (693 foto) | 93,94% | 25 foto (3,48%) | 52,00% |
| **≥ 80% *(Terkunci)*** | **93,73% (673 foto)** | **95,54%** | **45 foto (6,27%)** | **55,56%** |
| ≥ 90% | 88,44% (635 foto) | 97,32% | 83 foto (11,56%) | 45,78% |

---

## 5. Robustness Stress Test (Simulasi Kondisi Lapangan) & Uji Latensi

![Perbandingan Robustness Stress Test](../figures/final_robustness_comparison.png)

*Gambar 5 — Ketahanan MobileNetV2 6B vs ViT-Base pada 7 gangguan lapangan realistis (Test Resmi 718 citra): Accuracy (kiri) dan Macro F1-Score (kanan).*

| Skenario Uji (718 Citra) | MobileNetV2 6B Acc (F1) | **ViT-Base Exp 7 Acc (F1)** | Selisih Acc (ViT vs 6B) | Drop ViT vs Clean |
| :--- | :---: | :---: | :---: | :---: |
| Asli (*Clean*) | 85,38% (0,8629) | **92,34% (0,9298)** | +6,96% | — |
| Gelap / Bayangan (`0,65×`) | 70,47% (0,7464) | **88,86% (0,8964)** | **+18,39%** | -3,48% |
| Terang / Terik (`1,35×`) | 81,34% (0,8322) | **90,11% (0,9065)** | **+8,77%** | -2,23% |
| Kontras Rendah (`0,70×`) | 71,87% (0,7630) | **79,53% (0,8377)** | **+7,66%** | -12,81% |
| Blur Ringan (`r = 1,5`) | 52,92% (0,5380) | **73,68% (0,7647)** | **+20,76%** | -18,66% |
| Blur Sedang (`r = 2,5`) | 45,96% (0,4301) | **63,09% (0,6531)** | **+17,13%** | -29,25% |
| Rotasi Kamera (`±15°`) | 66,02% (0,6971) | **88,02% (0,8973)** | **+22,00%** | -4,32% |
| Kompresi JPEG (`Q = 30`) | 77,72% (0,7698) | **90,67% (0,9090)** | **+12,95%** | -1,67% |
| **Rata-rata 7 Gangguan** | **66,61%** *(drop -18,77%)* | **81,99%** *(drop -10,35%)* | **+15,38%** | **-10,35%** |

### Temuan Kritis dari Robustness Test & Implikasi ke Sistem (Tahap 4)

1. **ViT jauh lebih tahan terhadap gangguan lapangan nyata:** Rata-rata akurasi ViT di bawah 7 gangguan tetap **81,99%** (mendekati akurasi *clean* MobileNetV2), sementara MobileNetV2 turun ke **66,61%**. Keunggulan ViT cukup besar pada bayangan gelap (**+18,39%**), rotasi kamera (**+22,00%**), dan kompresi foto JPEG Q=30 (**90,67%**, drop 1,67%).
2. **Kerentanan utama kedua model adalah kamera buram (*blur*):** Pada blur `r = 1,5` dan `r = 2,5`, akurasi ViT turun ke 73,68% dan 63,09% (sedangkan MobileNetV2 turun tajam ke 52,92% dan 45,96%) karena tekstur duri/*spikelet* menghilang. Oleh karena itu, **aplikasi sistem CV di Tahap 4 perlu menyertakan pemeriksaan ketajaman otomatis (*Variance of Laplacian*)** untuk memberi peringatan bila foto terlalu kabur sebelum hasil grading dipercaya.

### Benchmark Latensi Inferensi Aktual (Single Image)

| Model | Perangkat | Latensi Rata-rata | Latensi p95 | Ukuran Bobot | Target Problem Statement (`≤ 1.000 ms`) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| MobileNetV2 6B | CPU (Intel i5-12450H) | 142,29 ms | 167,10 ms | **20,78 MiB** | Lulus (7× lebih cepat dari batas) |
| **ViT-Base Exp 7** | **GPU (RTX 3050 4 GB)** | **14,84 ms** | **21,64 ms** | 327,33 MiB | **Lulus (67× lebih cepat dari batas)** |
| **ViT-Base Exp 7** | **CPU (Intel i5-12450H)** | **249,55 ms** | **311,24 ms** | 327,33 MiB | **Lulus (4× lebih cepat dari batas)** |

Bahkan saat dijalankan **tanpa GPU (CPU saja)**, ViT-Base hanya butuh **0,25 detik per foto** — masih jauh di bawah batas toleransi 1 detik untuk penggunaan interaktif di *loading ramp*.

---

## 6. Matriks Keputusan & Penetapan Model Final

| Kriteria Seleksi | Bobot | MobileNetV2 6B (Exp 6B) | **ViT-Base (Exp 7)** | Pemenang |
| :--- | :---: | :---: | :---: | :---: |
| Test Accuracy (Resmi & Bersih) | Tinggi | 85,38% / 85,25% | **92,34% / 92,34%** | **ViT-Base** |
| Macro F1-Score (Imbalance 3,62:1) | Tinggi | 0,8629 | **0,9298** | **ViT-Base** |
| Deteksi Kelas Kritis (`4Decayed` & `0Immature`) | Tinggi | Rec 92,1% / Prec 93,9% | **Rec 98,4% / Prec 100,0%** | **ViT-Base** |
| Kesalahan Ekstrem (`Off-by-3+`) | Tinggi | 2 kasus | **0 kasus** | **ViT-Base** |
| Generalization Gap (Checkpoint) | Sedang | 8,55% | **6,40%** | **ViT-Base** |
| Ketahanan Lapangan (Rata-rata 7 Gangguan) | Tinggi | 66,61% (drop 18,77%) | **81,99% (drop 10,35%)** | **ViT-Base** |
| Kecepatan Inferensi (GPU / CPU) | Sedang | — / **142,3 ms** | **14,8 ms** / 249,6 ms | Seimbang (keduanya <0,3 dtk) |
| Ukuran File Model | Rendah* | **20,78 MiB** | 327,33 MiB | MobileNetV2 6B |

*\*Catatan: Target ≤ 50 MB di Problem Statement awal ditujukan untuk opsi edge/mobile. Untuk sistem desktop/web lokal di pos grading PKS, bobot 327,33 MiB tetap ringan disimpan di disk dan jauh lebih berharga dibanding kerugian akurasi -6,96% dan -15,38% robustness.*

### Keputusan Resmi Tahap 3

1. **Model Final Utama (Tahap 4 — System Development):** **`Exp 7: ViT-Base (google/vit-base-patch16-224)`** (`models/exp7_vit/`), dipilih karena unggul secara statistik (`p = 5,29 × 10^-8`), memangkas kesalahan hampir separuh (105 → 55), tidak mencatat kesalahan ekstrem pada 718 citra uji, lebih tangguh di kondisi gelap/terang/rotasi/JPEG (**+15,38%** rata-rata robustness), dan tetap cepat (**14,8 ms di GPU** / **249,6 ms di CPU**).
2. **Rekomendasi Fitur Keamanan untuk Aplikasi (Tahap 4):**
   - **Peringatan Confidence < 80%:** Dikalibrasi pada `val.csv` (`95,74%` akurasi otomatis pada `93,47%` cakupan) dan diverifikasi pada `test.csv` (**95,54%** pada **93,73%** cakupan PyTorch FP32; **94,92%** pada **93,18%** cakupan ONNX INT8).
   - **Deteksi Blur Otomatis (`Variance of Laplacian`):** Memperingatkan pengguna bila foto buram sebelum grading, memitigasi kelemahan utama yang ditemukan di uji *robustness*.
3. **Kandidat Cadangan Ringan (*Lightweight Fallback*):** **`Exp 6B: MobileNetV2 FT`** (`20,78 MiB`) didokumentasikan sebagai alternatif apabila suatu saat sistem harus diturunkan ke perangkat *embedded/mobile* tanpa penyimpanan besar.
