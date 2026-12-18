# Laporan Pengembangan & Pengujian Sistem: SawitGrade QC (Tahap 4 & 5)

**Nama:** Akmal Goldi Bazarghan | **NIM:** 23106050028  
**Aplikasi:** `SawitGrade QC` — Stasiun Sortasi Kematangan TBS Kelapa Sawit  
**Model Aktif:** `Exp 7 ViT-Base` (`google/vit-base-patch16-224`) diekspor ke **ONNX Runtime INT8** (`models/exp7_vit_onnx/vit_int8.onnx`)  
**Sumber Kode:** `app/inference.py`, `app/styles.py`, `app/main.py`, `scripts/export_vit_onnx.py`, `tests/test_inference.py`

---

## 1. System Requirements

Aplikasi dirancang untuk membantu petugas sortasi (*grader*) di *loading ramp* Pabrik Kelapa Sawit (PKS) mengambil keputusan mutu Tandan Buah Segar (TBS) secara cepat, konsisten, dan dapat dipertanggungjawabkan.

### Kebutuhan Fungsional
- Menerima input citra TBS tunggal (`.jpg`, `.jpeg`, `.png`, `.webp`, `.bmp`) melalui unggah file bebas maupun tombol sampel cepat dari data uji bersih (`test_clean.csv` yang belum pernah dilihat model).
- Memprediksi salah satu dari 5 kelas kematangan ordinal (`0Immature`, `1PartiallyRipe`, `2FullyRipe`, `3OverRipe`, `4Decayed`) beserta *confidence score*, distribusi probabilitas seluruh kelas, dan rekomendasi aksi operasional PKS (dampak OER/FFA).
- Mendeteksi kualitas citra otomatis (*blur* berbasis *Variance of Laplacian*, kecerahan, kontras, dan resolusi minimum) serta menandai tandan ke antrean **Review Manual Grader** apabila `confidence < 80%` atau citra terdeteksi buram.
- Mendukung **Sortasi Batch (Lot)** untuk beberapa foto TBS sekaligus dengan ringkasan komposisi mutu lot dan ekspor laporan `.csv`.

### Kebutuhan Non-Fungsional
- **Kecepatan Inferensi:** Latensi prediksi tunggal di bawah 1.000 ms pada perangkat lokal (laptop standar tanpa ketergantungan internet).
- **Efisiensi Memori & Startup:** Berjalan stabil di laptop RAM 8 GB dengan waktu muat awal di bawah 2 detik dan tanpa beban framework *training*.
- **Ketangguhan (*Error Handling*):** Menolak file kosong, file rusak, atau non-gambar dengan pesan jelas tanpa menghentikan aplikasi; menangani citra *grayscale*, `RGBA`, dan rasio non-persegi secara otomatis.

---

## 2. Arsitektur Sistem & Inference Pipeline

Arsitektur memisahkan mesin inferensi dari lapisan antarmuka agar kode mudah diuji otomatis, terbebas dari duplikasi, dan siap dikembangkan menjadi REST API di masa depan:

| Modul | Peran Utama | Dependensi Inti |
| :--- | :--- | :--- |
| `app/inference.py` | Validasi & decode RGB, inspeksi kualitas citra (`QualityReport`), preprocessing `224x224`, inferensi `ONNX Runtime`, guard ambang `80%`, dan agregasi lot (`summarize_batch`). | `onnxruntime`, `numpy`, `Pillow`, `scipy` (nol `torch`/`transformers`) |
| `app/styles.py` | Desain antarmuka industrial *light-theme*, komponen kartu datar ber-garis 1 px, bar probabilitas ordinal 5 kelas (`0 Mentah` → `4 Busuk`), dan pembersih indentasi HTML (`_clean_html`). | Standard library (`html.escape`) |
| `app/main.py` | Antarmuka web Streamlit 3 tab (`Sortasi Tunggal`, `Sortasi Batch (Lot)`, `Info Sistem`) dengan sidebar pengaturan ambang terlipat secara default. | `streamlit`, `pandas`, `Pillow` |
| `app/sample_images/` | 11 salinan citra bersih dari `test_clean.csv` (2 per kelas + 1 kasus *borderline* `< 80%`) untuk demo terisolasi tanpa menyentuh `data/raw/`. | Data uji *unseen* (`samples.json`) |
| `tests/test_inference.py` | Suite uji otomatis `pytest` (18 kasus uji) mencakup fungsional, guard kualitas/confidence, *error handling*, pemulihan cache parsial, performa, *robustness*, dan regresi HTML. | `pytest`, `Pillow`, `numpy` |

Alur pemrosesan tiap citra berjalan dalam 5 tahap berurutan:
1. **Validasi & Decode RGB:** Mengecek keberadaan/ukuran file (`> 0` byte, dimensi minimal `8x8` piksel), memperbaiki orientasi EXIF, dan mengonversi ke 3 kanal RGB.
2. **Inspeksi Kualitas Citra:** Menstandarkan skala ke `256x256` piksel untuk menghitung *Variance of Laplacian* (ambang blur `< 250`, terkalibrasi dari persentil ke-95 kondisi `blur_r15` sebesar `82,8` vs data bersih median `16.763,9`), rerata kecerahan (`55–205`), dan standar deviasi kontras (`>= 25`).
3. **Preprocessing ViT:** *Resize* bilinear ke `224x224` dan normalisasi piksel ke rentang `[-1, 1]` sesuai `ViTImageProcessor` pada pelatihan Exp 7.
4. **Inferensi ONNX Runtime INT8:** Forward pass graf ONNX terkuantisasi (`vit_int8.onnx`) pada CPU lokal dan konversi logit ke probabilitas *softmax*.
5. **Keputusan PKS & Safety Guard:** Memetakan kelas ke rekomendasi operasional OER/FFA serta menyalakan status `Review Manual Grader` jika `confidence < 80%` atau citra buram.

---

## 3. Deployment Preparation & Optimisasi ONNX Runtime

Pada pengujian awal integrasi langsung PyTorch (`models/exp7_vit/`) dan HuggingFace `transformers` di dalam Streamlit, ditemukan kendala performa nyata pada laptop RAM 8 GB: proses `import torch` (3,45 detik), `import transformers` (6,11 detik), dan inisialisasi konteks CUDA memicu alokasi *pagefile* Windows hingga **8,79 GB** sehingga halaman sempat tertahan di layar muat model.

Sesuai praktik standar industri untuk *deployment* model Computer Vision, model hasil pelatihan diekspor ke format **ONNX** dan dikompresi dengan **Dynamic INT8 Quantization** melalui `scripts/export_vit_onnx.py`. Kedua varian ONNX diuji penuh terhadap seluruh **718 citra uji resmi (`test.csv`)** untuk memastikan kualitas prediksi tidak turun:

| Format Model | Ukuran File | Waktu Muat | Test Accuracy (718) | Macro F1 | Latensi CPU Rerata | Latensi CPU p95 |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| PyTorch FP32 (`models/exp7_vit/`) | 327,33 MiB | ~10,5 dtk *(+ swap)* | 92,34% (663/718) | 0,9298 | 249,55 ms | 311,24 ms |
| ONNX FP32 (`vit_fp32.onnx`) | 327,50 MiB | 0,74 dtk | 92,34% (663/718) | 0,9298 | 112,04 ms | 135,11 ms |
| **ONNX INT8 (`vit_int8.onnx`) — Aktif** | **82,96 MiB** | **0,26 dtk** | **92,48% (664/718)** | **0,9325** | **47,32 ms** | **50,70 ms** |

Hasil optimisasi menunjukkan peningkatan signifikan di seluruh metrik operasional:
- **Ukuran model menyusut 74,7%** (dari 327,33 MiB menjadi 82,96 MiB, kompresi hampir 4 kali lipat).
- **Akurasi uji justru naik tipis 0,14 poin persentase** menjadi **92,48%** (664 dari 718 benar) dengan Macro F1 **0,9325**, membuktikan kuantisasi INT8 dinamis tidak merusak kapasitas diskriminatif ViT.
- **Kecepatan inferensi CPU meningkat 5,3 kali lipat** (rerata 47,32 ms, p95 50,70 ms — jauh di bawah batas 1.000 ms) tanpa memerlukan GPU maupun dependensi `torch`/`transformers` saat aplikasi berjalan.
- **Konsumsi memori proses Streamlit turun drastis** dari 8,79 GB *pagefile* menjadi **225,9 MB RAM aktif** (waktu muat 0,36–0,38 detik di browser).

---

## 4. Antarmuka Pengguna & Bukti Verifikasi Browser

Seluruh 3 tab aplikasi diverifikasi langsung pada Google Chrome resolusi desktop `1440x900` dengan nol error konsol dan nol *exception* Streamlit.

![Tampilan Sortasi Tunggal Matang Optimal](../figures/app_ui_single_optimal.png)

*Gambar 1 — Tab Sortasi Tunggal pada sampel uji bersih `FullyRipe1002.jpg` (`2FullyRipe`). Sistem memprediksi Matang Optimal dengan confidence 98,4%, menampilkan 3 KPI ringkas (Confidence, Kualitas Foto, Waktu Proses), daftar probabilitas ordinal 5 kelas (`0 Mentah` → `4 Busuk`), dan detail kualitas citra yang dapat dibuka.*

Pada kasus tandan yang masih ambigu secara visual (sampel uji `Decayed31.jpg` dengan confidence 55,7% vs runner-up Lewat Matang 43,8%), mekanisme *Manual Review Guard* otomatis mengganti keputusan otomatis menjadi peringatan verifikasi petugas:

![Tampilan Manual Review Guard](../figures/app_ui_single_review_guard.png)

*Gambar 2 — Mekanisme Safety Guard aktif pada `Decayed31.jpg`. Karena confidence 55,7% berada di bawah ambang 80%, sistem menampilkan badge serta banner Review Manual Grader dan bar semantik merah pada kelas Busuk.*

Untuk skenario *loading ramp* yang menerima satu lot/truk sekaligus, tab **Sortasi Batch (Lot)** memproses seluruh 11 sampel uji *unseen*, menampilkan ringkasan KPI 4 kolom, proporsi mutu lot, antrean review manual (1 tandan), tabel rinci 11 baris, serta tombol unduh CSV:

![Tampilan Sortasi Batch Lot](../figures/app_ui_batch_lot.png)

*Gambar 3 — Tab Sortasi Batch (Lot) pada 11 tandan uji unseen. Ringkasan menampilkan 18,2% matang optimal (2/11), 45,5% ditolak (5 tandan Mentah/Busuk), dan 1 tandan masuk antrean review manual (baris ke-11, `Decayed31.jpg`), lengkap dengan ekspor CSV.*

Tab ketiga (**Info Sistem**) mendokumentasikan alur pemrosesan citra 5 tahap serta ringkasan tabel perbandingan model dari Tahap 3 beserta hasil kuantisasi ONNX INT8:

![Tampilan Info Sistem](../figures/app_ui_architecture_demo.png)

*Gambar 4 — Tab Info Sistem yang merangkum alur pemrosesan citra 5 tahap, tabel perbandingan model (Baseline CNN, MobileNetV2 Fine-Tuning, ViT-Base PyTorch FP32, dan ViT-Base ONNX INT8), serta catatan uji McNemar dan ketahanan lapangan.*

---

## 5. Rencana & Hasil Pengujian Sistem (Tahap 5)

Pengujian sistem dijalankan secara otomatis lewat `pytest` (`tests/test_inference.py`) dan secara interaktif langsung di browser Chrome. Seluruh **18 kasus uji otomatis lulus 100% dalam ~2,5 detik**.

| Kategori Uji | Kasus Uji (`tests/test_inference.py` & Live Browser) | Hasil | Bukti Terukur |
| :--- | :--- | :--- | :--- |
| **Functional Testing** | Muat model 5 kelas + prediksi 5 sampel uji bersih (`0Immature` s/d `4Decayed`) + agregasi batch (`summarize_batch`). | **LULUS (7/7)** | 5/5 kelas cocok dengan label asli (`confidence 96,5%–100,0%`), jumlah probabilitas `1,0000`, total komposisi batch = 100%. |
| **Safety Guard & Quality** | Deteksi sampel ambigu (`< 80%`), simulasi blur (`GaussianBlur r=2,0`), citra gelap (`mean 20`), terlalu terang (`mean 240`), dan resolusi rendah (`64x64`). | **LULUS (3/3)** | `Decayed31.jpg` (55,7%) & citra blur (`sharpness < 250`) keduanya memicu `needs_manual_review = True` dan pesan peringatan spesifik. |
| **Error Handling & Resilience** | Input `0 byte`, byte rusak/bukan gambar, `DecompressionBombError`, path tidak ditemukan, dimensi terlalu kecil (`4x4`), direktori model hilang, pemulihan cache unduhan parsial, serta format `Grayscale PNG` & `RGBA WEBP` non-persegi. | **LULUS (5/5)** | Input tidak valid melempar `InvalidImageError` / `FileNotFoundError` secara terkontrol; `Grayscale` & `RGBA` non-persegi dikonversi aman ke RGB; cache parsial otomatis memicu unduhan ulang. |
| **Performance Testing** | Latensi inferensi tunggal (target `< 1.000 ms`, rerata `< 500 ms`) & isolasi runtime bebas `torch`/`transformers`. | **LULUS (1/1)** | Rerata CPU 47,32 ms (p95 50,70 ms) pada 718 citra uji; `torch` dan `transformers` terverifikasi tidak berada di `sys.modules`. |
| **Robustness Testing** | Perturbasi JPEG kualitas 30, penurunan kecerahan 70%, dan rotasi 15 derajat pada sampel `2FullyRipe`. | **LULUS (1/1)** | JPEG Q=30 (`90,7%`) dan gelap 70% (`92,4%`) mempertahankan kelas `2FullyRipe`; rotasi 15 derajat tetap stabil dalam batas ordinal `within-1` tanpa *crash*. |
| **UI Regression & Live E2E** | Audit indentasi HTML pada seluruh renderer + uji klik langsung semua tab, toggle blur, dan tombol lot di Chrome `1440x900`. | **LULUS (1/1 + E2E)** | 0 blok kode HTML bocor, 0 error konsol, 0 *traceback* Streamlit, seluruh elemen utama tampil rapi tanpa duplikasi panel. |

### Catatan Bug Fixing Selama Pengembangan
1. **Freeze Memori pada Cold Start Streamlit (PyTorch + CUDA):** Teridentifikasi pemakaian *pagefile* 8,79 GB saat memuat PyTorch/Transformers di laptop RAM 8 GB. Diperbaiki dengan ekspor **ONNX Runtime INT8** (`82,96 MiB`) dan pengaturan `fileWatcherType = "none"` di `.streamlit/config.toml` → beban RAM turun ke 225,9 MB dan waktu muat menjadi 0,38 detik.
2. **Kebocoran Indentasi HTML di Parser Markdown Streamlit:** Baris template HTML berindentasi 4 spasi sempat dirender sebagai blok kode teks. Diperbaiki melalui helper `_clean_html()` pada seluruh renderer dan dikunci dengan uji regresi otomatis `test_ui_html_renderers_have_no_markdown_code_indentation`.
3. **Penyederhanaan Tata Letak & Perbaikan State Uploader:** Menghapus panel duplikat, melipat sidebar secara default, membatasi tinggi pratinjau foto (`300 px`), merapikan bar semantik ordinal 5 kelas, serta mereset widget uploader saat tombol sampel cepat atau `Muat Lot Demo` diklik.

---

## 6. Cara Menjalankan Sistem & Alur Demo Presentasi

### Perintah Menjalankan Aplikasi Lokal (Offline)
```powershell
# 1. Jalankan pengujian otomatis (opsional, ~2,5 detik)
.venv\Scripts\python.exe -m pytest -v tests/test_inference.py

# 2. Jalankan aplikasi SawitGrade QC di browser lokal
.venv\Scripts\streamlit.exe run app/main.py --server.port 8501 --server.address 127.0.0.1
```
Buka `http://127.0.0.1:8501` di browser. Tidak membutuhkan koneksi internet maupun GPU.

### Alur Live Demo 5 Langkah (Untuk Penilaian Akhir)
1. **Sortasi 5 Kelas Unseen:** Klik tombol sampel cepat `0 · Mentah` sampai `4 · Busuk` di tab **Sortasi Tunggal** untuk menunjukkan perubahan probabilitas 5 tingkat kematangan ordinal dan keputusan OER/FFA.
2. **Uji Safety Guard (`< 80%`):** Klik `Uji Review (<80%)` (`Decayed31.jpg`) untuk menunjukkan peringatan verifikasi manual otomatis saat confidence 55,7%.
3. **Uji Deteksi Blur:** Aktifkan *toggle* **Simulasi kamera buram** untuk membuktikan skor ketajaman Laplacian turun dari belasan ribu ke bawah 250 dan langsung memicu peringatan foto buram.
4. **Uji Unggah Bebas:** Unggah file foto dari `app/sample_images/` atau foto eksternal TBS *close-up*.
5. **Uji Lot / Batch & Ekspor CSV:** Buka tab **Sortasi Batch (Lot)**, klik **Muat Lot Demo (11 TBS Uji)**, tunjukkan ringkasan komposisi lot serta antrean review manual, lalu klik **Unduh Rekap Sortasi Lot (.csv)**.

### Keterbatasan Sistem
- Dirancang untuk citra **satu tandan TBS close-up**; belum mendukung deteksi multi-tandan di atas truk atau *conveyor belt* bergerak secara *real-time*.
- Kondisi kamera sangat buram (*motion blur* berat) tetap menurunkan akurasi model sehingga harus mengandalkan peringatan deteksi blur dan pengambilan foto ulang di lapangan.
- Pengukuran mutu bersifat visual eksternal (warna eksokarp & tekstur *spikelet*), bukan pengukuran laboratorium kimiawi kadar OER/FFA.
