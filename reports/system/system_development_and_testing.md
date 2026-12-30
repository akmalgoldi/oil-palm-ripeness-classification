# Laporan Pengembangan & Pengujian Sistem: SawitGrade QC (Tahap 4 & 5)

**Nama:** Akmal Goldi Bazarghan | **NIM:** 23106050028  
**Aplikasi:** `SawitGrade QC` — Klasifikasi Kematangan TBS Kelapa Sawit  
**Model Aktif:** `Exp 7 ViT-Base` (`google/vit-base-patch16-224`) diekspor ke **ONNX Runtime INT8** (`models/exp7_vit_onnx/vit_int8.onnx`)  
**Sumber Kode:** `app/inference.py`, `app/styles.py`, `app/main.py`, `scripts/export_vit_onnx.py`, `tests/test_inference.py`

---

## 1. System Requirements

Aplikasi dirancang untuk membantu petugas sortasi (*grader*) di *loading ramp* Pabrik Kelapa Sawit (PKS) mengambil keputusan mutu Tandan Buah Segar (TBS) secara cepat, konsisten, dan dapat dipertanggungjawabkan dengan antarmuka operasional yang bersih dan responsif di desktop, tablet, maupun ponsel.

### Kebutuhan Fungsional

- Menerima input citra TBS tunggal (`.jpg`, `.jpeg`, `.png`, `.webp`, `.bmp`) melalui unggah file baru maupun **galeri 12 foto uji interaktif** (`TBS-01` s/d `TBS-12` dari `test_clean.csv` yang belum pernah dipelajari model).
- Memprediksi salah satu dari 5 kelas kematangan ordinal (`Mentah`, `Matang Sebagian`, `Matang Optimal`, `Lewat Matang`, `Busuk`) beserta tingkat keyakinan, skor per kelas, dan rekomendasi aksi operasional PKS (dampak OER/FFA).
- Mendeteksi kualitas citra otomatis (*blur* berbasis *Variance of Laplacian*, pencahayaan, kontras, dan ukuran minimum) serta menandai tandan ke status **Verifikasi Manual** apabila tingkat keyakinan `< 80%` atau foto terdeteksi buram.
- Mendukung **Sortasi Batch** untuk banyak foto TBS sekaligus dengan ringkasan KPI 4 kolom, komposisi kematangan, tabel rinci 1 desimal, dan ekspor laporan `.csv`.
- Menyediakan tab **Panduan Mutu** berisi tabel kriteria 5 tingkat kematangan dan batas cek otomatis, dengan rincian teknis model terlipat rapi di dalam expander **Detail Teknis Model**.

### Kebutuhan Non-Fungsional

- **Kecepatan Inferensi:** Latensi prediksi tunggal di bawah 1.000 ms pada perangkat lokal (CPU tanpa ketergantungan GPU).
- **Efisiensi Memori & Startup:** Berjalan stabil di laptop RAM 8 GB maupun Streamlit Cloud gratis dengan waktu muat awal di bawah 2 detik dan tanpa beban framework *training*.
- **Responsivitas & Ketangguhan (*Error Handling*):** Tata letak adaptif untuk desktop (`1440×900`), tablet (`768×1024`), dan ponsel (`390×844`) tanpa *horizontal overflow*; menolak file kosong, file rusak, *decompression bomb*, atau non-gambar secara aman; menangani citra *grayscale*, `RGBA`, dan rasio non-persegi secara otomatis.

---

## 2. Arsitektur Sistem & Inference Pipeline

Arsitektur memisahkan mesin inferensi dari lapisan antarmuka agar kode mudah diuji otomatis, terbebas dari duplikasi, dan siap dikembangkan menjadi REST API:

| Modul | Peran Utama | Dependensi Inti |
| :--- | :--- | :--- |
| `app/inference.py` | Validasi & decode RGB, inspeksi kualitas citra (`QualityReport`), preprocessing `224x224`, inferensi `ONNX Runtime`, guard batas `80%`, pemulihan unduhan model parsial, dan agregasi lot (`summarize_batch`). | `onnxruntime`, `numpy`, `Pillow`, `scipy` (nol `torch`/`transformers`) |
| `app/styles.py` | Desain responsif *light-theme* (`desktop`, `tablet`, `mobile`), grid galeri 6×2 / 4×3 / 3×4, komponen kartu datar, bar distribusi kematangan, tabel panduan mutu, dan pembersih indentasi HTML (`_clean_html`). | Standard library (`html.escape`) |
| `app/main.py` | Antarmuka web Streamlit 3 tab (`Sortasi Tunggal`, `Sortasi Batch`, `Panduan Mutu`) dengan tata letak 2 zona di Tab 1, reset uploader otomatis, dan sidebar pengaturan batas terlipat secara default. | `streamlit`, `pandas`, `Pillow` |
| `app/sample_images/` | 12 salinan citra bersih dari `test_clean.csv` (2 per kelas + 2 kasus meragukan `< 80%`) berkode netral `TBS-01` s/d `TBS-12` untuk demo terisolasi tanpa menyentuh `data/raw/`. | Data uji *unseen* (`samples.json`) |
| `tests/test_inference.py` | Suite uji otomatis `pytest` (18 kasus uji) mencakup fungsional, guard kualitas/keyakinan, *error handling*, pemulihan cache parsial, performa, *robustness*, dan regresi HTML. | `pytest`, `Pillow`, `numpy` |

Alur pemrosesan tiap citra berjalan dalam 5 tahap berurutan:

1. **Validasi & Decode RGB:** Mengecek keberadaan/ukuran file (`> 0` byte, dimensi minimal `8x8` piksel), menangkap `DecompressionBombError`, memperbaiki orientasi EXIF, dan mengonversi ke 3 kanal RGB.
2. **Inspeksi Kualitas Citra:** Menstandarkan skala ke `256x256` piksel untuk menghitung *Variance of Laplacian* (batas blur `< 250`, dikalibrasi pada `val.csv` `704` citra: foto bersih minimum `1.345,1`, median `15.150,2` vs `blur_r15` persentil ke-95 `84,4`, maksimum `114,6`), rerata kecerahan (`55–205`), dan standar deviasi kontras (`>= 25`).
3. **Preprocessing ViT:** *Resize* bilinear ke `224x224` dan normalisasi piksel ke rentang `[-1, 1]` sesuai `ViTImageProcessor` pada pelatihan Exp 7.
4. **Inferensi ONNX Runtime INT8:** Forward pass graf ONNX terkuantisasi (`vit_int8.onnx`) pada CPU lokal dan konversi logit ke probabilitas *softmax*.
5. **Keputusan PKS & Pengaman:** Memetakan kelas ke rekomendasi operasional OER/FFA serta menyalakan status `Verifikasi Manual` jika tingkat keyakinan `< 80%` (dikalibrasi di `val.csv`: `95,99%` akurasi otomatis pada `92,05%` cakupan, `56` dirujuk; diverifikasi di `test.csv`: `94,92%` pada `93,18%` cakupan, `49` dirujuk) atau foto buram.

---

## 3. Deployment Preparation & Optimisasi ONNX Runtime

Pada pengujian awal integrasi langsung PyTorch (`models/exp7_vit/`) dan HuggingFace `transformers` di dalam Streamlit, ditemukan kendala performa nyata pada laptop RAM 8 GB: proses `import torch` (3,45 detik), `import transformers` (6,11 detik), dan inisialisasi konteks CUDA memicu alokasi *pagefile* Windows hingga **8,79 GB** sehingga halaman sempat tertahan di layar muat model.

Model hasil pelatihan diekspor ke format **ONNX** dan dikompresi dengan **Dynamic INT8 Quantization** melalui `scripts/export_vit_onnx.py`. Seleksi varian `INT8` vs `FP32` dilakukan pada **`val.csv` (`704` citra)** (drop `0,42` poin persentase: `93,32%` → `92,90%`, masih `≤ 0,50` poin sehingga `INT8` terpilih), lalu verifikasi akhir kedua varian diukur terhadap seluruh **718 citra uji resmi (`test.csv`)**:

| Format Model | Ukuran File | Waktu Muat | Test Accuracy (718) | Macro F1 | Latensi CPU Rerata | Latensi CPU p95 |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| PyTorch FP32 (`models/exp7_vit/`) | 327,33 MiB | ~10,5 dtk *(+ swap)* | 92,34% (663/718) | 0,9298 | 249,55 ms | 311,24 ms |
| ONNX FP32 (`vit_fp32.onnx`) | 327,50 MiB | 0,74 dtk | 92,34% (663/718) | 0,9298 | 112,04 ms | 135,11 ms |
| **ONNX INT8 (`vit_int8.onnx`) — Aktif** | **82,96 MiB** | **0,26 dtk** | **92,48% (664/718)** | **0,9325** | **47,32 ms** | **50,70 ms** |

Hasil optimisasi menunjukkan peningkatan signifikan di seluruh metrik operasional:

- **Ukuran model menyusut 74,7%** (dari 327,33 MiB menjadi 82,96 MiB, kompresi hampir 4 kali lipat).
- **Akurasi uji tetap tinggi di 92,48%** (664 dari 718 benar, +0,14 poin persentase) dengan Macro F1 **0,9325**.
- **Kecepatan inferensi CPU meningkat 5,3 kali lipat** (rerata 47,32 ms, p95 50,70 ms — jauh di bawah batas 1.000 ms) tanpa GPU maupun dependensi `torch`/`transformers` saat aplikasi berjalan.
- **Konsumsi memori proses Streamlit turun signifikan** dari 8,79 GB *pagefile* menjadi **225,9 MB RAM aktif** (juga telah di-deploy ke Streamlit Community Cloud dengan unduhan bobot otomatis dari Hugging Face Model Hub).

---

## 4. Antarmuka Pengguna & Bukti Verifikasi Browser

Seluruh 3 tab aplikasi diverifikasi langsung di Google Chrome pada 3 ukuran layar (**desktop `1440×900`**, **tablet `768×1024`**, dan **ponsel `390×844`**) dengan nol error konsol, nol *exception* Streamlit, dan nol *horizontal overflow*.

![Tampilan Sortasi Tunggal Matang Optimal](../figures/app_ui_single_optimal.png)

*Gambar 1 — Tab Sortasi Tunggal (`1440×900`, palet sage `#E8EFE6` / `#F5F8F4`) pada sampel `TBS-01` (`FullyRipe1002.jpg`). Layar utama menampilkan bahasa operasional ringkas tanpa istilah teknis, 3 KPI (Tingkat Keyakinan 98,4%, Kualitas Foto Baik, Waktu Proses), skor per kelas, detail kualitas foto terlipat, serta baris pertama galeri 6×2 interaktif di atas fold.*

Pada kasus tandan yang masih ambigu secara visual (`TBS-05` / `Decayed31.jpg`, keyakinan 55,7% vs Lewat Matang 43,8%), sistem otomatis mengaktifkan peringatan **Verifikasi Manual** (hal yang sama berlaku pada kasus kedua `TBS-09` / `FullyRipe652.jpg`, keyakinan 69,1%):

![Tampilan Verifikasi Manual](../figures/app_ui_single_review_guard.png)

*Gambar 2 — Mekanisme pengaman aktif pada `TBS-05`. Karena tingkat keyakinan 55,7% berada di bawah batas otomatis 80%, sistem menampilkan badge serta banner Verifikasi Manual dan bar merah pada kelas Busuk.*

Untuk skenario *loading ramp* yang menerima satu lot/truk sekaligus, tab **Sortasi Batch** memproses seluruh 12 sampel uji (`TBS-01`–`TBS-12`, rerata 45,4 ms/tandan pada benchmark lokal bersih), menampilkan ringkasan KPI 4 kolom, komposisi kematangan, tabel rinci berformat 1 desimal, serta tombol unduh CSV:

![Tampilan Sortasi Batch](../figures/app_ui_batch_lot.png)

*Gambar 3 — Tab Sortasi Batch pada 12 tandan uji. Ringkasan menampilkan 25,0% Matang Optimal (3/12), 41,7% Ditolak (5 tandan Mentah & Busuk), dan 2 tandan masuk antrean Perlu Cek Manual (`TBS-05` dan `TBS-09`, 16,7%), lengkap dengan ekspor CSV.*

Tab ketiga (**Panduan Mutu**) menyajikan tabel kriteria 5 tingkat kematangan TBS dan 3 kartu batas cek otomatis dalam bahasa operasional, sedangkan rincian teknis (`pipeline` 5 tahap, tabel benchmark model, dan uji McNemar) disimpan rapi di dalam expander tertutup **Detail Teknis Model**:

![Tampilan Panduan Mutu](../figures/app_ui_architecture_demo.png)

*Gambar 4 — Tab Panduan Mutu dengan tabel kriteria 5 tingkat kematangan, 3 kartu batas cek otomatis, dan expander tertutup Detail Teknis Model.*

---

## 5. Rencana & Hasil Pengujian Sistem (Tahap 5)

Pengujian sistem dijalankan secara otomatis lewat `pytest` (`tests/test_inference.py`) dan secara interaktif langsung di browser Chrome. Seluruh **18 kasus uji otomatis lulus 100%**.

| Kategori Uji | Kasus Uji (`tests/test_inference.py` & Live Browser) | Hasil | Bukti Terukur |
| :--- | :--- | :--- | :--- |
| **Functional Testing** | Muat model 5 kelas + prediksi 5 sampel uji bersih (`TBS-01`–`TBS-04`, `TBS-07`) + agregasi batch 12 sampel (`summarize_batch`). | **LULUS (7/7)** | 5/5 kelas cocok dengan label asli (keyakinan `96,5%–100,0%`), jumlah probabilitas `1,0000`, total komposisi batch = 100%. |
| **Safety Guard & Quality** | Deteksi 2 sampel ambigu (`TBS-05` 55,7% & `TBS-09` 69,1%), simulasi blur (`GaussianBlur r=2,0`), citra gelap (`mean 20`), terlalu terang (`mean 240`), dan resolusi rendah (`64x64`). | **LULUS (3/3)** | Kedua sampel borderline dan citra blur (`sharpness 18,9 < 250`) memicu `needs_manual_review = True` dengan peringatan spesifik. |
| **Error Handling & Resilience** | Input `0 byte`, byte rusak/bukan gambar, `DecompressionBombError`, path tidak ditemukan, dimensi terlalu kecil (`4x4`), direktori model hilang, pemulihan cache unduhan parsial, serta format `Grayscale PNG` & `RGBA WEBP` non-persegi. | **LULUS (5/5)** | Input tidak valid melempar `InvalidImageError` / `FileNotFoundError` secara terkontrol; `Grayscale` & `RGBA` non-persegi dikonversi aman ke RGB; cache parsial otomatis memicu unduhan ulang. |
| **Performance Testing** | Latensi inferensi tunggal (target `< 1.000 ms`, rerata `< 500 ms`) & isolasi runtime bebas `torch`/`transformers`. | **LULUS (1/1)** | Rerata CPU 47,32 ms (p95 50,70 ms) pada 718 citra uji; `torch` dan `transformers` terverifikasi tidak berada di `sys.modules`. |
| **Robustness Testing** | Perturbasi JPEG kualitas 30, penurunan kecerahan 70%, dan rotasi 15 derajat pada sampel `2FullyRipe`. | **LULUS (1/1)** | JPEG Q=30 (`93,9%`) dan gelap 70% (`90,8%`) mempertahankan kelas `2FullyRipe`; rotasi 15 derajat tetap stabil dalam batas ordinal `within-1` tanpa *crash*. |
| **UI Regression & Responsive E2E** | Audit indentasi HTML pada 10 renderer + uji klik langsung galeri (`TBS-05`, `TBS-02`, `TBS-09`), toggle blur, batch lot, expander teknis, dan cek desktop (`1440×900`), tablet (`768×1024`), ponsel (`390×844`). | **LULUS (1/1 + E2E)** | 0 blok kode HTML bocor, 0 error konsol, 0 *horizontal overflow*, grid 6×2 / 4×3 / 3×4 utuh dan label `TBS-01`–`TBS-12` tidak terpotong. |

### Catatan Bug Fixing Selama Pengembangan

1. **Freeze Memori pada Cold Start Streamlit (PyTorch + CUDA):** Pemakaian *pagefile* 8,79 GB pada laptop RAM 8 GB diperbaiki dengan ekspor **ONNX Runtime INT8** (`82,96 MiB`) dan `fileWatcherType = "none"` di `.streamlit/config.toml` → beban RAM turun ke 225,9 MB.
2. **Kebocoran Indentasi HTML di Parser Markdown Streamlit:** Baris template HTML berindentasi 4 spasi diperbaiki lewat `_clean_html()` dan dikunci dengan tes regresi `test_ui_html_renderers_have_no_markdown_code_indentation`.
3. **Bug Uploader & Cache Unduhan Parsial:** Menambahkan counter key reset saat memilih sampel cepat/lot demo serta memanggil `_ensure_cloud_model()` tanpa syarat hanya `metadata.json`.
4. **Perbaikan Grid Galeri & Header Responsif:** Menargetkan `.st-key-sg_gallery_grid` langsung, mereset offset `-1rem` bawaan `stMarkdownContainer`, memakai pola *stretched button* (`::after`) agar seluruh kartu foto dapat diklik tanpa kolaps tinggi `0 px`, menyembunyikan tombol `"Deploy"`, dan memberi latar solid pada header di layar `<= 1024 px`.

---

## 6. Cara Menjalankan Sistem & Alur Demo Presentasi

### Menjalankan Aplikasi (Cloud atau Lokal)

- **Cloud:** Buka `https://sawitgrade-qc.streamlit.app/` langsung di browser (tanpa instalasi lokal).
- **Lokal:**

```powershell
# 1. Jalankan pengujian otomatis (opsional, ~3 detik)
.venv\Scripts\python.exe -m pytest -v tests/test_inference.py

# 2. Jalankan aplikasi SawitGrade QC di browser lokal
.venv\Scripts\streamlit.exe run app/main.py --server.port 8501 --server.address 127.0.0.1
```

### Alur Live Demo 5 Langkah (Untuk Penilaian Akhir)

1. **Sortasi Galeri 12 TBS:** Klik beberapa foto di galeri (`TBS-01`–`TBS-12`) pada tab **Sortasi Tunggal** untuk menunjukkan prediksi instan, distribusi kematangan, dan rekomendasi OER/FFA.
2. **Uji Pengaman (`< 80%`):** Klik `TBS-05` (55,7%) atau `TBS-09` (69,1%) untuk menunjukkan peringatan **Verifikasi Manual** otomatis.
3. **Uji Deteksi Blur:** Aktifkan *toggle* **Simulasi foto buram** untuk menunjukkan ketajaman turun di bawah batas 250 dan detail kualitas foto terbuka otomatis.
4. **Uji Unggah & Sortasi Batch:** Unggah foto TBS baru atau buka tab **Sortasi Batch**, klik **Pakai 12 Foto Uji**, lalu unduh **Unduh Rekap (.csv)**.
5. **Panduan Mutu & Detail Teknis:** Buka tab **Panduan Mutu**, lalu buka expander **Detail Teknis Model** bila diperlukan penjelasan arsitektur pipeline dan perbandingan akurasi model.

### Keterbatasan Sistem

- Dirancang untuk citra **satu tandan TBS close-up**; belum mendukung deteksi multi-tandan di atas truk atau *conveyor belt* bergerak secara *real-time*.
- Kondisi kamera sangat buram (*motion blur* berat) tetap menurunkan akurasi model sehingga mengandalkan peringatan deteksi blur dan pengambilan foto ulang.
- Pengukuran mutu bersifat visual eksternal (warna eksokarp & tekstur *spikelet*), bukan pengukuran laboratorium kimiawi kadar OER/FFA.
