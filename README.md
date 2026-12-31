# SawitGrade QC — Klasifikasi Tingkat Kematangan TBS Kelapa Sawit

[![Live App](https://img.shields.io/badge/Streamlit-Live%20Demo-1F5A3B?logo=streamlit&logoColor=white)](https://sawitgrade-qc.streamlit.app/)
[![QA & Tests](https://github.com/akmalgoldi/oil-palm-ripeness-classification/actions/workflows/ci.yml/badge.svg)](https://github.com/akmalgoldi/oil-palm-ripeness-classification/actions/workflows/ci.yml)
[![Hugging Face Model](https://img.shields.io/badge/Hugging%20Face-ONNX%20INT8-FFD21E?logo=huggingface&logoColor=black)](https://huggingface.co/AkmalGoldi/sawitgrade-vit-onnx)
[![Python 3.10+](https://img.shields.io/badge/Python-3.10%2B-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![License: MIT](https://img.shields.io/badge/License-MIT-slate.svg)](LICENSE)

Pipeline Computer Vision *end-to-end* dan aplikasi web untuk klasifikasi 5 tingkat kematangan ordinal Tandan Buah Segar (TBS) kelapa sawit: `0Immature`, `1PartiallyRipe`, `2FullyRipe`, `3OverRipe`, dan `4Decayed`.

Dirancang sebagai alat bantu *quality grading* di *loading ramp* Pabrik Kelapa Sawit (PKS) untuk mengurangi subjektivitas sortasi manual — TBS mentah menurunkan rendemen minyak (*Oil Extraction Rate* / OER), sedangkan TBS lewat matang atau busuk memicu kenaikan Asam Lemak Bebas (*Free Fatty Acid* / FFA).

**Aplikasi Live:** [https://sawitgrade-qc.streamlit.app/](https://sawitgrade-qc.streamlit.app/) · **Model ONNX INT8:** [Hugging Face Hub](https://huggingface.co/AkmalGoldi/sawitgrade-vit-onnx)

## Pratinjau Aplikasi

<table>
  <tr>
    <td width="75%" align="center">
      <img src="reports/figures/app_preview_desktop.jpg" alt="Tampilan Desktop SawitGrade QC" width="100%" />
      <br /><sub><b>Tampilan Desktop (Laptop)</b> — Sortasi tunggal, KPI keputusan, dan distribusi skor 5 kelas</sub>
    </td>
    <td width="25%" align="center">
      <img src="reports/figures/app_preview_mobile.jpg" alt="Tampilan Mobile SawitGrade QC" width="100%" />
      <br /><sub><b>Tampilan Mobile</b> — Tata letak responsif untuk perangkat lapangan</sub>
    </td>
  </tr>
</table>

## Ringkasan Sistem

- **Vision Transformer (`google/vit-base-patch16-224`) terkuantisasi ONNX INT8:** mencapai **akurasi uji 92,48%** (`664/718`) dan **Macro F1 0,9325** pada split uji resmi, dengan penyusutan ukuran model **74,7%** (`327,3 MiB → 82,96 MiB`).
- **Runtime inferensi ringan:** `app/inference.py` berjalan murni di atas `onnxruntime`, `numpy`, `Pillow`, dan `scipy` **tanpa dependensi `torch` maupun `transformers` saat runtime**, menghasilkan latensi CPU rerata **47,3 ms/citra** (p95 `50,7 ms`) dan konsumsi RAM aktif ~226 MB.
- **Pengaman keputusan operasional:**
  - **Ambang keyakinan (`< 80%`):** dikalibrasi pada `val.csv` (`704` citra; akurasi otomatis **95,99%** pada 92,05% cakupan), lalu diverifikasi di `test.csv` (`718` citra) dengan akurasi sortasi otomatis **94,92%** pada 93,18% sampel (`95,54%` pada model PyTorch FP32).
  - **Inspeksi kualitas citra otomatis:** mendeteksi foto buram (*Laplacian variance* ternormalisasi resolusi), pencahayaan terlalu gelap/terang, dan kontras rendah sebelum klasifikasi.
- **Galeri interaktif 12 foto uji & Sortasi Batch:** klik langsung salah satu dari 12 contoh foto (`TBS-01`–`TBS-12` dari `test_clean.csv`) untuk penilaian instan, atau proses banyak foto sekaligus menjadi rekap komposisi lot dengan unduhan `.csv`.
- **Unduhan bobot cloud otomatis:** bobot ONNX INT8 di-host di [Hugging Face Hub (`AkmalGoldi/sawitgrade-vit-onnx`)](https://huggingface.co/AkmalGoldi/sawitgrade-vit-onnx) dan otomatis diunduh saat aplikasi dijalankan pertama kali tanpa file model lokal.

---

## Benchmark Model

Seluruh model dilatih pada manifest latih bersih (`train_cleaned.csv`, `3.286` citra, `seed=42`) dan dievaluasi pada split uji resmi (`718` citra).

| Model / Konfigurasi | Input | Akurasi Uji | Macro F1 | Ukuran Model | Latensi CPU (Rerata) | Catatan |
| :--- | :---: | ---: | ---: | ---: | ---: | :--- |
| CNN Baseline (*from scratch*) | `128×128` | 61,42% | 0,5920 | 96,3 MiB | — | Overfitting tinggi (gap 22,97%) |
| CNN + Data Augmentation | `128×128` | 52,09% | 0,4756 | 96,3 MiB | — | Gap menyempit (12,63%), akurasi turun |
| CNN + Dropout (`0,5`) | `128×128` | 64,07% | 0,6425 | 96,3 MiB | — | Terbaik di kelompok CNN *from scratch* |
| CNN + Batch Normalization | `128×128` | 63,51% | 0,5860 | 96,3 MiB | — | Konvergensi 3× lebih cepat (Epoch 6) |
| CNN + Learning-Rate Tuning (`1e-3`) | `128×128` | 61,42% | 0,5920 | 96,3 MiB | — | `1e-3` = baseline; non-baseline terbaik `1e-4` (60,17%, loss 0,9334) |
| MobileNetV2 Feature Extraction | `224×224` | 82,87% | 0,8438 | 9,3 MiB | — | Backbone ImageNet dibekukan |
| MobileNetV2 Partial Fine-Tuning | `224×224` | 85,38% | 0,8629 | 20,8 MiB | 142,3 ms | Opsi cadangan perangkat edge |
| ViT-Base Fine-Tuning (PyTorch FP32) | `224×224` | 92,34% | 0,9298 | 327,3 MiB | 249,6 ms | GPU: 14,8 ms (RTX 3050) |
| **ViT-Base ONNX INT8 (Produksi)** | **`224×224`** | **92,48%** | **0,9325** | **83,0 MiB** | **47,3 ms** | **Model aktif di aplikasi** |

### Uji Statistik & Ketahanan Lapangan (ViT-Base vs MobileNetV2 FT)

- **Uji berpasangan McNemar (`n=718`):** `χ² = 27,92`, `p = 5,29e-08` (ViT memperbaiki 68 kesalahan MobileNetV2 dan hanya kalah di 18 citra).
- **Keamanan ordinal:** `0` kesalahan ekstrem (meleset `≥ 3` tingkat), MAE ordinal `0,0975` (vs `0,1811` pada MobileNetV2), akurasi *within-1* sebesar `97,91%`.
- **Ketahanan 7 gangguan lapangan** (gelap, terang, kontras rendah, blur `r=1,5/2,5`, rotasi `±15°`, kompresi JPEG `Q=30`): ViT mencatat rata-rata **81,99%** vs MobileNetV2 **66,61%** (`+15,38 pp`), unggul di seluruh 7 skenario. Blur menjadi faktor penurunan terbesar pada kedua model, sehingga menjadi dasar fitur deteksi ketajaman di aplikasi.

---

## Mulai Cepat

### 1. Instalasi Dependensi

```bash
python -m venv .venv
# Windows PowerShell: .venv\Scripts\Activate.ps1
# Linux / macOS:      source .venv/bin/activate
pip install -r requirements.txt
```

### 2. Menjalankan Aplikasi Web

```bash
streamlit run app/main.py
```

Jika file model belum ada di `models/exp7_vit_onnx/`, `app/inference.py` otomatis mengunduh `vit_int8.onnx` (`82,96 MiB`) dan `metadata.json` dari Hugging Face Hub pada saat pertama dijalankan.

### 3. Menjalankan Pengujian Otomatis

```bash
pytest -v tests/test_inference.py
```

Suite pengujian (`18` kasus uji, ~2,5 detik) memverifikasi inferensi 5 kelas pada sampel uji, pemicu ambang review manual `< 80%`, deteksi blur/eksposur, *error handling* file rusak/decompression bomb/non-RGB, pemulihan unduhan model parsial, batas latensi `< 1.000 ms`, ketahanan perturbasi, rekonsiliasi batch, serta isolasi runtime (memastikan `torch` dan `transformers` tidak dimuat di `app/`).

---

## Struktur Repositori

```text
.
├── .github/workflows/ci.yml     # CI otomatis: cek sintaks, validasi notebook/CSV, & 18 uji pytest
├── .streamlit/config.toml       # Konfigurasi tema & server produksi Streamlit
├── app/
│   ├── inference.py             # Mesin inferensi ONNX INT8, cek kualitas, auto-download HF
│   ├── styles.py                # Gaya UI responsif (desktop/tablet/mobile) & komponen HTML
│   ├── main.py                  # Aplikasi Streamlit 3 tab (Sortasi Tunggal, Sortasi Batch, Panduan Mutu)
│   └── sample_images/           # 12 sampel uji bersih (2 per kelas + 2 borderline <80%)
├── tests/
│   └── test_inference.py        # 18 uji otomatis fungsional, performa, ketahanan, & regresi HTML
├── notebooks/                   # Notebook eksperimen reproducible (01_eda .. 09_final_evaluation)
├── scripts/
│   ├── data.py, models.py, train.py, evaluate.py, utils.py, vit_utils.py
│   ├── eda_utils.py, eda_plots.py, nb_display.py
│   ├── run_exp1.py .. run_exp7_vit.py
│   ├── run_final_evaluation.py  # Evaluasi berpasangan, uji McNemar, robustness & latensi
│   ├── export_vit_onnx.py       # Ekspor PyTorch -> ONNX FP32/INT8 & benchmark 718 citra uji
│   └── export_reports_pdf.py    # Generator laporan teknis PDF dari Markdown
├── data/
│   ├── raw/                     # Dataset mentah (di-ignore Git, read-only)
│   └── processed/manifests/     # Split CSV resmi & hasil pembersihan leakage
├── models/                      # Bobot model & artefak ONNX (di-ignore Git)
├── logs/                        # Riwayat metrik pelatihan per epoch (CSV)
├── reports/                     # Laporan analisis teknis, JSON metrik, dan grafik
├── .gitattributes               # Normalisasi line-ending LF lintas OS
├── LICENSE                      # Lisensi MIT untuk kode sumber
└── requirements.txt             # Dependensi runtime & evaluasi
```

---

## Dataset & Integritas Data

- **Sumber:** *An Ordinal Dataset for Ripeness Level Classification in Oil Palm Fruit Quality Grading* — Imam Mustafa Kamal, Solichin Mochammad, Latifah Nurahmi, Azis Natawijaya, & Muhammad Kalili (Institut Teknologi Sepuluh Nopember, 2024; didanai Bumitama Innovation Center & PT Bumitama Gunajaya Agro). Tersedia di [Mendeley Data](https://doi.org/10.17632/424y96m6sw.1), lisensi **`CC BY 4.0`**.
- **Komposisi:** `4.728` citra JPEG RGB `256×256` piksel pada 5 kelas ordinal (`0Immature`: 758, `1PartiallyRipe`: 1.405, `2FullyRipe`: 1.489, `3OverRipe`: 665, `4Decayed`: 411; rasio ketimpangan `3,62:1`).
- **Mitigasi kebocoran data:** Audit *perceptual hash* (`dHash` + `pHash`) dan `SHA256` mengidentifikasi 19 citra latih *near-duplicate* lintas split dan 1 duplikat identik yang dikeluarkan ke `train_cleaned.csv` (`3.286` citra). Evaluasi selalu dilaporkan pada split uji resmi (`718` citra) dan subset bersih (`test_clean.csv`, `705` citra; akurasi ViT konsisten di `92,34%` pada keduanya).

## Dokumentasi Teknis

- [Problem Statement & Ruang Lingkup](reports/problem_statement/problem_statement.md)
- [Exploratory Data Analysis (EDA)](reports/eda/eda_report.md)
- CNN *from Scratch*: [Exp 1 Baseline](reports/experiments/exp1_baseline.md) · [Exp 2 Augmentasi](reports/experiments/exp2_augmentation.md) · [Exp 3 Dropout](reports/experiments/exp3_dropout.md) · [Exp 4 Batch Norm](reports/experiments/exp4_batchnorm.md) · [Exp 5 LR Tuning](reports/experiments/exp5_lr_tuning.md)
- [Transfer Learning — MobileNetV2 (Exp 6)](reports/experiments/exp6_transfer_learning.md)
- [Vision Transformer — ViT-Base (Exp 7)](reports/experiments/exp7_vit.md)
- [Evaluasi Komparatif, Error Analysis & Robustness](reports/evaluation/final_evaluation_report.md)
- [Arsitektur Sistem, Optimisasi ONNX & Pengujian](reports/system/system_development_and_testing.md)

## Lisensi & Penulis

- **Kode sumber:** dirilis di bawah [Lisensi MIT](LICENSE).
- **Dataset:** hak cipta dan lisensi **`CC BY 4.0`** mengikuti penulis asli (Kamal et al., 2024).
- **Penulis:** Akmal Goldi Bazarghan
