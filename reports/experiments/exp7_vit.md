# Experiment 7 — Vision Transformer (`google/vit-base-patch16-224`)

**Nama:** Akmal Goldi Bazarghan | **NIM:** 23106050028  
**Proyek:** Klasifikasi Tingkat Kematangan TBS Kelapa Sawit  
**Tahap:** 2 — Model Development (Eksperimen 7: Pretrained Vision Transformer)  
**Model Pretrained:** `google/vit-base-patch16-224` (85.802.501 parameter, 12 Transformer Encoder Blocks, input 224×224 RGB, patch 16×16 → 196 patch + 1 CLS token)  
**Lingkungan Eksekusi:** PyTorch 2.5.1+cu121, Transformers 4.57.1, NVIDIA GeForce RTX 3050 Laptop GPU (4 GB VRAM, mixed precision `fp16`)

---

## 1. Latar Belakang dan Tujuan

Pada Eksperimen 6, Transfer Learning CNN menggunakan `MobileNetV2` (*Partial Fine-Tuning*) sudah menaikkan performa secara signifikan dari CNN *from scratch* terbaik (64,07% → **85,38%**, Macro F1 0,6425 → **0,8629**). Namun, model CNN bergantung pada reseptif lokal konvolusi yang bertahap sehingga masih membuat 105 kesalahan pada 718 citra uji — terutama saat menilai proporsi warna matang vs mentah secara menyeluruh di seluruh tandan.

Eksperimen 7 menguji arsitektur **Vision Transformer (`google/vit-base-patch16-224`)** sesuai syarat evaluasi akhir. Dengan memecah citra 224×224 menjadi 196 patch berukuran 16×16 dan memprosesnya melalui *Multi-Head Self-Attention* (12 head, 12 encoder block), ViT mampu menangkap hubungan global antar bagian tandan sejak lapisan awal.

---

## 2. Pengaturan Pipeline dan Hyperparameter

Agar perbandingan terhadap MobileNetV2 (Exp 6B) adil (*apples-to-apples*), seluruh split dataset dan kondisi input dijaga identik:

- **Dataset:** `train_cleaned.csv` (3.286 citra, acak penuh setiap epoch), `val.csv` (704 citra), `test.csv` (718 citra resmi), dan `test_clean.csv` (705 citra bebas *near-duplicate*), tanpa augmentasi.
- **Preprocessing:** Resolusi 224×224×3 (interpolasi bilinear) dengan normalisasi `mean = [0,5; 0,5; 0,5]` dan `std = [0,5; 0,5; 0,5]` ke rentang `[-1, 1]`. Hasil *self-check* membuktikan *transform* cepat identik dengan `ViTImageProcessor` resmi (`max_abs_diff = 0.00e+00`).
- **Arsitektur & Head:** Lapisan klasifikasi bawaan ImageNet (1.000 kelas) diganti dengan `Linear(768 → 5)` untuk 5 kelas ordinal TBS (`0Immature` hingga `4Decayed`). Seluruh **85.802.501 parameter** ikut dilatih (*full fine-tuning*).
- **Optimisasi:** Optimizer `AdamW` (`lr = 3e-5`, `weight_decay = 0,01`), penjadwalan *cosine decay* dengan *warmup* 10%, *loss* `CrossEntropyLoss`, *gradient clipping* 1,0, *effective batch size* **32** (`batch_size = 16` × `gradient_accumulation = 2` agar aman di VRAM 4 GB), *mixed precision* `fp16`, seed `42`, dan `EarlyStopping(monitor="val_loss", patience=3)`.
- **Penyimpanan Checkpoint:** Model terbaik disimpan ke `models/exp7_vit/` tepat pada epoch dengan `val_loss` minimum (**Epoch 4**), berukuran **327,33 MiB** (`model.safetensors`).

---

## 3. Dinamika Pelatihan dan Kurva Pembelajaran

![Kurva Pembelajaran ViT-Base](../figures/exp7_vit_learning_curve.png)

*Gambar 1 — Kurva Loss (kiri) dan Akurasi (kanan) fine-tuning `google/vit-base-patch16-224` selama 7 epoch. Garis vertikal putus-putus menandai checkpoint terbaik pada Epoch 4.*

| Epoch | Train Loss | Train Acc | Val Loss | Val Acc | Catatan |
| :---: | :---: | :---: | :---: | :---: | :--- |
| 1 | 1,0620 | 59,31% | 0,4291 | 85,09% | Langsung melampaui best val Exp 6B (84,23%) |
| 2 | 0,2834 | 90,81% | 0,2490 | 91,34% | Lonjakan besar (+6,25% val acc) |
| 3 | 0,0720 | 97,93% | 0,2554 | 91,90% | Validasi stabil >91% |
| **4** | **0,0154** | **99,73%** | **0,2153** | **93,32%** | **Checkpoint terbaik tersimpan (gap 6,40%)** |
| 5 | 0,0023 | 100,00% | 0,2232 | 94,46% | Val acc puncak, tetapi val loss mulai naik tipis |
| 6 | 0,0009 | 100,00% | 0,2303 | 94,32% | Patience 2/3 |
| 7 | 0,0007 | 100,00% | 0,2360 | 94,03% | `EarlyStopping` aktif (total 12,67 menit) |

Konvergensi ViT berlangsung sangat cepat dan stabil. Hanya dalam 4 epoch (~7 menit), `val_loss` turun hingga **0,2153** — nyaris separuh dari *best val loss* MobileNetV2 6B (0,4220) — dengan *checkpoint generalization gap* hanya **6,40%**, jauh di bawah ambang batas 10%.

---

## 4. Evaluasi Kuantitatif (Test Resmi 718 vs Test Bersih 705)

| Metrik Evaluasi | Test Resmi (718 citra) | Test Bersih (705 citra) | MobileNetV2 6B (Resmi 718) | Perubahan (ViT vs 6B) |
| :--- | :---: | :---: | :---: | :---: |
| Test Loss | **0,2235** | 0,2245 | 0,4104 | **-0,1869** |
| Test Accuracy | **92,34%** (663/718) | **92,34%** | 85,38% (613/718) | **+6,96% (+50 citra benar)** |
| Macro Precision | **0,9403** | 0,9407 | 0,8672 | **+0,0731** |
| Macro Recall | **0,9226** | 0,9225 | 0,8597 | **+0,0629** |
| Macro F1-Score | **0,9298** | **0,9301** | 0,8629 | **+0,0669** |
| Weighted Precision | **0,9273** | — | 0,8538 | **+0,0735** |
| Weighted Recall | **0,9234** | — | 0,8538 | **+0,0696** |
| Weighted F1-Score | **0,9236** | 0,9236 | 0,8533 | **+0,0703** |
| Durasi Training | **12,67 menit** (RTX 3050) | — | 37,99 menit (CPU, 6A+6B) | — |

Nilai Test Accuracy pada data uji bersih bebas *near-duplicate* (705 citra) persis sama (**92,34%**) dan Macro F1 justru sedikit lebih tinggi (**0,9301**), memastikan keunggulan ViT tidak dipengaruhi kebocoran sampel.

---

## 5. Confusion Matrix dan Analisis per Kelas

![Confusion Matrix Exp 7 ViT-Base](../figures/exp7_vit_confusion_matrix.png)

*Gambar 2 — Confusion Matrix `google/vit-base-patch16-224` pada Test Resmi (718 citra): 663 prediksi tepat dan hanya 55 kesalahan.*

| Kelas | Support | Precision (6B → ViT) | Recall (6B → ViT) | F1-Score (6B → ViT) | Perubahan F1 |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `0Immature` | 115 | 93,9% → **100,0%** | 93,9% → 92,2% | 0,9391 → **0,9593** | +0,0201 |
| `1PartiallyRipe` | 213 | 81,7% → **85,4%** | 83,6% → **96,2%** | 0,8260 → **0,9051** | **+0,0791** |
| `2FullyRipe` | 225 | 83,9% → **94,5%** | 85,8% → **91,1%** | 0,8484 → **0,9276** | **+0,0793** |
| `3OverRipe` | 102 | 83,5% → **93,4%** | 74,5% → **83,3%** | 0,7876 → **0,8808** | **+0,0933** |
| `4Decayed` | 63 | 90,6% → **96,9%** | 92,1% → **98,4%** | 0,9134 → **0,9764** | **+0,0630** |
| **Macro Average** | **718** | 86,7% → **94,0%** | 86,0% → **92,3%** | 0,8629 → **0,9298** | **+0,0669** |

Temuan kunci dari pola kesalahan:

- **Seluruh 5 kelas meningkat tajam:** Total kesalahan turun nyaris separuh, dari 105 citra (MobileNetV2 6B) menjadi hanya **55 citra**.
- **Tidak ada *false positive* buah mentah (`0Immature`) pada 718 citra uji:** Precision 100% (106 dari 106 prediksi `0Immature` benar-benar mentah). Hanya 7 tandan mentah yang bergeser ke `1PartiallyRipe` dan 2 ke `2FullyRipe`.
- **Peningkatan besar pada kelas minoritas `4Decayed`:** Sebanyak **62 dari 63 tandan busuk (98,4%)** berhasil dikenali; hanya 1 citra yang meleset ke kelas tetangga `3OverRipe`. Risiko tandan busuk lolos ke pengolahan pabrik dan menaikkan FFA berkurang signifikan.
- **Penyempitan kesalahan pasangan sulit `1PartiallyRipe` ↔ `2FullyRipe`:** Total pertukaran dua arah antar dua kelas ini tinggal **23 kasus** (17 tandan `2FullyRipe` terbaca `1PartiallyRipe`, dan 6 sebaliknya), turun jauh dari 50 kasus di MobileNetV2 6B dan 111 kasus (73+38) di Dropout 0,5.
- **Tidak ada kesalahan lompat ekstrem pada 718 citra uji:** Tidak ada satu pun tandan `0Immature` yang salah ditebak `3OverRipe`/`4Decayed`, maupun tandan `4Decayed` yang ditebak `0Immature`/`1PartiallyRipe`/`2FullyRipe`.

---

## 6. Perbandingan Lengkap Eksperimen 1 hingga 7

![Perbandingan Exp 1 hingga Exp 7](../figures/exp7_vit_vs_all_comparison.png)

*Gambar 3 — Perkembangan Test Accuracy dan Macro F1 dari CNN Scratch (Exp 1–5), Transfer Learning MobileNetV2 (Exp 6A–6B), hingga Vision Transformer (Exp 7).*

| Eksperimen & Model | Resolusi | Parameter | Test Accuracy | Macro F1 | Test Loss | Ukuran Model |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| Exp 1: Baseline CNN | 128×128 | 8,41 juta | 61,42% | 0,5920 | 1,1063 | 96,27 MiB |
| Exp 2: CNN + Augmentasi | 128×128 | 8,41 juta | 52,09% | 0,4756 | 1,0827 | 96,27 MiB |
| Exp 3: CNN + Dropout 0,5 | 128×128 | 8,41 juta | 64,07% | 0,6425 | 1,1470 | 96,27 MiB |
| Exp 4: CNN + Batch Norm | 128×128 | 8,41 juta | 63,51% | 0,5860 | 1,0537 | 96,30 MiB |
| Exp 5: CNN + LR 0,0001 *(non-baseline terbaik; LR 0,001 = Exp 1)* | 128×128 | 8,41 juta | 60,17% | 0,5896 | 0,9334 | 96,27 MiB |
| Exp 6A: MobileNetV2 (FE) | 224×224 | 2,26 juta | 82,87% | 0,8438 | 0,4768 | **9,25 MiB** |
| Exp 6B: MobileNetV2 (FT) | 224×224 | 2,26 juta | 85,38% | 0,8629 | 0,4104 | 20,78 MiB |
| **Exp 7: ViT-Base (FT)** | **224×224** | **85,80 juta** | **92,34%** | **0,9298** | **0,2235** | 327,33 MiB |

---

## 7. Analisis Kesalahan Visual (Error Analysis)

![Analisis Kesalahan Visual ViT-Base](../figures/exp7_vit_error_analysis.png)

*Gambar 4 — Empat contoh prediksi tepat dengan keyakinan >98% (atas, hijau) dan empat contoh kesalahan tersisa (bawah, merah) pada Test Resmi.*

Prediksi benar mencakup kondisi latar beragam (rumput, aspal, tanah) dengan *confidence* 98,7% hingga 100,0%. Sementara itu, kesalahan tersisa terkonsentrasi pada kasus batas biologis yang memang sulit bahkan bagi *grader* manusia:

- Buah `2FullyRipe` dengan bagian eksokarp masih gelap/bayangan yang dinilai `1PartiallyRipe` dengan *confidence* moderat (61,5%).
- Tandan `3OverRipe` yang seluruh brondolannya sudah rontok dan mengering sehingga secara tekstur tampak hampir identik dengan `4Decayed`, maupun sebaliknya.

---

## 8. Kesimpulan dan Trade-Off Rekayasa

1. **Model dengan Akurasi Tertinggi:** `google/vit-base-patch16-224` menetapkan capaian tertinggi proyek dengan **Test Accuracy 92,34%**, **Macro F1 0,9298**, **Test Loss 0,2235**, dan *checkpoint gap* hanya **6,40%**, melampaui seluruh kriteria akurasi dan *generalization gap* pada dokumen *Problem Statement*.
2. **Trade-Off Ukuran & Komputasi:** Bobot model ViT-Base berukuran **327,33 MiB** (~15,7× lebih besar dari MobileNetV2 6B sebesar 20,78 MiB) dan memanfaatkan 85,8 juta parameter. Untuk sistem *loading ramp* berbasis desktop/server (apalagi dengan GPU), ukuran 327 MiB bukan kendala dan selisih akurasi +6,96% bernilai ekonomis tinggi; namun untuk perangkat *mobile/edge* sangat terbatas, MobileNetV2 6B tetap menjadi alternatif ringan yang kuat.
3. **Langkah Selanjutnya (Tahap 3):** Membandingkan ketahanan (*robustness* terhadap blur dan variasi pencahayaan) serta latensi inferensi antara **ViT-Base (Exp 7)** dan **MobileNetV2 (Exp 6B)** untuk mengunci 1 model final bagi aplikasi sistem CV.
