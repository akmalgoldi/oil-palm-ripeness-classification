# Experiment 6 — Transfer Learning (MobileNetV2: Feature Extraction & Fine-Tuning)

**Nama:** Akmal Goldi Bazarghan | **NIM:** 23106050028  
**Proyek:** Klasifikasi Tingkat Kematangan TBS Kelapa Sawit  
**Tahap:** 2 — Model Development (Eksperimen 6: Pretrained CNN)  
**Backbone Pralatih:** `MobileNetV2` (bobot ImageNet, input 224×224 RGB, 2.264.389 parameter)  
**Tahapan Eksperimen:** Tahap 6A (*Feature Extraction* — *backbone* beku) dilanjutkan Tahap 6B (*Partial Fine-Tuning* — 30 lapisan akhir dibuka, seluruh `BatchNormalization` tetap beku)

---

## 1. Latar Belakang dan Tujuan

Sepanjang Eksperimen 1 sampai 5, model CNN 2 blok yang dilatih dari nol mencapai batas di **Test Accuracy 64,07%** dan **Macro F1 0,6425** (`Exp 3: Dropout 0,5`). Dengan jumlah data latih hanya 3.286 foto, jaringan 2 blok tersebut masih kesulitan mempelajari ciri tekstur duri (*spikelet*) sekaligus gradasi warna buah dari awal.

Di Eksperimen 6, kita memanfaatkan model CNN yang sudah dilatih sebelumnya di ImageNet, yaitu **`MobileNetV2`**. Alasannya praktis: ukurannya ringan (~2,26 juta parameter), cukup cepat dilatih di CPU, dan cocok jika nanti dipakai untuk aplikasi prototipe di Tahap 4. Pengerjaannya dibagi menjadi 2 tahap berurutan:
1. **Tahap 6A (Feature Extraction):** Semua bobot `MobileNetV2` dibekukan, kita hanya melatih lapisan klasifikasi baru (`GlobalAveragePooling2D → Dropout(0.2) → Dense(5)`).
2. **Tahap 6B (Partial Fine-Tuning):** Memuat model hasil 6A, membuka 30 lapisan terakhir *backbone* sambil menjaga seluruh layer `BatchNormalization` tetap beku, lalu melatih ulang dengan *learning rate* kecil (`1e-5`) dan `EarlyStopping`.

---

## 2. Pengaturan Pipeline dan Bukti Pemeriksaan Parameter

### 2.1 Penyesuaian Input untuk MobileNetV2
- Foto dibaca pada resolusi **224×224×3** (sesuai ukuran standar pralatih ImageNet) dengan rentang piksel `[0, 255]`, lalu diskalakan di dalam model oleh layer `Rescaling(1/127.5, offset=-1)` menjadi `[-1, 1]`.
- Data latih memakai data latih bersih (3.286 foto, tanpa augmentasi) dengan pengacakan penuh (buffer 3.286) supaya kelima kelas tercampur rata di setiap *batch*.
- Pada 6A, *backbone* dipanggil dalam mode inferensi (`training=False`), dan pada 6B seluruh layer `BatchNormalization` di dalam *backbone* dipastikan tetap `trainable = False` agar statistik bawaan ImageNet tidak rusak.

### 2.2 Verifikasi Parameter 6A vs 6B

| Tahap | Total Parameter | Trainable | Non-Trainable | BN Terbuka | Learning Rate | Epoch Berjalan |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| 6A: Feature Extraction | 2.264.389 | **6.405** (0,28%) | 2.257.984 (99,72%) | 0 | `1e-3` (0,001) | 15 (terbaik Ep 13) |
| 6B: Partial Fine-Tuning | 2.264.389 | **1.517.125** (67,00%) | 747.264 (33,00%) | **0** | `1e-5` (0,00001) | 8 (`EarlyStopping`, terbaik Ep 5) |

Pengecekan ini memastikan Tahap 6A benar-benar hanya melatih layer klasifikasi akhir (`1.280 × 5 + 5 = 6.405` parameter) dan tidak tanpa sengaja ikut mengubah *backbone*. Di Tahap 6B, barulah 1,52 juta bobot konvolusi di 30 lapisan akhir ikut disesuaikan.

---

## 3. Kurva Pembelajaran Kontinu (6A → 6B)

![Kurva Pembelajaran Kontinu 6A ke 6B](../figures/exp6_learning_curves.png)

*Gambar 1 — Kurva Loss (kiri) dan Akurasi (kanan) dari 15 epoch Feature Extraction (6A) yang dilanjutkan 8 epoch Fine-Tuning (6B). Garis putus-putus menandai titik mulainya fine-tuning.*

Di Tahap 6A (Epoch 1–15), akurasi validasi langsung melompat dari 72,59% di Epoch 1 menjadi **81,68%** di Epoch 13 (`val_loss = 0,4584`). Selisih antara data latih dan validasi sangat tipis (**5,80%**: 86,34% vs 80,54%), tanda tidak ada *overfitting* berarti.

Begitu 30 lapisan terakhir dibuka di Tahap 6B dengan `lr = 1e-5`, kurva validasi kembali naik dari 81,68% menjadi **84,80%** dan *val loss* turun lagi ke **0,4220** di Epoch 5 fine-tuning. `EarlyStopping(patience=3)` lalu menghentikan pelatihan di Epoch 8 dan mengembalikan bobot terbaik dari Epoch 5 sebelum model sempat *overfit* berlebihan (gap akhir terjaga di **11,00%**).

---

## 4. Perbandingan Tahap 6A vs Tahap 6B

| Metrik (Test Resmi 718 Citra) | Exp 6A (Feature Extraction) | Exp 6B (Fine-Tuning) | Perubahan (6B vs 6A) |
| :--- | :---: | :---: | :---: |
| Train Accuracy (Akhir) | 86,34% | **95,80%** | +9,46% |
| Best Validation Accuracy | 81,68% (Ep 13) | **84,80%** (Ep 8 FT) | **+3,12%** |
| Best Validation Loss | 0,4584 (Ep 13) | **0,4220** (Ep 5 FT) | **-0,0364** |
| Generalization Gap (Akhir) | **5,80%** | 11,00% | +5,20% |
| Test Accuracy (Resmi 718) | 82,87% | **85,38%** | **+2,51% (+18 foto benar)** |
| Test Accuracy (Clean 705) | 82,98% | **85,25%** | **+2,27%** |
| Test Loss (Resmi 718) | 0,4768 | **0,4104** | **-0,0664** |
| Macro Precision | 0,8509 | **0,8672** | **+0,0163** |
| Macro Recall | 0,8386 | **0,8597** | **+0,0211** |
| Macro F1-Score | 0,8438 | **0,8629** | **+0,0191** |
| Weighted F1-Score | 0,8288 | **0,8533** | **+0,0245** |
| Waktu Pelatihan | 24,84 menit (15 ep) | **13,15 menit (8 ep)** | Total 37,99 menit |

---

## 5. Confusion Matrix dan Perubahan per Kelas

![Perbandingan Confusion Matrix 6A vs 6B](../figures/exp6_confusion_matrices.png)

*Gambar 2 — Confusion Matrix Test Resmi (718 foto): Exp 6A (kiri, 595 foto benar) dan Exp 6B (kanan, 613 foto benar).*

| Kelas | Support | Precision (6A → 6B) | Recall (6A → 6B) | F1-Score (6A → 6B) | Perubahan F1 |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `0Immature` | 115 | **95,45%** → 93,91% | 91,30% → **93,91%** | 0,9333 → **0,9391** | +0,0058 |
| `1PartiallyRipe` | 213 | 76,92% → **81,65%** | 79,81% → **83,57%** | 0,7834 → **0,8260** | **+0,0426** |
| `2FullyRipe` | 225 | 80,69% → **83,91%** | 83,56% → **85,78%** | 0,8210 → **0,8484** | **+0,0274** |
| `3OverRipe` | 102 | 83,15% → **83,52%** | 72,55% → **74,51%** | 0,7749 → **0,7876** | +0,0127 |
| `4Decayed` | 63 | 89,23% → **90,62%** | 92,06% → **92,06%** | 0,9062 → **0,9134** | +0,0072 |
| **Macro Average** | 718 | 85,09% → **86,72%** | 83,86% → **85,97%** | 0,8438 → **0,8629** | **+0,0191** |

Fine-tuning menaikkan F1-Score di **semua 5 kelas tanpa kecuali**. Perbaikan terbesar ada di pasangan yang selama ini paling susah dipisahkan:
- `1PartiallyRipe` (F1 naik dari 0,7834 ke **0,8260**) dan `2FullyRipe` (F1 naik dari 0,8210 ke **0,8484**). Kesalahan `1PartiallyRipe → 2FullyRipe` turun dari 31 ke 24 foto, dan `2FullyRipe → 1PartiallyRipe` turun dari 32 ke 26 foto (bandingkan dengan 80 foto salah di Baseline Exp 1).
- Kelas minoritas `4Decayed` terdeteksi **58 dari 63 foto (recall 92,1%, F1 0,9134)**, dan **tidak ada satu pun** buah busuk yang salah ditebak sebagai buah mentah atau matang sebagian.

---

## 6. Perbandingan Lengkap: Transfer Learning (Exp 6) vs CNN Scratch (Exp 1–5)

![Perbandingan Performa Exp 1 hingga Exp 6B](../figures/exp6_vs_scratch_comparison.png)

*Gambar 3 — Perbandingan Test Accuracy dan Macro F1-Score dari Eksperimen 1 sampai Eksperimen 6B.*

| Eksperimen | Arsitektur / Pengaturan | Input | Test Acc | Macro F1 | Test Loss | Catatan |
| :--- | :--- | :---: | :---: | :---: | :---: | :--- |
| Exp 1: Baseline | CNN 2-Conv (`lr=1e-3`) | 128×128 | 61,42% | 0,5920 | 1,1063 | Acuan awal, *overfit* tinggi |
| Exp 2: Augmentation | Baseline + Augmentasi | 128×128 | 52,09% | 0,4756 | 1,0827 | Gap turun, tapi warna matang kabur |
| Exp 3: Dropout (0,5) | Baseline + `Dropout(0,5)` | 128×128 | 64,07% | 0,6425 | 1,1470 | Terbaik di seri CNN dari nol |
| Exp 4: Batch Norm | Baseline + `BN` sebelum `ReLU` | 128×128 | 63,51% | 0,5860 | 1,0537 | Konvergen 3× lebih cepat, validasi goyang |
| Exp 5: LR Tuning (`1e-4`) | Baseline dengan `lr=0,0001` | 128×128 | 60,17% | 0,5896 | 0,9334 | Stabil, *Test Loss* scratch terbaik |
| Exp 6A: MobileNetV2 FE | *Backbone* beku (6.405 params) | 224×224 | 82,87% | 0,8438 | 0,4768 | Melampaui scratch +18,80% Acc |
| **Exp 6B: MobileNetV2 FT** | **Buka 30 layer akhir (`lr=1e-5`)** | **224×224** | **85,38%** | **0,8629** | **0,4104** | **Terbaik hingga Exp 6 (+21,31% atas Exp 3)** |

---

## 7. Analisis Kesalahan Visual (Model 6B)

![Analisis Visual Sampel Prediksi Exp 6B](../figures/exp6_error_analysis.png)

*Gambar 4 — Sampel prediksi model Exp 6B: baris atas (hijau) tebakan benar, baris bawah (merah) tebakan salah.*

Pada baris atas, `0Immature` (99,1%), `2FullyRipe` (98,8%), dan `4Decayed` (100,0%) ditebak dengan keyakinan sangat mantap. Yang menarik justru ada di baris bawah: seluruh 4 kesalahan (`2FullyRipe → 3OverRipe`, `3OverRipe → 4Decayed`, `1PartiallyRipe → 2FullyRipe`, dan `4Decayed → 3OverRipe`) hanya meleset **satu tingkat kelas bertetangga**. Secara visual pun foto-foto itu memang berada di area peralihan (misalnya tandan matang yang sebagian buahnya sudah rontok atau tandan lewat matang yang mulai menghitam kering).

---

## 8. Analisis Hasil dan Evaluasi Risiko

### 8.1 Tentang Feature Extraction (6A)
- **Dibanding Baseline Exp 1:** Akurasi uji naik **+21,45%** (61,42% → **82,87%**) dan Macro F1 naik **+25,18 poin** (0,5920 → **0,8438**), padahal cuma melatih 6.405 parameter selama 24,84 menit.
- **Overfitting:** Tidak terjadi, jarak latih–validasi hanya **5,80%**.
- **Kecocokan fitur ImageNet:** Pola tepi, tekstur duri, dan warna dari ImageNet ternyata sudah sangat membantu membedakan 5 kelas TBS. Namun karena lapisan dalamnya belum kenal detail khusus kulit buah sawit, kita tetap perlu lanjut ke 6B.

### 8.2 Tentang Fine-Tuning (6B) dan Keterbatasan Perbandingan
- **Mengapa 6B harus sesudah 6A?** Supaya *classifier head* sudah terlatih lebih dulu. Kalau *backbone* langsung dibuka saat bobot *head* masih acak, gradien besar di awal akan merusak bobot pralatih (*catastrophic forgetting*).
- **Mengapa `lr` diperkecil ke `1e-5`?** Agar penyesuaian 1,52 juta bobot *backbone* berjalan halus tanpa menghapus fitur dasar yang sudah bagus.
- **Apakah ada *overfitting* atau *catastrophic forgetting*?** Tidak ada *catastrophic forgetting* berkat `lr = 1e-5` dan pembekuan semua `BatchNormalization`. Gap memang naik dari 5,80% ke **11,00%**, tapi *val loss* tetap turun sehat sampai Epoch 5 (0,4220) dan dihentikan tepat waktu oleh `EarlyStopping`.
- **Apakah tambahan waktu latih sepadan?** Sangat sepadan. Cukup tambah **13,15 menit** (8 epoch), akurasi uji bertambah **+2,51%** (82,87% → **85,38%**) dan *Test Loss* turun dari 0,4768 ke **0,4104**.
- **Keterbatasan perbandingan dengan Exp 1–5:** Keunggulan lebih dari 21% memang terutama datang dari bobot pralatih ImageNet dan arsitektur `MobileNetV2` yang jauh lebih dalam. Namun secara jujur kita juga perlu mencatat dua faktor pendukung lain di Exp 6: resolusi input lebih besar (**224×224** vs **128×128** di Exp 1–5) dan pengacakan data penuh pada seluruh 3.286 foto latih (dibanding buffer 1.000 di Exp 1–5).

---

## 9. Kesimpulan

**Exp 6B (`MobileNetV2` Partial Fine-Tuning)** adalah model terbaik di seluruh rangkaian Eksperimen 1 sampai 6 dengan **Test Accuracy 85,38%**, **Macro F1 0,8629**, **Recall `4Decayed` 92,06%**, dan **Test Loss 0,4104** — sudah memenuhi target utama yang ditetapkan di Problem Statement (Acc ≥ 85%, Macro F1 ≥ 0,80, Recall `4Decayed` ≥ 70%) dengan ukuran model yang tetap ringan.
