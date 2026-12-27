# Experiment 4 — CNN + Batch Normalization

**Nama:** Akmal Goldi Bazarghan | **NIM:** 23106050028  
**Proyek:** Klasifikasi Tingkat Kematangan TBS Kelapa Sawit  
**Tahap:** 2 — Model Development (Eksperimen 4 dari 5 CNN from Scratch)  
**Arsitektur:** Baseline CNN + Batch Normalization sebelum `ReLU` di 3 titik (8.409.669 parameter)  
**Pengaturan Utama:** Input 128×128 RGB, Adam (`lr = 0.001`), batch size 32, 30 epoch, seed 42

---

## 1. Tujuan Eksperimen

Pada Eksperimen 1, Baseline CNN butuh waktu cukup lama untuk mulai konvergen: akurasi latih baru menembus 90% di Epoch 15 dan *best validation loss* (1,1547) baru tercapai di Epoch 13.

Di Eksperimen 4, kita menyisipkan **Batch Normalization (BN)** pada arsitektur Baseline tanpa mengubah jumlah filter, neuron, maupun data latih (tanpa augmentasi dan tanpa dropout). Kita ingin menguji apakah menormalkan aktivasi di dalam jaringan bisa mempercepat laju belajar, menstabilkan kurva pelatihan, dan memperbaiki hasil di data uji.

---

## 2. Arsitektur dan Posisi Batch Normalization

`BatchNormalization()` dipasang tepat sesudah operasi linear (`Conv2D` atau `Dense`) dan tepat sebelum aktivasi `ReLU()` di ketiga blok jaringan:

| No | Layer | Output Shape | Keterangan | Parameter |
| :---: | :--- | :---: | :--- | ---: |
| 0 | `InputLayer` | `(None, 128, 128, 3)` | Citra RGB 128×128, skala 0–1 | 0 |
| 1 | `Conv2D` (`conv1`) | `(None, 128, 128, 32)` | 32 filter 3×3, `padding='same'` | 896 |
| 2 | `BatchNormalization` (`bn1`) | `(None, 128, 128, 32)` | 64 trainable, 64 non-trainable | **128** |
| 3 | `ReLU` (`relu1`) | `(None, 128, 128, 32)` | Aktivasi sesudah BN | 0 |
| 4 | `MaxPooling2D` (`pool1`) | `(None, 64, 64, 32)` | Pool 2×2 | 0 |
| 5 | `Conv2D` (`conv2`) | `(None, 64, 64, 64)` | 64 filter 3×3, `padding='same'` | 18.496 |
| 6 | `BatchNormalization` (`bn2`) | `(None, 64, 64, 64)` | 128 trainable, 128 non-trainable | **256** |
| 7 | `ReLU` (`relu2`) | `(None, 64, 64, 64)` | Aktivasi sesudah BN | 0 |
| 8 | `MaxPooling2D` (`pool2`) | `(None, 32, 32, 64)` | Pool 2×2 | 0 |
| 9 | `Flatten` (`flatten`) | `(None, 65536)` | Meratakan fitur 32×32×64 | 0 |
| 10 | `Dense` (`dense1`) | `(None, 128)` | 128 unit linear | 8.388.736 |
| 11 | `BatchNormalization` (`bn3`) | `(None, 128)` | 256 trainable, 256 non-trainable | **512** |
| 12 | `ReLU` (`relu3`) | `(None, 128)` | Aktivasi sesudah BN | 0 |
| 13 | `Dense` (`output`) | `(None, 5)` | 5 kelas, Softmax | 645 |

Total bobot bertambah sedikit sebanyak **896 parameter** dari Baseline menjadi **8.409.669 parameter** (8.409.221 bisa dilatih, ditambah 448 parameter non-latih untuk menyimpan `moving_mean` dan `moving_variance` saat inferensi). Semua pengaturan data dan training lainnya identik dengan Baseline (data latih bersih 3.286 foto, validasi 704 foto, uji resmi 718 foto, uji bersih 705 foto, Adam `lr = 0.001`, *batch size* 32, 30 epoch, `seed = 42`).

---

## 3. Tabel Hasil: Baseline CNN vs CNN + Batch Normalization

Perbandingan lengkap antara Baseline CNN dan CNN + Batch Normalization pada Test Resmi (718 foto):

| Metrik / Konfigurasi | Baseline CNN (Exp 1) | CNN + Batch Norm (Exp 4) | Selisih (Delta) |
| :--- | :---: | :---: | :---: |
| Train Accuracy (Epoch 30) | **100,00%** | 99,39% | -0,61% |
| Validation Accuracy (Checkpoint `val_loss`) | 58,95% (Ep 13) | **61,79%** (Ep 6) | **+2,84%** |
| Validation Accuracy (Puncak, tidak disimpan) | **67,19%** (Ep 20) | 61,79% (Ep 6) | -5,40% |
| Validation Accuracy (Epoch 30) | **66,48%** | 58,38% | -8,10% |
| Test Accuracy (Resmi 718) | 61,42% | **63,51%** | **+2,09%** |
| Test Accuracy (Clean 705) | 61,42% | **63,12%** | **+1,70%** |
| Macro Precision | 0,6438 | **0,6980** | **+0,0542** |
| Macro Recall | **0,5773** | 0,5767 | -0,0006 |
| Macro F1-Score | **0,5920** | 0,5860 | -0,0060 |
| Weighted F1-Score | 0,6054 | **0,6128** | **+0,0074** |
| Train Loss (Epoch 30) | **0,0005** | 0,0253 | +0,0248 |
| Validation Loss (Best) | 1,1547 (Ep 13) | **1,0739 (Ep 6)** | **-0,0808** |
| Validation Loss (Epoch 30) | 2,0714 | **1,8918** | -0,1796 |
| Test Loss (Resmi 718) | 1,1063 | **1,0537** | **-0,0526** |
| Generalization Gap (Epoch 30) | **33,52%** | 41,01% | +7,49% |
| Epoch Capai Train Acc ≥ 90% | Epoch 15 | **Epoch 5** | **3× lebih cepat** |
| Training Time | **25,06 menit** (1.503,3 s) | 32,39 menit (1.943,6 s) | +7,33 menit |
| Jumlah Parameter | 8.408.773 | **8.409.669** (448 non-trainable) | +896 |
| Batch Size | 32 | 32 | Sama |
| Learning Rate | `0.001` | `0.001` | Sama |
| Epoch | 30 | 30 | Sama |
| Posisi BN | Tidak ada | Sesudah `Conv2D`/`Dense`, sebelum `ReLU` | 3 titik (`bn1`, `bn2`, `bn3`) |
| Optimizer | Adam | Adam | Sama |

---

## 4. Kurva Pembelajaran: Cepat di Awal, Goyang di Akhir

![Perbandingan Kurva Loss dan Akurasi Exp 1 vs Exp 4](../figures/exp4_learning_curve.png)

*Gambar 1 — Perbandingan Loss (kiri) dan Akurasi (kanan) antara Baseline (garis putus-putus) dan CNN + Batch Normalization (garis solid) selama 30 epoch.*

Grafik di atas terbagi menjadi dua fase yang kontras:

1. **Epoch 1 sampai 6 (belajar jauh lebih cepat):** Di Epoch 1 saja, akurasi latih langsung mulai di 60,13% (Baseline 49,36%). Model mencapai akurasi latih 80% di Epoch 4 (Baseline Epoch 13), tembus 90% di **Epoch 5** (Baseline Epoch 15), dan meraih *best validation loss* **1,0739 di Epoch 6** (7 epoch lebih awal daripada Baseline 1,1547 di Epoch 13). Saat bobot dicek, nilai `moving_var` pada `bn3` di atas `dense1` mencapai 416,96, menandakan sebelumnya rentang nilai aktivasi di lapisan itu memang sangat lebar dan BN langsung merapikannya.
2. **Epoch 7 sampai 30 (overfit cepat dan validasi naik turun):** Karena tidak didampingi Dropout atau augmentasi, akurasi latih lewat 96,7% sejak Epoch 7 dan terus menghafal sampai 99,39%. Sementara itu, *validation loss* naik turun tajam antara 1,40 hingga 7,2559 di Epoch 28. Penyebab tambahannya ada di pipeline data: BN menghitung rata-rata dan varians per *mini-batch* (`batch_size=32`), padahal urutan data latih tersusun berblok per kelas dengan ukuran buffer pengacakan 1.000. Akibatnya, komposisi kelas antar-batch bergeser dari awal ke akhir epoch, ikut menggoyangkan statistik rata-rata BN saat validasi.

---

## 5. Performa Test Set dan Confusion Matrix

![Confusion Matrix CNN + Batch Normalization](../figures/exp4_confusion_matrix.png)

*Gambar 2 — Confusion Matrix CNN + Batch Normalization dari checkpoint terbaik Epoch 6 pada 718 foto uji (456 foto benar).*

| Kelas | Support | Precision (Exp 1 → Exp 4) | Recall (Exp 1 → Exp 4) | F1-Score (Exp 1 → Exp 4) | Selisih F1 |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `0Immature` | 115 | **71,67%** → 67,63% | 74,78% → **81,74%** | 0,7319 → **0,7402** | **+0,0083** |
| `1PartiallyRipe` | 213 | 53,27% → **68,33%** | **80,28%** → 57,75% | **0,6404** → 0,6260 | -0,0144 |
| `2FullyRipe` | 225 | **68,00%** → 56,55% | 52,89% → **84,44%** | 0,5950 → **0,6774** | **+0,0824** |
| `3OverRipe` | 102 | 60,66% → **81,48%** | **36,27%** → 21,57% | **0,4540** → 0,3411 | -0,1129 |
| `4Decayed` | 63 | 68,29% → **75,00%** | **44,44%** → 42,86% | 0,5385 → **0,5455** | **+0,0070** |
| **Macro Average** | 718 | 64,38% → **69,80%** | **57,73%** → 57,67% | **0,5920** → 0,5860 | -0,0060 |
| **Weighted Avg** | 718 | 63,20% → **66,98%** | 61,42% → **63,51%** | 0,6054 → **0,6128** | **+0,0074** |

| Aktual \ Prediksi | `0Immature` | `1PartiallyRipe` | `2FullyRipe` | `3OverRipe` | `4Decayed` | Total Aktual |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| **`0Immature`** | **94** | 6 | 13 | 1 | 1 | 115 |
| **`1PartiallyRipe`** | 16 | **123** | 72 | 2 | 0 | 213 |
| **`2FullyRipe`** | 15 | 20 | **190** | 0 | 0 | 225 |
| **`3OverRipe`** | 11 | 27 | 34 | **22** | 8 | 102 |
| **`4Decayed`** | 3 | 4 | 27 | 2 | **27** | 63 |
| **Total Prediksi** | 139 | 180 | **336** | 27 | 36 | 718 |

![Analisis Sampel Prediksi CNN + Batch Normalization](../figures/exp4_error_analysis.png)

*Gambar 3 — Contoh prediksi Exp 4: baris atas (hijau) tebakan benar, baris bawah (merah) tebakan salah.*

Menariknya, arah bias model berubah total dari Baseline. Jika Baseline berat ke `1PartiallyRipe`, *checkpoint* Epoch 6 di Exp 4 justru banyak mengarahkan tebakan ke **`2FullyRipe` (336 dari 718 foto atau 46,8%)**. Efek bagusnya, deteksi `2FullyRipe` melonjak ke **190 dari 225 foto (recall 84,44%, F1 0,6774)** dan `0Immature` naik ke **94 dari 115 foto (F1 0,7402)**. Efek kurangnya, 72 foto `1PartiallyRipe`, 34 foto `3OverRipe`, dan 27 foto `4Decayed` ikut terseret ke `2FullyRipe`, membuat recall `3OverRipe` turun ke 21,57% walau presisinya sangat tinggi (81,48%).

---

## 6. Analisis Mendalam Pengaruh Batch Normalization

1. **Apa fungsi Batch Normalization dalam CNN?** Menormalkan nilai keluaran sementara tiap layer pada satu *mini-batch* agar berpusat di nol dengan varians satu sebelum masuk ke `ReLU`, lalu menyesuaikan skalanya kembali lewat `gamma` dan `beta`.
2. **Mengapa BN membantu proses training?** Distribusi nilai antar-layer tidak lagi melonjak-lonjak saat bobot berubah (*internal covariate shift* berkurang), sehingga gradien mengalir lebih mulus dan bobot lebih cepat menemukan arah turun loss.
3. **Di mana BN dipasang?** Tepat sesudah `Conv2D(32)`, `Conv2D(64)`, dan `Dense(128)`, tepat sebelum masing-masing layer `ReLU` (`bn1`, `bn2`, `bn3`).
4. **Bagaimana perubahan *training loss*?** Turun jauh lebih curam di awal: di Epoch 5 sudah 0,2698, sedangkan Baseline masih 1,0882.
5. **Bagaimana perubahan *validation loss*?** Nilai terbaiknya lebih rendah (**1,0739** dibanding 1,1547), tapi sesudah Epoch 6 kurvanya berosilasi keras sampai 7,2559 karena tidak ada regularisasi tambahan dan ada pergeseran komposisi *mini-batch*.
6. **Apakah *convergence* lebih cepat?** Ya, sekitar **3× lebih cepat** (90% akurasi latih di Epoch 5 vs Epoch 15, dan *best val loss* di Epoch 6 vs Epoch 13).
7. **Bagaimana *train–validation gap*?** Di titik terbaik Epoch 6 jaraknya 32,79% (94,58% vs 61,79%), lalu melebar jadi **41,01%** di Epoch 30 karena validasi goyang sementara latihan terus menghafal.
8. **Bagaimana perubahan precision, recall, dan F1-score?** Macro Precision naik ke **69,80%** (+5,42 poin) dan Weighted F1 naik ke **0,6128**. Macro Recall hampir tetap (57,67% vs 57,73%) dan Macro F1 turun tipis ke 0,5860 (-0,0060) gara-gara turunnya recall `3OverRipe`.
9. **Kelas apa yang paling banyak naik?** **`2FullyRipe`** (recall naik dari 52,89% ke **84,44%**, F1 dari 0,5950 ke **0,6774**), diikuti `0Immature` (F1 0,7402) dan `4Decayed` (F1 0,5455).
10. **Kelas apa yang masih paling banyak salah?** **`3OverRipe`** hanya 22 dari 102 foto yang tertangkap (34 salah ke `2FullyRipe`, 27 ke `1PartiallyRipe`), plus 72 foto `1PartiallyRipe` yang tertukar menjadi `2FullyRipe`.
11. **Apakah BN meningkatkan performa di *test set*?** Ya dari sisi akurasi dan kalibrasi: Test Accuracy naik **+2,09%** (61,42% → **63,51%**) dan Test Loss turun menjadi **1,0537** (paling rendah dibanding model terpilih Exp 1–3; hanya varian Dropout 0,3 di Exp 3 yang sedikit lebih rendah di 1,0489).
12. **Apa kesimpulan pengaruh BN pada CNN kita?** BN sangat kuat untuk mempercepat laju belajar dan menurunkan *test loss*, tapi **bukan pengganti regularisasi**. Tanpa Dropout, model justru makin cepat masuk ke fase *overfitting*.

---

## 7. Kesimpulan

Batch Normalization mempercepat pelatihan **3× lipat** (titik optimal di Epoch 6), menaikkan Test Accuracy ke **63,51%**, dan menurunkan Test Loss ke **1,0537**. Meski begitu, akurasi total dan keseimbangan antar-kelasnya masih kalah tipis dibanding Exp 3 (`Dropout 0,5`: 64,07% Acc, 0,6425 Macro F1) karena kurva validasi berosilasi tanpa regularisasi.

Berikutnya di **Eksperimen 5**, kita menguji **Learning-Rate Tuning** (`0,00001`, `0,0001`, `0,001`, `0,01`) untuk melihat bagaimana ukuran langkah optimasi memengaruhi kestabilan dan kecepatan belajar CNN dasar.
