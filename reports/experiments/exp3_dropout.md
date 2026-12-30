# Experiment 3 — CNN + Dropout

**Nama:** Akmal Goldi Bazarghan | **NIM:** 23106050028  
**Proyek:** Klasifikasi Tingkat Kematangan TBS Kelapa Sawit  
**Tahap:** 2 — Model Development (Eksperimen 3 dari 5 CNN from Scratch)  
**Arsitektur:** Baseline CNN + Dropout pada lapisan `Dense(128)` (8.408.773 parameter)  
**Variasi Diuji:** Dropout rate `0,0` (Baseline), `0,2`, `0,3`, dan `0,5`

---

## 1. Latar Belakang dan Tujuan

Di Eksperimen 1 kita melihat bahwa hampir seluruh bobot Baseline CNN (**99,76% atau 8.388.736 dari 8.408.773 parameter**) berkumpul di lapisan `Dense(128)`. Akibatnya, neuron di lapisan itu mudah saling bergantung (*co-adaptation*) dan menghafal data latih sampai 100% sementara validasi tertahan di 66,48%.

Di Eksperimen 3, kita menguji penambahan **Dropout** tepat di lapisan `Dense(128)`. Saat proses latihan, sebagian neuron dimatikan secara acak agar neuron lain terpaksa ikut belajar pola yang berguna. Data latih dibiarkan murni tanpa augmentasi (persis seperti Eksperimen 1) supaya dampak Dropout tidak tercampur dengan teknik lain. Empat nilai *dropout rate* dibandingkan: **0,0 (Baseline)**, **0,2**, **0,3**, dan **0,5**.

---

## 2. Arsitektur dan Pengaturan Uji

Layer `Dropout(rate)` diletakkan tepat sesudah `Dense(128, activation='relu')` dan sebelum layer output `Dense(5, activation='softmax')`:

| No | Layer | Output Shape | Keterangan | Parameter |
| :---: | :--- | :---: | :--- | ---: |
| 0 | `InputLayer` | `(None, 128, 128, 3)` | Citra RGB 128×128, skala 0–1 | 0 |
| 1 | `Conv2D` (`conv1`) | `(None, 128, 128, 32)` | 32 filter 3×3, `padding='same'`, ReLU | 896 |
| 2 | `MaxPooling2D` (`pool1`) | `(None, 64, 64, 32)` | Pool 2×2 | 0 |
| 3 | `Conv2D` (`conv2`) | `(None, 64, 64, 64)` | 64 filter 3×3, `padding='same'`, ReLU | 18.496 |
| 4 | `MaxPooling2D` (`pool2`) | `(None, 32, 32, 64)` | Pool 2×2 | 0 |
| 5 | `Flatten` (`flatten`) | `(None, 65536)` | Meratakan fitur 32×32×64 | 0 |
| 6 | `Dense` (`dense1`) | `(None, 128)` | 128 unit (99,76% bobot di sini), ReLU | 8.388.736 |
| 7 | `Dropout` (`dropout`) | `(None, 128)` | Aktif saat latihan (`0,2` / `0,3` / `0,5`) | **0** |
| 8 | `Dense` (`output`) | `(None, 5)` | 5 kelas, Softmax | 645 |

Karena Dropout tidak punya bobot latih, jumlah parameter keempat model sama persis (**8.408.773 parameter**). Pengaturan lainnya juga seragam: data latih bersih (3.286 foto, tanpa augmentasi), data validasi (704 foto), data uji resmi (718 foto), data uji bersih (705 foto), Adam `lr = 0.001`, *batch size* 32, 30 epoch, dan `seed = 42` yang direset sebelum tiap model dilatih.

| Model | Rate | Neuron Aktif per Step | Peran |
| :--- | :---: | :---: | :--- |
| Baseline CNN | 0,0 | 128 / 128 (100%) | Acuan tanpa regularisasi |
| CNN + Dropout 0,2 | 0,2 | ~102 / 128 (80%) | Uji regularisasi ringan |
| CNN + Dropout 0,3 | 0,3 | ~90 / 128 (70%) | Uji regularisasi sedang |
| CNN + Dropout 0,5 | 0,5 | ~64 / 128 (50%) | Uji regularisasi standar untuk *dense layer* |

---

## 3. Perbandingan Hasil 4 Skenario

Evaluasi dilakukan memakai *checkpoint* dengan `val_loss` terendah pada 718 foto uji resmi:

| Metrik | Baseline (0,0) | Dropout 0,2 | Dropout 0,3 | Dropout 0,5 | Selisih (0,5 vs Baseline) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| Test Accuracy (Resmi 718) | 61,42% | 55,85% | 56,55% | **64,07%** | **+2,65%** |
| Test Accuracy (Clean 705) | 61,42% | 56,17% | 56,60% | **63,83%** | **+2,41%** |
| Macro F1-Score | 0,5920 | 0,5366 | 0,4906 | **0,6425** | **+0,0505** |
| Weighted F1-Score | 0,6054 | 0,5474 | 0,5523 | **0,6419** | **+0,0365** |
| Macro Precision | 0,6438 | 0,6388 | 0,5659 | **0,6834** | **+0,0396** |
| Macro Recall | 0,5773 | 0,5167 | 0,4956 | **0,6198** | **+0,0425** |
| Test Loss (Resmi) | 1,1063 | 1,1088 | **1,0489** | 1,1470 | +0,0407 |
| Best Val Loss | 1,1547 (Ep 13) | 1,1497 (Ep 11) | **1,0761 (Ep 13)** | 1,1380 (Ep 21) | -0,0167 |
| Final Train Loss | 0,0005 | 0,0150 | 0,0340 | **0,0849** | +0,0844 |
| Final Val Loss | 2,0714 | 1,9875 | 1,7604 | **1,4608** | **-0,6106** |
| Final Train Acc | 100,00% | 99,57% | 99,03% | **97,53%** | -2,47% |
| Final Val Acc | 66,48% | 62,22% | 61,93% | **65,06%** | -1,42% |
| Generalization Gap | 33,52% | 37,36% | 37,09% | **32,48%** | **-1,04%** |
| Durasi Training | 25,06 menit | 20,21 menit | 19,12 menit | 18,77 menit | ~19–25 menit |

Dari tabel terlihat jelas bahwa **Dropout 0,5** menjadi varian terbaik. Akurasi uji naik dari 61,42% menjadi **64,07%** (460 dari 718 foto benar, bertambah 19 foto dibanding Baseline) dan **Macro F1 naik 5,05 poin** dari 0,5920 menjadi **0,6425**.

---

## 4. Kurva Pembelajaran dan Generalization Gap

![Kurva Pembelajaran Seluruh Varian Dropout](../figures/exp3_learning_curves_all.png)

*Gambar 1 — Perbandingan Training Loss, Validation Loss, Training Accuracy, dan Validation Accuracy untuk Baseline (0,0) dan Dropout (0,2; 0,3; 0,5) selama 30 epoch.*

![Dinamika Generalization Gap](../figures/exp3_gap_comparison.png)

*Gambar 2 — Perubahan jarak akurasi latih dan validasi (Train Acc minus Val Acc) sepanjang 30 epoch.*

Ada dua hal menarik di grafik ini:
1. Pada Dropout 0,5 (garis merah), *train loss* tidak lagi mendekati nol (berakhir di 0,0849, akurasi latih 97,53%), sedangkan lonjakan *val loss* di akhir latihan tertahan di **1,4608** (turun jauh dibanding 2,0714 pada Baseline). Titik *best val loss* juga bertahan lebih lama sampai **Epoch 21** (Baseline sudah berbalik naik sejak Epoch 13).
2. Mengapa Dropout 0,2 dan 0,3 malah lebih jelek dan jaraknya lebih lebar (37%)? Karena di lapisan `Dense(128)` yang menampung 8,39 juta parameter, mematikan 20% atau 30% neuron masih menyisakan 90 sampai 102 neuron aktif. Sisa neuron itu tetap cukup banyak untuk menghafal 3.286 foto latih (akurasi latih masih >99%), sementara sedikit gangguan acak membuat kurva validasinya goyang di sekitar 62%. Baru ketika separuh neuron dimatikan di **rate 0,5**, ketergantungan antar-neuron benar-benar terputus.

---

## 5. Performa per Kelas dan Confusion Matrix

Karena dataset kita tidak seimbang (rasio 3,62:1), evaluasi dilaporkan dengan dua rata-rata: **Macro Average** (bobot tiap kelas sama rata agar kelas minoritas tidak tertutupi) dan **Weighted Average** (tertimbang sesuai jumlah sampel).

| Kelas | Support | Precision (0,0 → 0,5) | Recall (0,0 → 0,5) | F1-Score (0,0 → 0,5) | Selisih F1 |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `0Immature` | 115 | 71,67% → **82,35%** | **74,78%** → 60,87% | **0,7319** → 0,7000 | -0,0319 |
| `1PartiallyRipe` | 213 | 53,27% → **55,40%** | **80,28%** → 74,65% | **0,6404** → 0,6360 | -0,0044 |
| `2FullyRipe` | 225 | **68,00%** → 66,99% | 52,89% → **61,33%** | 0,5950 → **0,6404** | **+0,0454** |
| `3OverRipe` | 102 | 60,66% → **61,96%** | 36,27% → **55,88%** | 0,4540 → **0,5876** | **+0,1336** |
| `4Decayed` | 63 | 68,29% → **75,00%** | 44,44% → **57,14%** | 0,5385 → **0,6486** | **+0,1101** |
| **Macro Average** | 718 | 64,38% → **68,34%** | 57,73% → **61,98%** | 0,5920 → **0,6425** | **+0,0505** |
| **Weighted Average** | 718 | 63,20% → **66,00%** | 61,42% → **64,07%** | 0,6054 → **0,6419** | **+0,0365** |

Walaupun recall `1PartiallyRipe` turun tipis dari 80,28% ke 74,65%, ini justru pertanda baik. Di Baseline, model sering asal membuang tebakan yang ragu ke `1PartiallyRipe` (presisinya cuma 53,27%). Dengan Dropout 0,5, bias itu berkurang, presisi `0Immature` naik ke **82,35%**, dan tiga kelas yang sebelumnya lemah naik bersamaan: `2FullyRipe` (+8,44% recall), `3OverRipe` (**+19,61% recall**), dan `4Decayed` (**+12,70% recall**).

![Perbandingan Confusion Matrix 4 Varian](../figures/exp3_confusion_matrices.png)

*Gambar 3 — Perbandingan Confusion Matrix keempat model pada 718 foto uji resmi.*

![Confusion Matrix Model Terbaik Dropout 0.5](../figures/exp3_best_confusion_matrix.png)

*Gambar 4 — Confusion Matrix detail untuk CNN + Dropout 0,5 (460 dari 718 foto benar).*

| Aktual \ Prediksi | `0Immature` | `1PartiallyRipe` | `2FullyRipe` | `3OverRipe` | `4Decayed` | Total Aktual |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| **`0Immature`** | **70** | 23 | 12 | 6 | 4 | 115 |
| **`1PartiallyRipe`** | 6 | **159** | 38 | 8 | 2 | 213 |
| **`2FullyRipe`** | 5 | **73** | **138** | 9 | 0 | 225 |
| **`3OverRipe`** | 0 | 28 | 11 | **57** | 6 | 102 |
| **`4Decayed`** | 4 | 4 | 7 | 12 | **36** | 63 |
| **Total Prediksi** | 85 | 287 | 206 | 92 | 48 | 718 |

Ringkasan membaca Confusion Matrix:
- **Kelas paling mudah dikenali:** `1PartiallyRipe` punya jumlah tangkapan benar terbanyak (159/213, recall 74,65%), sedangkan `0Immature` paling bersih tebakannya (presisi 82,35%).
- **Pasangan paling sering tertukar:** `2FullyRipe` menjadi `1PartiallyRipe` sebanyak **73 dari 225 foto (32,4%)**.
- **Perubahan dari Baseline:** Kesalahan `3OverRipe → 1PartiallyRipe` turun dari 43 menjadi 28 foto, dan `2FullyRipe → 1PartiallyRipe` turun dari 80 menjadi 73 foto.
- **Dampak Dropout per kelas:** Meningkatkan performa pada tiga kelas yang sebelumnya rendah (`3OverRipe`: 37 → 57 benar, `4Decayed`: 28 → 36 benar, `2FullyRipe`: 119 → 138 benar).

---

## 6. Analisis Kesalahan Visual

![Analisis Visual Sampel Prediksi Dropout 0.5](../figures/exp3_error_analysis.png)

*Gambar 5 — Sampel prediksi Dropout 0,5: baris atas (hijau) adalah tebakan tepat, baris bawah (merah) adalah tebakan meleset.*

Pada foto dengan pencahayaan merata, model bisa menebak dengan sangat yakin, misalnya `0Immature` (100,0%) dan `2FullyRipe` (99,9%). Sebaliknya, empat kasus salah di baris bawah memperlihatkan batas model CNN 2-layer: buah `2FullyRipe` di bawah bayangan terlihat gelap seperti `1PartiallyRipe` (65,9%), `3OverRipe` yang brondolannya banyak rontok mirip `4Decayed` (68,7%), `1PartiallyRipe` dengan banyak brondolan oranye di tanah memicu tebakan `2FullyRipe` (84,1%), dan `4Decayed` yang menghitam kering tertukar dengan `0Immature` (79,6%).

---

## 7. Interpretasi Pengaruh Dropout

1. **Apakah Dropout menurunkan *training accuracy*?** Ya, turun wajar dari 100,00% ke 97,53% (Dropout 0,5), tanda hafalan murni mulai berkurang.
2. **Apakah *validation accuracy* naik?** Validasi akhir di 65,06% (Baseline 66,48%), tetapi naik lebih stabil hingga Epoch 30.
3. **Apakah *validation loss* lebih stabil?** Ya, lonjakan akhir berkurang dari 2,0714 menjadi 1,4608 (-29,5%).
4. **Apakah jarak latih–validasi mengecil?** Pada Dropout 0,5, gap akhir mengecil tipis dari 33,52% ke 32,48% dan cenderung paling rendah sepanjang pelatihan.
5. **Apakah performa uji naik?** Ya, akurasi uji naik ke **64,07%** (+2,65%) dan Macro F1 naik ke **0,6425** (+5,05 poin).
6. **Apakah Dropout terlalu kuat sampai memicu *underfitting*?** Tidak. Akurasi latih masih 97,53% dan hasil ujinya justru paling tinggi. Justru rate 0,2 dan 0,3 yang terlalu lemah untuk lapisan `Dense(128)` sebesar 8,39 juta parameter.

---

## 8. Kesimpulan

Penambahan `Dropout(0.5)` di lapisan `Dense(128)` memperbaiki performa CNN dari nol ke **Test Accuracy 64,07%** dan **Macro F1 0,6425**, terutama karena deteksi kelas `3OverRipe` dan `4Decayed` membaik jauh.

Langkah selanjutnya adalah **Eksperimen 4 (CNN + Batch Normalization)** untuk melihat apakah menormalkan aktivasi di tiap *mini-batch* bisa mempercepat proses konvergensi dan menstabilkan pelatihan.
