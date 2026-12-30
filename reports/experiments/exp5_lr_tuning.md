# Experiment 5 — CNN + Learning-Rate Tuning

**Nama:** Akmal Goldi Bazarghan | **NIM:** 23106050028  
**Proyek:** Klasifikasi Tingkat Kematangan TBS Kelapa Sawit  
**Tahap:** 2 — Model Development (Eksperimen 5 dari 5 CNN from Scratch)  
**Arsitektur:** Baseline CNN (identik dengan Exp 1, 8.408.773 parameter)  
**Variasi Diuji:** Optimizer Adam dengan *learning rate* `0.00001`, `0.0001`, `0.001` (kontrol), dan `0.01`

---

## 1. Tujuan dan Rancangan Uji

Di Eksperimen 5, kita ingin melihat seberapa besar pengaruh *learning rate* pada optimizer Adam terhadap kecepatan belajar, kestabilan kurva, dan hasil uji model. Semua pengaturan lain dijaga sama persis dengan Eksperimen 1 (`Baseline CNN` 8.408.773 parameter, resolusi 128×128×3, *batch size* 32, 30 epoch, `seed = 42`, tanpa augmentasi, tanpa dropout, tanpa BN) agar efek ukuran langkah pembaruan bobot terlihat murni.

Empat nilai *learning rate* yang diuji:
1. `0.00001` (`1e-5`) — sangat kecil
2. `0.0001` (`1e-4`) — kecil
3. `0.001` (`1e-3`) — standar Adam (menggunakan hasil Baseline Exp 1 sebagai kontrol)
4. `0.01` (`1e-2`) — besar

Nilai `0.1` tidak dimasukkan karena pada Adam sering membuat pelatihan langsung tidak stabil.

---

## 2. Tabel Hasil Utama (4 Variasi Learning Rate)

Pada tabel berikut, `Best Epoch` menunjukkan epoch dengan *validation loss* terendah tempat *checkpoint* model disimpan dan diuji pada 718 foto uji resmi:

| LR (Adam) | Best Train Acc | Best Val Acc | Test Acc (Resmi) | Best Epoch (`val_loss`) | Waktu Training | Observasi |
| :--- | :---: | :---: | :---: | :---: | :---: | :--- |
| `0.00001` | 53,65% (Ep 30) | 44,03% (Ep 25) | 44,29% | Epoch 30 (`1,2904`) | 13,22 menit | Belajar terlalu lambat (*underfitting* berat), 30 epoch belum cukup. |
| `0.0001` | 82,90% (Ep 30) | 57,67% (Ep 30) | 60,17% | Epoch 30 (**`0,9956`**) | 12,63 menit | Paling stabil, tidak mengalami *overfitting* tajam, *Test Loss* terbaik (`0,9334`). |
| `0.001` | **100,00%** (Ep 27) | **67,19%** (Ep 20) | **61,42%** | Epoch 13 (`1,1547`) | 25,06 menit | Akurasi checkpoint validasi (`58,95%`) & uji tertinggi dalam 30 epoch, tapi *overfit* sesudah Ep 13. |
| `0.01` | 46,35% (Ep 1) | 29,83% (Ep 1) | 29,67% | Epoch 28 (`1,5176`) | 12,46 menit | Gagal konvergen (*dying ReLU*), semua foto ditebak sebagai `1PartiallyRipe`. |

### Ringkasan Metrik Lengkap (Test Resmi 718 & Test Bersih 705)

| Metrik | LR `0.00001` | LR `0.0001` | LR `0.001` (Baseline) | LR `0.01` |
| :--- | :---: | :---: | :---: | :---: |
| Test Accuracy (Resmi 718) | 44,29% | 60,17% | **61,42%** | 29,67% |
| Test Accuracy (Clean 705) | 44,40% | 59,86% | **61,42%** | 30,07% |
| Test Loss (Resmi 718) | 1,2606 | **0,9334** | 1,1063 | 1,5208 |
| Macro Precision | 0,4643 | **0,6767** | 0,6438 | 0,0593 |
| Macro Recall | 0,3480 | 0,5727 | **0,5773** | 0,2000 |
| Macro F1-Score | 0,3163 | 0,5896 | **0,5920** | 0,0915 |
| Weighted F1-Score | 0,3859 | 0,5906 | **0,6054** | 0,1357 |
| Final Train Loss (Ep 30) | 1,2120 | 0,4774 | **0,0005** | 1,5457 |
| Final Val Loss (Ep 30) | 1,2904 | **0,9956** | 2,0714 | 1,5176 |
| Generalization Gap (Ep 30) | 10,19% | 25,23% | 33,52% | -5,67% (kolaps) |
| Loss Slope (Ep 1 → 10) | -0,0115 / ep | -0,0181 / ep | **-0,0572 / ep** | -0,0683 (jatuh kolaps Ep 1→2) |
| Val Loss Std Dev | 0,0798 | 0,2116 | 0,2823 | 0,0088 (datar konstan) |

---

## 3. Membaca Kurva Pembelajaran

![Kurva Pembelajaran 4 Learning Rate](../figures/exp5_learning_curves_all.png)

*Gambar 1 — Perbandingan Training Loss, Validation Loss, Training Accuracy, dan Validation Accuracy keempat nilai learning rate selama 30 epoch.*

Keempat kurva memperlihatkan perilaku yang sangat berbeda satu sama lain:

- **LR terlalu kecil (`0.00001`, garis ungu):** Kemiringan turun *train loss* cuma **-0,0115 per epoch** (dari 1,5448 di Epoch 1 baru sampai 1,2120 di Epoch 30). Setelah 30 epoch penuh, akurasi latih baru 53,65% dan validasi 44,03%. Karena langkah pembaruannya terlalu kecil, model keburu berhenti sebelum menemukan batas antar kelas yang baik.
- **LR terlalu besar (`0.01`, garis merah):** Pada Epoch 1 akurasi latih masih 46,35% (*loss* 2,16), lalu langsung jatuh ke 23,37% di Epoch 2 dan macet di sekitar 24% sampai akhir. Gradien awal yang terlalu besar melempar neuron `ReLU` ke area mati (*dying ReLU*), sehingga dari Epoch 1 sampai 30 akurasi validasi membeku persis di **29,83%** (210/704 foto) karena model cenderung menebak satu kelas yang sama.
- **LR menengah (`0.0001` vs `0.001`):**
  - `0.001` (garis biru) turun paling cepat (-0,0572 per epoch di 10 epoch awal) dan meraih akurasi validasi tertinggi (**67,19%**) serta akurasi uji tertinggi (**61,42%**) dalam batas 30 epoch. Kelemahannya, setelah Epoch 13 *val loss* berbalik naik sampai 2,0714 (`std = 0,2823`).
  - `0.0001` (garis hijau) punya kurva yang jauh lebih rapi. *Validation loss* terus turun mulus tanpa pernah memantul naik sampai **0,9956** di Epoch 30, menghasilkan **Test Loss terendah di seluruh Exp 1–5 (0,9334)** dan **Macro Precision tertinggi (67,67%)**. Dalam 30 epoch akurasinya baru 60,17% karena memang belum selesai konvergen; jika diberi 45–50 epoch, kurvanya berpeluang melewati `0.001` tanpa *overfitting* tinggi.

---

## 4. Perbandingan Confusion Matrix dan Error Analysis

![Perbandingan Confusion Matrix 4 Learning Rate](../figures/exp5_confusion_matrices.png)

*Gambar 2 — Perbandingan Confusion Matrix keempat learning rate pada 718 foto uji resmi.*

![Confusion Matrix LR Terbaik 0.001](../figures/exp5_best_confusion_matrix.png)

*Gambar 3 — Confusion Matrix model yang dipilih berdasarkan validasi (`LR = 0.001`, checkpoint Epoch 13, 441 dari 718 foto benar).*

Dampak *learning rate* juga langsung terlihat di sebaran tebakan tiap kelas:
- Pada `0.00001` (318/718 benar), kelas minoritas `4Decayed` tidak satu pun tertebak benar (**0 dari 63 foto**) dan `3OverRipe` hanya 4 dari 102 foto.
- Pada `0.01` (213/718 benar), seluruh 718 foto jatuh ke satu kolom vertikal: semua ditebak `1PartiallyRipe`, sedangkan 4 kelas lain recall-nya 0%.
- Pada `0.0001` (432/718 benar), diagonal kelas terbentuk rapi dan deteksi `3OverRipe` bahkan lebih bagus daripada Baseline (**53 benar atau 52,0%** dibanding 37 benar pada `0.001`).
- Pada `0.001` (441/718 benar), keseimbangan akurasi keseluruhan paling tinggi di batas 30 epoch (Macro F1 **0,5920**).

![Analisis Visual Sampel Prediksi](../figures/exp5_error_analysis.png)

*Gambar 4 — Contoh prediksi benar (baris atas, hijau) dan salah (baris bawah, merah) pada `LR = 0.001`.*

---

## 5. Cara Memilih Learning Rate Terbaik

Kita tidak memilih *learning rate* hanya dari *training accuracy* tertinggi (`100%` di `0.001` justru diikuti *overfitting* tinggi). Berdasarkan performa validasi dan stabilitasnya:
- Untuk anggaran **30 epoch** pada Baseline CNN, **`LR = 0.001`** tetap terpilih pada seleksi checkpoint `val_loss` karena meraih akurasi validasi checkpoint lebih tinggi (**58,95%** di Ep 13 vs `57,67%` di Ep 30; puncak Ep 20 `67,19%` tidak disimpan) serta *Test Accuracy* / *Macro F1* tertinggi (61,42% / 0,5920).
- Untuk pelatihan yang lebih panjang atau saat mengubah bobot sensitif (seperti *fine-tuning* di Eksperimen 6 nanti), **`LR = 0.0001`** (atau lebih kecil seperti `1e-5`) jauh lebih aman karena kurva *validation loss*-nya stabil tanpa lonjakan.

---

## 6. Rekap Rangkaian 5 Eksperimen CNN from Scratch

| Eksperimen | Perubahan | Test Acc | Macro F1 | Test Loss | Inti Temuan |
| :--- | :--- | :---: | :---: | :---: | :--- |
| Exp 1: Baseline | CNN dasar (`lr=1e-3`) | 61,42% | 0,5920 | 1,1063 | Acuan dasar, *overfit* kuat (gap checkpoint 22,97%; Ep 30: 33,52%) |
| Exp 2: Augmentation | Flip, rotasi, zoom, brightness aditif | 52,09% | 0,4756 | 1,0827 | Gap checkpoint turun ke 12,63%, tapi brightness aditif (±0,20) mengaburkan warna buah matang |
| Exp 3: Dropout (0,5) | `Dropout(0,5)` di `Dense(128)` | **64,07%** | **0,6425** | 1,1470 | Model scratch terbaik, recall `3OverRipe` & `4Decayed` naik cukup besar |
| Exp 4: Batch Norm | `BN` sebelum `ReLU` | 63,51% | 0,5860 | 1,0537 | Belajar 3× lebih cepat (Ep 5–6), tapi validasi goyang tanpa Dropout |
| Exp 5: LR Tuning | `1e-5` s.d. `1e-2` | 61,42% (`1e-3`) / 60,17% (`1e-4`) | 0,5920 / 0,5896 | **0,9334 (`1e-4`)** | `1e-5` terlalu lambat, `1e-2` gagal konvergen, `1e-4` paling stabil |

Dari 5 eksperimen di atas terlihat batas kemampuan CNN sederhana yang dilatih dari nol pada 3.286 foto: akurasinya berada di kisaran **64%**. Oleh karena itu, langkah berikutnya di **Eksperimen 6** kita beralih ke **Transfer Learning** dengan model pralatih ImageNet (`MobileNetV2`).
