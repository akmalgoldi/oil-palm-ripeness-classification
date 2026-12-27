# Experiment 2 — CNN + Data Augmentation

**Nama:** Akmal Goldi Bazarghan | **NIM:** 23106050028  
**Proyek:** Klasifikasi Tingkat Kematangan TBS Kelapa Sawit  
**Tahap:** 2 — Model Development (Eksperimen 2 dari 5 CNN from Scratch)  
**Arsitektur:** Baseline CNN (identik dengan Exp 1, 8.408.773 parameter)  
**Perubahan Eksperimen:** Penambahan Data Augmentation pada data latih (flip, rotasi ±15°, zoom 0,9–1,1, brightness ±20%)

---

## 1. Tujuan Eksperimen

Pada Eksperimen 1, model baseline mengalami *overfitting* parah dengan jarak akurasi latih dan validasi sampai 33,52% (100% vs 66,48%). Di Eksperimen 2, kita mempertahankan arsitektur dan hyperparameter yang sama persis, lalu hanya menambahkan **Data Augmentation** pada data latih.

Kita ingin menguji apakah variasi foto yang masuk akal secara lapangan bisa menghentikan model dari sekadar menghafal gambar, mengurangi *generalization gap*, dan membantu model menghadapi perubahan sudut serta pencahayaan *outdoor*.

---

## 2. Rancangan Augmentasi Sesuai Kondisi Lapangan

Kita tidak asal mengaktifkan semua jenis augmentasi. Setiap transformasi dipilih berdasarkan bagaimana foto tandan sawit biasanya diambil di TPH atau *loading ramp*:

| No | Augmentasi | Parameter | Alasan Pemilihan |
| :---: | :--- | :--- | :--- |
| 1 | Horizontal Flip | Probabilitas p = 0,5 | Tandan sawit relatif simetris kiri-kanan dan bisa diletakkan menghadap arah mana saja di atas tanah. |
| 2 | Random Rotation | ±15° (faktor ±0,04) | Meniru kemiringan kamera petugas saat memotret tandan sambil berdiri. |
| 3 | Random Zoom | Skala 0,9–1,1 (faktor ±0,1) | Meniru jarak pemotretan yang sedikit lebih dekat atau lebih jauh. Memakai `fill_mode='reflect'` supaya tidak muncul pinggiran hitam. |
| 4 | Random Brightness | Aditif ±0,20 (`value_range=(0, 1)`, faktor `0,2`) | Meniru perbedaan sinar matahari terik dan area bayangan pelepah (catatan: aditif ±51 level piksel, sekitar ±38–40% relatif di abu-abu tengah). |

Dua jenis augmentasi sengaja **tidak dipakai**:
- **Hue Shift (geser warna):** Warna kulit buah adalah penanda utama tingkat kematangan sawit. Menggeser warna bisa membuat buah mentah terlihat matang atau sebaliknya, sehingga labelnya malah jadi salah.
- **Vertical Flip (balik atas-bawah):** Di lapangan, tandan umumnya bertumpu di tanah dengan posisi tangkai di bawah.

![Sampel Citra Asli vs Augmentasi](../figures/exp2_augmentation_samples.png)

*Gambar 1 — Perbandingan foto asli (baris atas) dengan hasil augmentasi (baris bawah) pada kelima kelas kematangan.*

---

## 3. Dataset, Arsitektur, dan Pengaturan Pelatihan

Semua komponen selain augmentasi dijaga sama persis dengan Eksperimen 1 supaya perbandingannya adil:
- **Data:** Data latih bersih (3.286 foto), data validasi (704 foto), data uji resmi (718 foto), dan data uji bersih (705 foto), seluruhnya di-resize ke 128×128×3 dan dinormalisasi 0,0–1,0.
- **Penerapan Augmentasi:** Hanya dijalankan pada data latih secara dinamis di tiap epoch setelah *caching* RAM. Data validasi dan data uji dibiarkan asli tanpa augmentasi.
- **Arsitektur:** Identik dengan Baseline CNN (`Conv2D(32) → MaxPool → Conv2D(64) → MaxPool → Flatten → Dense(128) → Dense(5)`), total **8.408.773 parameter** (32,08 MB).
- **Training:** Optimizer Adam (`lr = 0.001`), `Sparse Categorical Cross-Entropy`, *batch size* 32, 30 epoch, `seed = 42`, *checkpoint* terbaik berdasarkan `val_loss` terendah.

---

## 4. Hasil Eksperimen

Pelatihan 30 epoch selesai dalam **21,28 menit** (1.276,8 detik). *Checkpoint* terbaik tersimpan di **Epoch 28** (`val_loss = 1,0989`), jauh lebih lambat jenuhnya dibanding Baseline yang sudah mulai *overfit* sejak Epoch 13.

### 4.1 Perbandingan Baseline vs Augmentasi (Test Resmi 718 Citra)

| Metrik | Baseline (Exp 1) | CNN + Augmentasi (Exp 2) | Perubahan (Delta) | Catatan |
| :--- | :---: | :---: | :---: | :--- |
| Best Val Loss | 1,1547 (Ep 13) | **1,0989 (Ep 28)** | **-0,0558** | Loss validasi lebih rendah dan stabil |
| Final Train Loss | 0,0005 | 0,8367 | +0,8362 | Model berhenti menghafal data latih |
| Final Train Accuracy | 100,00% | 68,87% | -31,13% | Tidak lagi *fitting* berlebihan |
| Final Val Accuracy | 66,48% | 50,14% | -16,34% | Kurva validasi ikut tertahan |
| Generalization Gap | 33,52% | **18,73%** | **-14,79%** | Menyusut cukup besar (hanya 12,63% di Ep 28) |
| Test Loss (Resmi) | 1,1063 | **1,0827** | **-0,0236** | Keyakinan probabilitas lebih terkalibrasi |
| Test Accuracy (Resmi) | **61,42%** | 52,09% | -9,33% | Turun karena kelas matang banyak tertukar |
| Test Accuracy (Clean 705) | **61,42%** | 51,91% | -9,51% | Konsisten dengan Test Resmi (selisih -0,18%) |
| Macro Precision | 0,6438 | 0,6050 | -0,0388 | Rata-rata presisi antar kelas |
| Macro Recall | 0,5773 | 0,4844 | -0,0929 | Sensitivitas rata-rata turun |
| Macro F1-Score | **0,5920** | 0,4756 | -0,1164 | Terdampak anjloknya `2FullyRipe` & `4Decayed` |
| Weighted F1-Score | 0,6054 | 0,4819 | -0,1235 | F1 tertimbang proporsi kelas |

### 4.2 Kurva Belajar

![Perbandingan Kurva Belajar Baseline vs Augmentasi](../figures/exp2_learning_curve.png)

*Gambar 2 — Perbandingan Loss (kiri) dan Akurasi (kanan) antara Baseline (garis putus-putus) dan CNN + Augmentasi (garis solid) selama 30 epoch.*

### 4.3 Performa per Kelas pada Test Resmi (718 Citra)

| Kelas | Precision | Recall | F1-Score | Support | Perubahan dibanding Baseline |
| :--- | :---: | :---: | :---: | :---: | :--- |
| `0Immature` | 73,58% | 67,83% | 0,7059 | 115 | Presisi naik dari 71,67% ke 73,58% (78 foto benar). |
| `1PartiallyRipe` | 43,90% | **87,79%** | 0,5853 | 213 | Recall naik ke 87,79% (187 benar), tapi presisi anjlok karena banyak salah tangkap. |
| `2FullyRipe` | 59,26% | 21,33% | 0,3137 | 225 | Paling terpukul: hanya 48 benar, 159 tertukar ke `1PartiallyRipe`. |
| `3OverRipe` | 56,52% | **50,98%** | **0,5361** | 102 | Naik cukup tajam: recall dari 36,27% jadi 50,98% (52 benar), F1 dari 0,4540 ke 0,5361. |
| `4Decayed` | 69,23% | 14,29% | 0,2368 | 63 | Presisi cukup baik (69,23%), tapi cuma 9 dari 63 foto yang tertangkap. |
| **Macro Average** | **60,50%** | **48,44%** | **0,4756** | **718** | Rata-rata setara 5 kelas |
| **Weighted Average** | **57,48%** | **52,09%** | **0,4819** | **718** | Rata-rata sesuai jumlah sampel |

### 4.4 Confusion Matrix

![Confusion Matrix CNN + Augmentation](../figures/exp2_confusion_matrix.png)

*Gambar 3 — Confusion Matrix CNN + Augmentasi pada 718 foto uji resmi (374 foto tertebak benar).*

| Aktual \ Prediksi | `0Immature` | `1PartiallyRipe` | `2FullyRipe` | `3OverRipe` | `4Decayed` | Total Aktual |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| **`0Immature`** | **78** | 22 | 12 | 2 | 1 | 115 |
| **`1PartiallyRipe`** | 9 | **187** | 13 | 3 | 1 | 213 |
| **`2FullyRipe`** | 10 | **159** | **48** | 8 | 0 | 225 |
| **`3OverRipe`** | 4 | 37 | 7 | **52** | 2 | 102 |
| **`4Decayed`** | 5 | 21 | 1 | 27 | **9** | 63 |
| **Total Prediksi** | 106 | **426** | 81 | 92 | 13 | 718 |

---

## 5. Pembahasan Hasil Augmentasi

1. **Pengaruh ke proses training:** Akurasi latih tidak lagi mentok di 100% (loss 0,0005), melainkan bergerak wajar di 68,9% (loss 0,8367). Artinya variasi foto tiap epoch benar-benar mencegah model menghafal posisi piksel statis.
2. **Pengaruh ke validasi:** Kurva *val loss* tidak lagi melonjak naik membentuk huruf U seperti di Baseline (2,0714). Loss validasi terus turun perlahan sampai titik terendah **1,0989 di Epoch 28**, lebih rendah dari titik terbaik Baseline (1,1547).
3. **Pengaruh ke overfitting:** Jarak antara akurasi latih dan validasi menyusut dari **33,52%** menjadi **18,73%** di Epoch 30, bahkan tinggal **12,63%** di Epoch 28. Dari sisi pengendalian *overfitting*, augmentasi bekerja sesuai harapan.
4. **Pengaruh ke generalisasi:** Hasilnya terbelah dua. *Test loss* membaik (1,1063 → **1,0827**) dan deteksi buah lewat matang (`3OverRipe`) naik lumayan jauh (recall 36,3% → **51,0%**, F1 0,45 → **0,54**). Namun di sisi lain, akurasi total turun ke 52,09% karena **159 dari 225 buah `2FullyRipe` (70,7%)** salah masuk ke `1PartiallyRipe`.
5. **Teknik augmentasi yang paling membantu:** *Horizontal flip* dan rotasi kecil (±15°) memberi kontribusi positif paling nyata, terlihat dari meningkatnya pengenalan bentuk tandan `3OverRipe` dari berbagai sudut.
6. **Efek samping yang muncul:** Pada CNN yang masih dangkal (cuma 2 blok konvolusi), `RandomBrightness(factor=0.2)` pada Keras bersifat **aditif ±0,20** pada rentang `[0, 1]` (~±51 level piksel, hampir ±38–40% relatif di abu-abu tengah). Perubahan sekuat ini membuat rona merah-oranye buah `2FullyRipe` mudah bergeser menyerupai `1PartiallyRipe`, sehingga model 2-layer kehilangan batas pembeda di antara kedua kelas tersebut.

![Analisis Visual Sampel Prediksi](../figures/exp2_error_analysis.png)

*Gambar 4 — Contoh prediksi Exp 2: baris atas menampilkan tebakan yang tepat, sedangkan baris bawah memperlihatkan buah matang optimal yang ikut ditarik ke kelas matang sebagian.*

---

## 6. Kesimpulan

Data augmentasi berhasil menekan *overfitting* pada Baseline CNN (gap turun dari 33,52% ke 18,73% dan *test loss* membaik ke 1,0827), serta mengangkat recall kelas `3OverRipe` ke 51%. Namun karena arsitektur dasarnya masih sederhana, pengubahan kecerahan malah mengaburkan batas warna antara `2FullyRipe` dan `1PartiallyRipe`.

Temuan ini mengarahkan kita ke **Eksperimen 3 (CNN + Dropout)**: alih-alih mengubah input fotonya, kita coba menahan *overfitting* langsung dari dalam arsitektur dengan menambahkan `Dropout` di lapisan `Dense(128)` tempat 99,76% bobot menumpuk.
