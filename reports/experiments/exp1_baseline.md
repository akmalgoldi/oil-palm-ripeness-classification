# Experiment 1 — Baseline CNN

**Nama:** Akmal Goldi Bazarghan | **NIM:** 23106050028  
**Proyek:** Klasifikasi Tingkat Kematangan TBS Kelapa Sawit  
**Tahap:** 2 — Model Development (Eksperimen 1 dari 5 CNN from Scratch)  
**Arsitektur:** Baseline CNN (2 blok konvolusi + Dense 128, 8.408.773 parameter)  
**Pengaturan Utama:** Input 128×128 RGB, Adam (`lr = 0.001`), batch size 32, 30 epoch, seed 42

---

## 1. Tujuan Eksperimen

Di eksperimen pertama ini kita sengaja membangun model CNN yang sederhana dari nol (*from scratch*) tanpa augmentasi data, tanpa *dropout*, dan tanpa *batch normalization*. Tujuannya bukan langsung mencari akurasi setinggi mungkin, melainkan punya titik acuan (*baseline*) yang jelas untuk dibandingkan di Eksperimen 2 sampai 5.

Secara spesifik, kita ingin melihat tiga hal: seberapa baik CNN 2 blok konvolusi mengenali 5 tingkat kematangan sawit, apakah modelnya mengalami *overfitting* atau *underfitting*, serta pasangan kelas mana yang paling sering tertukar.

---

## 2. Dataset

### 2.1 Deskripsi Singkat
Dataset berasal dari Mendeley Data (*An Ordinal Dataset for Ripeness Level Classification in Oil Palm Fruit Quality Grading*, DOI: `10.17632/424y96m6sw.1`) sebanyak **4.728 foto RGB JPEG** berukuran seragam **256×256 piksel**. Setiap foto menampilkan satu tandan utuh di luar ruangan dengan latar tanah, aspal, atau serasah daun.

### 2.2 Lima Kelas Target
1. `0Immature`: buah mentah, kulit hitam keunguan, duri tandan masih rapat.
2. `1PartiallyRipe`: matang sebagian, warna merah oranye mulai muncul di sebagian permukaan.
3. `2FullyRipe`: matang optimal, merah oranye merata di seluruh tandan.
4. `3OverRipe`: lewat matang, warna oranye kekuningan kusam dengan sebagian buah sudah lepas.
5. `4Decayed`: busuk, warna cokelat kehitaman, mengering dan sebagian berjamur.

Jumlah data tiap kelas tidak rata. Kelas terbanyak (`2FullyRipe`, 1.489 foto atau 31,49%) jumlahnya **3,62 kali lipat** dibanding kelas paling sedikit (`4Decayed`, 411 foto atau 8,69%).

### 2.3 Pembagian Data (Split)
Pembagian data memakai split resmi dataset (Training, Validation, Testing) yang di tahap EDA sudah terbukti terstratifikasi merata. Bedanya, dari data latih kita keluarkan 19 foto *near-duplicate* yang bocor ke validasi/test serta 1 duplikat identik (`Decayed322.jpg`), sehingga data latih bersih berjumlah 3.286 foto.

| Subset | Jumlah Citra | Persentase | Peran |
| :--- | ---: | ---: | :--- |
| Training (Bersih) | 3.286 | 69,50% | Data latih bersih tanpa kebocoran lintas split |
| Validation | 704 | 14,89% | Pemantauan tiap epoch dan penyimpanan *checkpoint* |
| Testing Resmi | 718 | 15,19% | Acuan uji utama untuk semua eksperimen |
| Testing Bersih | 705 | 14,91% | Pembanding bebas *near-duplicate* lintas split |

---

## 3. Preprocessing

Pra-pemrosesan dibuat seminimal mungkin agar model acuan tetap murni:
1. Foto JPEG dibaca sebagai citra RGB 3 kanal.
2. Ukuran diubah dari 256×256 menjadi **128×128 piksel** (interpolasi *bilinear*) supaya ringan di memori dan lebih cepat dilatih di CPU.
3. Nilai piksel 0–255 dibagi 255,0 menjadi rentang **0,0 sampai 1,0**.
4. Tidak ada augmentasi data di eksperimen ini.
5. Pemuatan data memakai `tf.data.Dataset` dengan *cache* RAM, *shuffle buffer* 1.000 khusus data latih (`seed=42`), *batch size* 32, dan `prefetch(tf.data.AUTOTUNE)`.

![Sampel Citra Masukan Baseline CNN](../figures/exp1_input_samples.png)

*Gambar 1 — Contoh foto dari 5 kelas kematangan TBS kelapa sawit pada resolusi asli 256×256 sebelum di-resize ke 128×128×3.*

---

## 4. Arsitektur Baseline CNN

Arsitektur disusun berurutan dengan 2 blok konvolusi dan 1 lapisan *fully connected*:

| No | Layer | Output Shape | Filter / Unit | Keterangan | Parameter |
| :---: | :--- | :---: | :---: | :--- | ---: |
| 0 | `InputLayer` | `(None, 128, 128, 3)` | - | Masukan citra 128×128×3 | 0 |
| 1 | `Conv2D` (`conv1`) | `(None, 128, 128, 32)` | 32 | Kernel 3×3, `padding='same'`, ReLU | 896 |
| 2 | `MaxPooling2D` (`pool1`) | `(None, 64, 64, 32)` | - | Pool 2×2, stride 2 | 0 |
| 3 | `Conv2D` (`conv2`) | `(None, 64, 64, 64)` | 64 | Kernel 3×3, `padding='same'`, ReLU | 18.496 |
| 4 | `MaxPooling2D` (`pool2`) | `(None, 32, 32, 64)` | - | Pool 2×2, stride 2 | 0 |
| 5 | `Flatten` (`flatten`) | `(None, 65536)` | - | Meratakan peta fitur 32×32×64 | 0 |
| 6 | `Dense` (`dense1`) | `(None, 128)` | 128 | Fully connected, ReLU | 8.388.736 |
| 7 | `Dense` (`output`) | `(None, 5)` | 5 | Output probabilitas, Softmax | 645 |

Total bobot model ini **8.408.773 parameter** (32,08 MB), semuanya bisa dilatih. Perlu diperhatikan bahwa **99,76% bobot (8,39 juta parameter) menumpuk di lapisan `Dense(128)`** karena hasil *flatten* berukuran 65.536 angka. Struktur inilah yang nanti membuat model mudah menghafal data latih.

---

## 5. Pengaturan Pelatihan

| Parameter | Nilai | Keterangan |
| :--- | :--- | :--- |
| Optimizer | Adam | Standar optimasi adaptif |
| Learning Rate | `0.001` | Nilai awal standar Adam |
| Loss Function | `Sparse Categorical Cross-Entropy` | Label kelas berupa integer 0–4 |
| Batch Size | 32 | 103 batch per epoch |
| Epoch | 30 | Dijalankan penuh tanpa *early stopping* |
| Random Seed | 42 | Sama di Python, NumPy, dan TensorFlow |
| Perangkat | Intel CPU (oneDNN) | Tanpa GPU khusus |
| Callback | `ModelCheckpoint` (pantau `val_loss`) | Menyimpan bobot terbaik pada *validation loss* terendah |

---

## 6. Hasil Eksperimen

Pelatihan 30 epoch selesai dalam **25,06 menit** (1.503,3 detik).

### 6.1 Akurasi Latih dan Validasi
- Di Epoch 1, akurasi latih masih 49,36% dan validasi 29,83%.
- Mulai Epoch 27 hingga Epoch 30, akurasi latih tembus **100,00%**, sementara akurasi validasi mencapai **67,19%** (Epoch 20) dan berakhir di **66,48%** (Epoch 30).

### 6.2 Loss Latih dan Validasi
- Di Epoch 1, *train loss* berada di 1,2568 dan *val loss* 1,6404.
- Titik terendah *validation loss* tercapai di **Epoch 13 sebesar 1,1547** (saat itu *val acc* 58,95%). Bobot di epoch inilah yang disimpan sebagai *checkpoint* terbaik.
- Menjelang Epoch 30, *train loss* nyaris nol (**0,0005**), tapi *val loss* malah melambung naik sampai **2,0714**.

![Kurva Pelatihan Baseline CNN](../figures/exp1_learning_curve.png)

*Gambar 2 — Kurva Loss (kiri) dan Akurasi (kanan) pada data latih dan validasi selama 30 epoch.*

### 6.3 Evaluasi pada Data Uji
Bobot terbaik dari Epoch 13 diuji pada 718 foto uji resmi dan 705 foto uji bersih:

| Metrik | Test Resmi (718 Citra) | Test Bersih (705 Citra) | Selisih |
| :--- | ---: | ---: | ---: |
| Test Loss | 1,1063 | 1,1124 | +0,0061 |
| Test Accuracy | **61,42%** | **61,42%** | 0,00% |
| Macro Precision | 0,6438 | 0,6425 | -0,0013 |
| Macro Recall | 0,5773 | 0,5793 | +0,0020 |
| Macro F1-Score | **0,5920** | **0,5924** | +0,0004 |
| Weighted F1-Score | 0,6054 | 0,6053 | -0,0001 |

Selisih antara Test Resmi dan Test Bersih nyaris nol (akurasi sama persis 61,42%), artinya tidak ada inflasi skor dari sisa duplikat lintas split.

Rincian skor tiap kelas pada Test Resmi (718 foto):

| Kelas | Precision | Recall | F1-Score | Jumlah Sampel |
| :--- | ---: | ---: | ---: | ---: |
| `0Immature` | 71,67% | 74,78% | 0,7319 | 115 |
| `1PartiallyRipe` | 53,27% | 80,28% | 0,6404 | 213 |
| `2FullyRipe` | 68,00% | 52,89% | 0,5950 | 225 |
| `3OverRipe` | 60,66% | 36,27% | 0,4540 | 102 |
| `4Decayed` | 68,29% | 44,44% | 0,5385 | 63 |
| **Macro Average** | **64,38%** | **57,73%** | **0,5920** | **718** |
| **Weighted Average** | **63,20%** | **61,42%** | **0,6054** | **718** |

### 6.4 Confusion Matrix

![Confusion Matrix Baseline CNN](../figures/exp1_confusion_matrix.png)

*Gambar 3 — Confusion Matrix Baseline CNN pada 718 foto uji resmi (441 foto tertebak benar).*

| Aktual \ Prediksi | `0Immature` | `1PartiallyRipe` | `2FullyRipe` | `3OverRipe` | `4Decayed` | Total Aktual |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| **`0Immature`** | **86** | 16 | 11 | 1 | 1 | 115 |
| **`1PartiallyRipe`** | 12 | **171** | 25 | 4 | 1 | 213 |
| **`2FullyRipe`** | 15 | **80** | **119** | 6 | 5 | 225 |
| **`3OverRipe`** | 3 | **43** | 13 | **37** | 6 | 102 |
| **`4Decayed`** | 4 | 11 | 7 | 13 | **28** | 63 |
| **Total Prediksi** | 120 | **321** | 175 | 61 | 41 | 718 |

---

## 7. Analisis Hasil

### 7.1 Gambaran Performa
Akurasi uji **61,42%** dan Macro F1 **0,5920** menunjukkan CNN dasar sudah mulai menangkap pola warna buah, tapi kemampuannya belum cukup kuat untuk dipakai langsung di lapangan.

### 7.2 Gejala Overfitting Tinggi
Kurva belajar di Gambar 2 memperlihatkan *overfitting* yang sangat jelas:
1. Akurasi latih naik sampai **100,00%**, sedangkan akurasi validasi berhenti di **66,48%** pada Epoch 30. Jarak keduanya (*generalization gap*) mencapai **33,52%**.
2. Kurva *val loss* membentuk huruf U: turun sampai Epoch 13 (1,1547), lalu naik tajam sampai 2,0714 sementara *train loss* jatuh ke 0,0005.
3. Penyebab utamanya ada di kapasitas `Dense(128)` yang punya 8,39 juta parameter tanpa pengaman regularisasi apa pun, sehingga jaringan lebih memilih menghafal foto latih satu per satu.

### 7.3 Pola Kesalahan Utama
Dari Confusion Matrix di Gambar 3, ada empat masalah yang langsung menonjol:
- Model sangat berat sebelah ke `1PartiallyRipe`. Dari 718 foto uji, sebanyak **321 foto (44,7%)** ditebak sebagai `1PartiallyRipe`. Itu sebabnya recall kelas ini tampak tinggi (80,3%), tapi presisinya jatuh ke 53,3% karena terlalu banyak salah tangkap dari kelas lain.
- Kesalahan terbesar adalah `2FullyRipe` yang ditebak sebagai `1PartiallyRipe`: **80 dari 225 foto (35,6%)** meleset ke sana.
- Hampir separuh buah lewat matang juga ikut salah masuk ke `1PartiallyRipe`: **43 dari 102 foto `3OverRipe` (42,2%)** tertukar, sehingga yang tertebak benar tinggal 37 foto (recall 36,3%).
- Kelas minoritas `4Decayed` baru terdeteksi benar **28 dari 63 foto** (recall 44,4%).

![Analisis Visual Sampel Prediksi](../figures/exp1_error_analysis.png)

*Gambar 4 — Contoh prediksi uji: baris atas adalah tebakan tepat dengan keyakinan tinggi, sedangkan baris bawah menunjukkan buah matang dan lewat matang yang salah ditebak karena kemiripan warna dan bayangan gelap.*

### 7.4 Kaitan dengan Temuan EDA
Apa yang terjadi di baseline ternyata cocok dengan dugaan kita di tahap EDA:
- **Transisi warna bertahap (EDA Finding 8):** Perubahan dari merah sebagian (`1PartiallyRipe`) ke merah merata (`2FullyRipe`) sampai oranye kusam (`3OverRipe`) memang halus. CNN 2 blok belum mampu membedakan proporsi luas warna dan tekstur soket kosong dengan rapi.
- **Ketimpangan data 3,62:1 (EDA Finding 1):** Jumlah data latih `4Decayed` hanya 286 foto, jauh lebih sedikit dibanding kelas mayoritas sehingga variasinya kurang untuk dipelajari dari nol.
- **Bayangan tajam di lapangan (EDA Finding 5):** Sebanyak 15 foto `2FullyRipe` dan 12 foto `1PartiallyRipe` keliru dibaca sebagai `0Immature` karena bagian tandan yang kena bayangan tampak gelap seperti kulit buah mentah.

---

## 8. Kesimpulan

Baseline CNN berhasil menjadi titik patokan dengan **Test Accuracy 61,42%**, **Macro F1 0,5920**, **Best Val Loss 1,1547 (Epoch 13)**, dan **Generalization Gap 33,52%**. Masalah paling mendesak dari model ini adalah *overfitting* tinggi dan kebingungan membedakan kelas yang berdekatan.

Untuk menjawab masalah hafalan dan variasi cahaya lapangan tersebut, langkah selanjutnya di **Eksperimen 2** adalah menambahkan **Data Augmentation** yang disesuaikan dengan kondisi fisik tandan sawit di kebun.
