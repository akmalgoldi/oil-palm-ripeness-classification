# Problem Statement — Klasifikasi Tingkat Kematangan TBS Kelapa Sawit

**Nama:** Akmal Goldi Bazarghan | **NIM:** 23106050028  
**Dataset:** *An Ordinal Dataset for Ripeness Level Classification in Oil Palm Fruit Quality Grading* (DOI: `10.17632/424y96m6sw.1`) — 4.728 citra RGB 256×256 piksel (5 kelas ordinal; split resmi 3.306 Training / 704 Validation / 718 Testing).

## A. Context – Latar Belakang

Pada industri kelapa sawit (khususnya sentra produksi seperti Kalimantan Tengah), mutu Tandan Buah Segar (TBS) ditentukan oleh tingkat kematangan buah saat panen. Penilaian mutu (*quality grading*) di Tempat Pengumpulan Hasil (TPH) maupun *loading ramp* Pabrik Kelapa Sawit (PKS) umumnya masih dilakukan secara manual-visual oleh petugas *grader* dengan mengamati perubahan warna eksokarp (hitam keunguan hingga merah-oranye) serta tingkat kerontokan brondolan dan kekeringan duri (*spikelet*). Kondisi kerja ruang terbuka (*outdoor*) dengan perubahan cahaya ekstrem, bayangan tajam, dan latar beragam membuat penilaian manual sulit dijaga tetap konsisten.

## B. Problem – Masalah Utama

Penilaian kematangan TBS secara manual memiliki beberapa keterbatasan: (1) potensi perbedaan penilaian (subjektivitas) antar-petugas; (2) risiko kelelahan visual (*human fatigue*) saat volume buah padat; (3) proses pemeriksaan yang cenderung memerlukan waktu lebih lama di *loading ramp*; (4) pengaruh pencahayaan terik, bayangan gelap, serta kotoran tanah; dan (5) kemiripan visual antar kelas berdekatan (`1PartiallyRipe`, `2FullyRipe`, `3OverRipe`) yang rawan memicu kesalahan klasifikasi (*misgrading*). Oleh karena itu, diperlukan alat bantu klasifikasi berbasis citra yang praktis untuk mendukung konsistensi penilaian petugas *grader*.

## C. Impact – Mengapa Masalah Penting?

Ketidakkonsistenan *grading* dapat memengaruhi rendemen dan biaya pengolahan pabrik:

- **Buah mentah (`0Immature`) lolos olah:** Kandungan minyak belum optimal sehingga berpotensi menurunkan *Oil Extraction Rate* (OER).
- **Buah lewat matang (`3OverRipe`) atau busuk (`4Decayed`) ikut terolah:** Berpotensi meningkatkan kadar Asam Lemak Bebas (*Free Fatty Acid* / FFA) yang menurunkan mutu *Crude Palm Oil* (CPO) dan menambah biaya pemurnian.
- **Risiko kemitraan:** Perbedaan hasil penilaian dapat menimbulkan selisih pendapat dalam penetapan harga beli TBS antara petani pemasok dan pabrik.

## D. Stakeholder – Siapa Pengguna Solusi?

Pihak yang mengalami masalah adalah petugas *grader* di *loading ramp*, mandor panen, dan petani pemasok TBS. Pengguna utama solusi adalah: (1) **Tim Quality Control (QC) & Petugas Grading PKS** sebagai alat bantu keputusan objektif; (2) **Manajemen Operasional Kebun** untuk memantau kualitas panen per blok; dan (3) **Peneliti/Akademisi** sebagai rujukan klasifikasi mutu komoditas perkebunan berbasis *Computer Vision*.

## E. Computer Vision Opportunity

Tingkat kematangan biologis TBS terefleksi langsung secara visual pada warna spasial eksokarp dan tekstur permukaan tandan. Pola ini dapat dipelajari secara otomatis menggunakan model *Deep Learning* modern — mulai dari *Convolutional Neural Network* (CNN), *Transfer Learning* (`MobileNetV2`), hingga *Vision Transformer* (`google/vit-base-patch16-224`) yang menangkap konteks global seluruh permukaan tandan melalui *self-attention*. Pendekatan *pretrained* berpotensi menghasilkan performa baik meski jumlah data relatif terbatas (4.728 citra) dan dapat dijalankan dari foto kamera biasa tanpa sensor laboratorium.

## F. CV Task

- **Task:** *Multiclass Image Classification* (5 kelas tingkat kematangan ordinal).
- **Input:** Satu citra RGB `.jpg` berukuran 256×256 piksel yang menampilkan satu tandan TBS pada latar terbuka.
- **Output:** Prediksi 1 dari 5 kelas tingkat kematangan beserta *confidence score* (probabilitas Softmax):

| Label | Kelas | Karakteristik Visual Utama | Jumlah Citra |
| :---: | :--- | :--- | ---: |
| 0 | `0Immature` | Mentah, eksokarp hitam keunguan pekat, buah rapat | 758 (16,0%) |
| 1 | `1PartiallyRipe` | Matang sebagian, mulai merah-oranye di sebagian tandan | 1.405 (29,7%) |
| 2 | `2FullyRipe` | Matang optimal, merah-oranye cerah merata | 1.489 (31,5%) |
| 3 | `3OverRipe` | Lewat matang, oranye kusam, sebagian buah rontok | 665 (14,1%) |
| 4 | `4Decayed` | Busuk, cokelat kehitaman, *spikelet* kering dan berjamur | 411 (8,7%) |

## G. Scope – Ruang Lingkup

Proyek mencakup:

1. Pemanfaatan dataset publik resmi sebanyak 4.728 citra (split resmi 3.306 Training / 704 Validation / 718 Testing; rasio ketimpangan maksimum 3,62 : 1 antara `2FullyRipe` dan `4Decayed`).
2. *Exploratory Data Analysis* (EDA) menyeluruh (distribusi kelas, karakteristik citra, kualitas visual, anomali, dan audit kebocoran duplikat lintas split) beserta pembersihan manifest latih.
3. Pengembangan model bertahap: 5 eksperimen *CNN from scratch* (Baseline, Augmentasi, Dropout, Batch Normalization, Learning-Rate Tuning), *Transfer Learning* `MobileNetV2` (Feature Extraction & Partial Fine-Tuning), serta *Vision Transformer* pretrained (`google/vit-base-patch16-224`).
4. Evaluasi kuantitatif pada *test set* resmi & bersih (Accuracy, Precision, Recall, Macro/Weighted F1-Score, Confusion Matrix), *Deep Error Analysis*, uji ketahanan (*robustness test*), dan pemilihan 1 model terbaik.
5. Pembangunan prototipe aplikasi sistem CV (*upload* foto → prediksi kelas + *confidence* + indikator mutu foto), pengujian sistem (*functional/performance/robustness testing*), dan demo akhir.

## H. Limitation – Batasan

Proyek **tidak** mencakup: (1) deteksi multi-objek (*object detection*) banyak tandan di atas truk atau *conveyor belt* bergerak; (2) klasifikasi buah lepasan (brondolan) tunggal; (3) uji laboratorium kimiawi kadar OER/FFA; (4) perancangan mesin penyortir mekanik; (5) segmentasi piksel latar belakang; (6) varietas di luar dataset; serta (7) integrasi ERP pabrik skala produksi penuh atau jaminan akurasi pada kondisi ekstrem di luar distribusi data (malam hari, hujan deras, tertutup lumpur pekat).

## I. Success Criteria – Indikator Keberhasilan

Keberhasilan proyek diukur secara objektif pada **test set resmi (718 citra)** yang dipisahkan penuh dari pelatihan dan pemilihan model:

| Aspek | Metrik / Indikator | Target Minimum | Metode Verifikasi |
| :--- | :--- | :--- | :--- |
| Performa umum | Test Accuracy | ≥ 85% | Evaluasi *test set* resmi (718 citra) |
| Keseimbangan kelas | Macro F1-Score | ≥ 0,80 | Rata-rata F1 lintas 5 kelas (*imbalanced*) |
| Kelas minoritas | Recall `4Decayed` | ≥ 0,70 | *Classification report* per kelas |
| Generalisasi | Gap Train–Val (epoch terbaik) | ≤ 10 poin persentase | Kurva belajar pada epoch checkpoint |
| Peningkatan model | Kenaikan vs Baseline (Exp 1) | ≥ +5% Acc / +0,05 F1 | Tabel komparasi Exp 1 s.d. Exp 7 |
| Integritas data | Kebocoran duplikat lintas split | 0 pasangan bocor di latih | Audit hash MD5/SHA-256 & pHash |
| Kecepatan sistem | Latensi *inference* (CPU / GPU) | ≤ 1 detik / citra | *Benchmark* inferensi *single image* |
| Efisiensi bobot | Ukuran model tersimpan | ≤ 50 MiB (*edge*) / ≤ 400 MiB (*desktop ViT*) | Ukuran artefak model final |
| Aplikasi & Reproduksibilitas | Seed, split, & prototipe CV | 100% tercatat & jalan tanpa error | *Restart & Run All* + uji fungsional `tests/` |
