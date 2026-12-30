# Laporan Exploratory Data Analysis (EDA)

**Nama:** Akmal Goldi Bazarghan | **NIM:** 23106050028  
**Proyek:** Klasifikasi Tingkat Kematangan Tandan Buah Segar (TBS) Kelapa Sawit  
**Dataset:** An Ordinal Dataset for Ripeness Level Classification in Oil Palm Fruit Quality Grading  
**Tahap:** 1 — Problem & Data

Seluruh statistik, tabel, dan grafik pada laporan ini dihitung langsung dari seluruh 4.728 citra asli tanpa memodifikasi data mentah.

---

## 1. Dataset Inventory

Dataset berisi 4.728 citra TBS dengan lima tingkat kematangan yang sudah dilengkapi pembagian resmi Training, Validation, dan Testing.

| Komponen | Keterangan |
| :--- | :--- |
| Nama dataset | An Ordinal Dataset for Ripeness Level Classification in Oil Palm Fruit Quality Grading |
| Sumber | Mendeley Data, DOI `10.17632/424y96m6sw.1` |
| Jumlah citra | 4.728 |
| Jumlah kelas | 5 (`0Immature`, `1PartiallyRipe`, `2FullyRipe`, `3OverRipe`, `4Decayed`) |
| Format label | Pengelompokan per kelas kematangan + pembagian split resmi (Training, Validation, Testing) |
| Format gambar | JPEG, RGB, 256×256 piksel |
| Split resmi | Training 3.306 (69,92%), Validation 704 (14,89%), Testing 718 (15,19%) |

Organisasi data yang disiapkan untuk tahap pemodelan:

- Lima kelompok kelas kematangan buah sawit (`0Immature` hingga `4Decayed`).
- Pembagian resmi dataset: Training (3.306 citra), Validation (704 citra), dan Testing (718 citra).
- Versi data latih bersih (3.286 citra) dan data uji bersih (705 citra) hasil penyaringan duplikat untuk mencegah kebocoran data lintas split.

Pemeriksaan nama file: 0 file tidak ditemukan, 0 nama duplikat, dan tidak ada irisan antar split. Satu gambar hanya masuk satu split.

---

## 2. Class Distribution

| Kelas | Jumlah | Persentase |
| :--- | ---: | ---: |
| `0Immature` | 758 | 16,03% |
| `1PartiallyRipe` | 1.405 | 29,72% |
| `2FullyRipe` | 1.489 | 31,49% |
| `3OverRipe` | 665 | 14,07% |
| `4Decayed` | 411 | 8,69% |
| **Total** | **4.728** | **100%** |

Distribusi per split:

| Kelas | Training | (%) | Validation | (%) | Testing | (%) | Total |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `0Immature` | 530 | 16,03 | 113 | 16,05 | 115 | 16,02 | 758 |
| `1PartiallyRipe` | 982 | 29,70 | 210 | 29,83 | 213 | 29,67 | 1.405 |
| `2FullyRipe` | 1.042 | 31,52 | 222 | 31,53 | 225 | 31,34 | 1.489 |
| `3OverRipe` | 465 | 14,07 | 98 | 13,92 | 102 | 14,21 | 665 |
| `4Decayed` | 287 | 8,68 | 61 | 8,66 | 63 | 8,77 | 411 |

Kelas terbesar (`2FullyRipe`) 3,62 kali kelas terkecil (`4Decayed`). Dua kelas teratas mencakup 61,21% data, sementara `4Decayed` hanya 411 citra.

Split resmi tergolong stratified. Deviasi proporsi tiap kelas dari distribusi total maksimum 0,156 poin persentase (`2FullyRipe`); selisih antar split maksimum 0,286 poin persentase (`3OverRipe`: 13,92–14,21%). Split dipakai apa adanya.

![Distribusi kelas total dan per split](../figures/eda_class_distribution.png)

*Gambar 1 — Distribusi kelas keseluruhan dan proporsi kelas di tiap split.*

Konsekuensi untuk training: accuracy saja menyesatkan karena model bisa menebak kelas mayoritas. Evaluasi harus memakai macro-F1 dan recall per kelas, terutama untuk `4Decayed`.

---

## 3. Image Visualization

Sampel diambil pada kuartil brightness berbeda supaya variasi cahaya terlihat, bukan hanya contoh paling bagus.

![Sampel tiap kelas pada variasi brightness](../figures/eda_samples_by_class.png)

*Gambar 2 — Empat sampel per kelas pada kuartil brightness 5–95%.*

Karakter visual per kelas:

- `0Immature` — buah hitam keunguan, permukaan mengilap, tandan masih rapat.
- `1PartiallyRipe` — sebagian buah mulai merah-oranye, sisanya masih gelap.
- `2FullyRipe` — merah marun tua hingga merah-oranye, mulai tampak beberapa rongga brondolan lepas.
- `3OverRipe` — banyak buah rontok, duri kering mulai menonjol, sisa buah kemerahan/oranye terpencar.
- `4Decayed` — mayoritas buah rontok, tersisa tandan dan duri kering cokelat kehitaman.

Objeknya tandan utuh, bukan brondolan terpisah. Latar berupa tanah, aspal, serasah, dan kadang bagian tubuh orang atau pelepah. Bayangan keras sering terlihat di sisi bawah tandan. Posisi objek umumnya di tengah, tetapi crop bervariasi dan beberapa tandan menyentuh tepi frame.

`1PartiallyRipe`, `2FullyRipe`, dan `3OverRipe` adalah trio paling mirip karena perubahannya bertahap. Pembedanya terutama proporsi luas merah-oranye pada eksokarp, jadi kesalahan prediksi kemungkinan besar terjadi di antara ketiganya.

---

## 4. Image Characteristics

| Parameter | Hasil | Catatan |
| :--- | :--- | :--- |
| Width × height | 256 × 256 pada 4.728/4.728 citra | Tidak ada resolusi lain |
| Aspect ratio | 1:1 pada 4.728 citra | Semua square |
| Mode warna | RGB pada 4.728 citra | Tidak ada grayscale/RGBA |
| Format | JPEG pada 4.728 citra | Homogen |
| EXIF orientation | 1 pada 4.728 citra | Tidak perlu rotasi metadata |
| Ukuran file | 28,0–71,1 KB; median 56,5 KB | Total 259,48 MB (272.083.263 B); mean 56,2 KB |

Karena frame sudah square dan orientasi EXIF normal, tidak ada padding atau rotasi metadata yang perlu ditangani. Resize ke input model (mis. 224×224) bisa langsung dilakukan.

Orientasi tandan tidak seragam. Rasio energi tepi horizontal/vertikal (`edge_h_ratio`) median 0,492 dengan IQR 0,467–0,517 pada skala 0–1; nilai 0,5 berarti tidak ada arah dominan. Rentang penuhnya 0,29–0,72, jadi sebagian citra memang punya struktur horizontal atau vertikal kuat. Rotasi kecil dan flip horizontal masuk akal; rotasi 90° tidak perlu karena frame square dan objek bervariasi arah.

---

## 5. Image Quality

Statistik seluruh dataset:

| Metrik | Mean | Std | Min | P1 | P5 | Median | P95 | P99 | Max |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Brightness | 123,90 | 17,12 | 61,68 | 81,60 | 95,64 | 123,80 | 153,90 | 163,66 | 185,25 |
| Contrast | 56,70 | 6,38 | 34,00 | 41,07 | 45,90 | 56,79 | 66,69 | 71,01 | 91,90 |
| Laplacian variance | 17.078,33 | 7.485,74 | 750,75 | 3.009,02 | 6.201,28 | 16.320,72 | 30.302,90 | 36.452,50 | 54.354,04 |
| Saturasi (HSV) | 81,46 | 28,59 | 17,21 | 30,33 | 37,81 | 81,76 | 126,78 | 139,14 | 170,94 |
| Noise residual | 28,40 | 6,52 | 5,23 | 12,49 | 17,76 | 28,44 | 38,81 | 42,71 | 50,52 |
| `edge_h_ratio` | 0,49 | 0,03 | 0,29 | 0,42 | 0,44 | 0,49 | 0,54 | 0,57 | 0,72 |

Rata-rata per kelas:

| Kelas | Brightness | Contrast | Laplacian var | Saturasi |
| :--- | ---: | ---: | ---: | ---: |
| `0Immature` | 119,53 | 58,15 | 14.656,94 | 70,43 |
| `1PartiallyRipe` | 127,61 | 54,62 | 13.930,96 | 78,66 |
| `2FullyRipe` | 117,81 | 57,92 | 19.639,37 | 92,13 |
| `3OverRipe` | 131,75 | 55,44 | 17.800,46 | 81,82 |
| `4Decayed` | 128,64 | 58,72 | 21.856,53 | 72,16 |

Ambang absolut yang dipakai:

- 39 citra (0,82%) brightness < 80; 7 citra (0,15%) > 170.
- 43 citra (0,91%) contrast < 41.
- 47 citra (0,99%) Laplacian variance < 3.000; 217 citra (4,59%) < 6.000.
- Dari 47 yang paling blur: 26 `1PartiallyRipe`, 11 `0Immature`, 6 `2FullyRipe`, 3 `3OverRipe`, 1 `4Decayed`.

Tidak ada citra yang seluruhnya hitam atau putih, tetapi clipping per piksel tetap ada. Pada citra terparah, 41,4% piksel bernilai < 30 dan 28,7% > 225. Sebanyak 761 citra punya lebih dari 10% piksel sangat gelap dan 232 citra lebih dari 10% piksel sangat terang. Ini efek bayangan dan highlight, bukan kerusakan file.

`2FullyRipe` punya saturasi tertinggi (92,13), sesuai dominasi karotenoid. `4Decayed` punya Laplacian variance tertinggi (21.856,53) karena serat kering dan bercak jamur menambah frekuensi spasial tinggi. `0Immature` paling rendah pada saturasi (70,43), sedangkan `1PartiallyRipe` paling rendah pada Laplacian variance (13.930,96) dan kontras (54,62). `3OverRipe` paling terang (131,75), sedangkan `2FullyRipe` paling gelap secara rata-rata (117,81), hanya sedikit di bawah `0Immature`.

Statistik kualitas berkorelasi dengan kelas. Filter kualitas yang terlalu agresif karena itu berisiko mengubah distribusi kelas, terutama karena 26 dari 47 citra blur ada di `1PartiallyRipe`.

![Distribusi metrik kualitas](../figures/eda_quality_distributions.png)

*Gambar 3 — Histogram brightness, contrast, Laplacian variance (skala log), dan boxplot Laplacian variance per kelas.*

![Sampel kualitas ekstrem](../figures/eda_quality_extremes.png)

*Gambar 4 — 5 citra tergelap, tercemerlang, paling blur, dan paling rendah kontras.*

### 5.1 Noise, Occlusion, Background & Cropping

Audit manual dilakukan pada 30 citra acak (6 per kelas, `random_state=0`).

![Sampel audit occlusion dan cropping](../figures/eda_sample_audit.png)

*Gambar 5 — Sampel acak 6 citra per kelas untuk audit occlusion, cropping, dan background.*

Hasil audit:

| Kondisi | Jumlah | Contoh file |
| :--- | ---: | :--- |
| Ada tangan/kaki orang | 2/30 | `OverRipe191.jpg`, `Decayed287.jpg` |
| Tandan tertutup sebagian pelepah/serasah | 5/30 | `Immature65`, `Immature148`, `FullyRipe1009`, `FullyRipe139`, `FullyRipe268` |
| Tandan terpotong tepi frame | 4/30 | `Immature441`, `Decayed173`, `Decayed193`, `Decayed196` |
| Background mendominasi | 3/30 | `PartiallyRipe149`, `OverRipe191`, `Decayed134` |

Tidak ada citra yang isinya hanya latar; semuanya masih menampilkan tandan atau sebagian besarnya. Crop ekstrem paling sering di `4Decayed` karena struktur tandan sudah kolaps dan memenuhi frame. Noise residual di kelas itu juga tertinggi (32,20), konsisten dengan serat kering dan pasir yang ikut terekam.

---

## 6. Anomaly & Data Integrity

### 6.1 File rusak

Semua 4.728 citra berhasil dibuka dan di-decode. Tidak ada file 0 byte, header rusak, atau gambar yang gagal dimuat.

### 6.2 Duplikat exact

SHA-256 menemukan satu pasang identik:

| File | Kelas | Split | Ukuran | SHA-256 |
| :--- | :--- | :--- | ---: | :--- |
| `Decayed321.jpg` | `4Decayed` | Training | 57.315 B | `8534ebbd…5c605e31` |
| `Decayed322.jpg` | `4Decayed` | Training | 57.315 B | `8534ebbd…5c605e31` |

Keduanya di Training, jadi bukan leakage lintas split, tetapi satu gambar dihitung dua kali saat training. Salah satunya dikeluarkan dari data latih bersih.

### 6.3 Near-duplicate lintas split

Deteksi memakai dHash dan pHash 64-bit. Satu pasangan dihitung sekali dengan jarak terkecil dari kedua metode, lalu dibandingkan ke ambang yang sama. Pada ≤6, dHash sendirian menemukan 22 pasangan dan pHash 25; gabungannya 36, jadi tidak ada metode yang mendominasi.

| Ambang | Gabungan | dHash | pHash | Lintas split | File train | File val | File test | Beda kelas |
| :---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| ≤ 0 | 2 | 2 | 1 | 1 | 1 | 1 | 0 | 0 |
| ≤ 4 | 19 | 9 | 12 | 12 | 10 | 7 | 7 | 0 |
| ≤ 6 | 36 | 22 | 25 | 21 | 19 | 9 | 13 | 1 |
| ≤ 8 | 61 | 46 | 38 | 35 | 31 | 16 | 21 | 7 |

Pada ambang ≤6 (ambang acuan):

- 21 pasangan lintas split: 12 Test–Train, 7 Train–Val, 2 Test–Val.
- 19 file train, 9 file validasi, dan 13 file test terlibat.
- 13 file test itu 1,81% dari 718; 10 di antaranya `0Immature`.
- Tidak ada pasangan beda kelas yang melintasi split. Satu pasangan beda kelas (`Decayed256` vs `OverRipe247`) keduanya di Training.

Pada ≤8, angka naik ke 35 pasangan lintas split dan 21 file test (2,93%). Ambang ≤8 dipakai sebagai batas atas; ≤6 lebih konservatif dan sudah menangkap pasangan yang benar-benar identik.

![Pasangan near-duplicate lintas split](../figures/eda_near_duplicate_pairs.png)

*Gambar 6 — Delapan pasangan lintas split dengan jarak hash terkecil. Objek, sudut, dan latar identik; beberapa hanya bergeser beberapa piksel.*

### 6.4 Kandidat mislabel

Tujuh pasangan beda kelas muncul pada ambang ≤8, semuanya dari dHash. pHash tidak menemukan satu pun, dan jarak pHash untuk ketujuh pasangan itu 20–35.

![Pasangan lintas kelas](../figures/eda_cross_class_pairs.png)

*Gambar 7 — Tujuh pasangan beda kelas dengan dHash ≤ 8.*

Inspeksi visual menunjukkan tandannya berbeda; kemiripan berasal dari tepi dan tekstur latar (tanah, kerikil, serasah). Tidak ada bukti mislabel, jadi label dataset dipertahankan.

### 6.5 Kebijakan leakage

- Normalisasi memakai skala tetap (`/255` untuk CNN scratch; `[-1, 1]` bawaan *pretrained*) tanpa menghitung statistik dari Validation/Test.
- Augmentasi hanya diterapkan pada Training setelah split.
- Test set tidak dipakai untuk memilih model atau hyperparameter.
- **Data latih bersih** berisi 3.286 citra: 3.306 citra latih dikurangi 19 citra near-duplicate lintas split dan satu duplikat identik (`Decayed321.jpg`/`Decayed322.jpg`).
- **Data uji bersih** berisi 705 citra, yaitu citra uji yang tidak terlibat pasangan lintas split mana pun.

Evaluasi utama tetap memakai test resmi 718 citra agar sebanding dengan eksperimen lain. Selisih metrik antara 718 dan 705 citra menunjukkan seberapa besar kontribusi kebocoran.

---

## 7. EDA Findings & Implications

### Finding 1 — Class imbalance

- **Finding:** Distribusi kelas tidak seimbang.
- **Evidence:** `2FullyRipe` 1.489 citra (31,49%) vs `4Decayed` 411 citra (8,69%), rasio 3,62:1.
- **Implication:** Model berpotensi bias ke kelas mayoritas; accuracy tinggi bisa menyembunyikan recall `4Decayed` yang rendah.
- **Proposed Action:** Evaluasi berbasis Macro F1 dan recall per kelas.

### Finding 2 — Split resmi stratified

- **Finding:** Proporsi kelas di tiap split hampir sama.
- **Evidence:** Deviasi maksimum 0,156 poin persentase dari proporsi total (`2FullyRipe`); selisih antar split maksimum 0,286 poin (`3OverRipe`).
- **Implication:** Perbandingan train/val/test adil; tidak perlu split ulang.
- **Proposed Action:** Pakai split resmi apa adanya.

### Finding 3 — Near-duplicate leakage lintas split

- **Finding:** Ada foto hampir identik antara train dan val/test.
- **Evidence:** 21 pasangan lintas split pada ambang ≤6; 19 file train, 9 file validasi, dan 13 file test terlibat. Contoh: `OverRipe217` (Train) vs `OverRipe219` (Val), `Immature324` (Train) vs `Immature325` (Test), `FullyRipe25` (Train) vs `FullyRipe26` (Val) dengan pHash 2.
- **Implication:** Evaluasi test tidak sepenuhnya independen; performa bisa sedikit inflasi, terutama `0Immature` (10 dari 13 file test yang terlibat).
- **Proposed Action:** Pakai data latih bersih (3.286 citra) untuk eksperimen pembanding; laporkan juga metrik pada data uji bersih (705 citra).

### Finding 4 — Resolusi dan format seragam

- **Finding:** Semua citra berformat sama.
- **Evidence:** 4.728/4.728 JPEG RGB 256×256, aspect ratio 1:1, EXIF orientation 1, ukuran 28,0–71,1 KB.
- **Implication:** Pipeline sederhana; tidak ada variasi resolusi atau format.
- **Proposed Action:** Resize ke input model (128×128 / 224×224) dan normalisasi skala tetap (`/255` atau bawaan *pretrained*).

### Finding 5 — Variasi pencahayaan dan bayangan

- **Finding:** Brightness dan bayangan bervariasi.
- **Evidence:** Brightness 61,68–185,25 (median 123,80); 39 citra < 80 dan 7 citra > 170; pada citra terparah 41,4% piksel < 30 dan 28,7% > 225; bayangan keras terlihat di sampel.
- **Implication:** Model bisa belajar kondisi cahaya, bukan fitur buah.
- **Proposed Action:** Augmentasi brightness ringan (±20%); hindari hue shift ekstrem karena warna adalah fitur utama.

### Finding 6 — Subset blur dan kontras rendah

- **Finding:** Sebagian kecil citra blur atau kontras rendah.
- **Evidence:** Laplacian variance minimum 750,75; 47 citra (0,99%) < 3.000 dan 217 (4,59%) < 6.000; terkonsentrasi di `1PartiallyRipe` (26) dan `0Immature` (11); contrast minimum 34,00.
- **Implication:** Fitur tekstur/warna tidak stabil dan kualitas label sulit diverifikasi.
- **Proposed Action:** Pertahankan di Test; evaluasi robustness terhadap blur dan pasang deteksi blur di aplikasi.

### Finding 7 — Background dominan dan occlusion

- **Finding:** Latar outdoor mendominasi sebagian citra; ada tangan/kaki/daun yang menutupi objek.
- **Evidence:** Audit 30 sampel: 2 memuat bagian tubuh orang, 5 tertutup pelepah/serasah, 4 terpotong tepi frame, 3 didominasi latar. Contoh: `OverRipe191`, `Decayed287`, `Immature65`, `Decayed196`.
- **Implication:** Model berpotensi memakai background sebagai shortcut dan confusion antar kelas dengan latar mirip.
- **Proposed Action:** Flip, rotasi kecil, zoom 0,9–1,1; hindari crop agresif; analisis error berdasarkan kondisi background.

### Finding 8 — Kemiripan visual kelas berdekatan

- **Finding:** `1PartiallyRipe`, `2FullyRipe`, dan `3OverRipe` punya transisi warna yang mirip.
- **Evidence:** Sampel visual menunjukkan merah-oranye bertahap; `4Decayed` paling berbeda tetapi hanya 411 citra.
- **Implication:** Confusion matrix kemungkinan besar off-diagonal antara 1–2–3; macro-F1 berisiko lebih rendah dari accuracy.
- **Proposed Action:** Fokus error analysis pada pasangan kelas berdekatan.

### Finding 9 — Duplikat exact dan kandidat lintas kelas

- **Finding:** Ada satu duplikat exact di training; kandidat lintas kelas dari dHash tidak terbukti mislabel.
- **Evidence:** `Decayed321`/`Decayed322` punya SHA-256 sama, keduanya Training/`4Decayed`; 7 pasangan dHash lintas kelas pada ambang 8, tetapi pHash tidak menemukan pasangannya (jarak 20–35) dan inspeksi visual menunjukkan tandan berbeda.
- **Implication:** Duplikat exact menambah bobot ganda; dHash sendirian terlalu longgar untuk klaim mislabel.
- **Proposed Action:** Drop satu dari `Decayed321`/`Decayed322`; audit label dengan pHash + inspeksi manual.

### Tabel Tindak Lanjut

| Temuan EDA | Implikasi | Tindak Lanjut |
| :--- | :--- | :--- |
| Class imbalance 3,62:1 | Bias ke kelas mayoritas; recall `4Decayed` rendah | Evaluasi dengan Macro F1 dan recall per kelas |
| Split stratified | Perbandingan adil | Pakai split resmi |
| Near-duplicate lintas split (21 pasangan) | Evaluasi tidak independen; `0Immature` terdampak | Data latih bersih 3.286 citra; metrik pembanding di data uji bersih 705 citra |
| Format seragam | Pipeline sederhana | Resize + normalisasi skala tetap / bawaan *pretrained* |
| Cahaya bervariasi dan clipping | Model bisa belajar pencahayaan | Augmentasi brightness ringan (±20%) |
| Blur/kontras rendah 47 citra | Fitur tidak stabil | Pertahankan di Test; evaluasi robustness blur dan deteksi blur di aplikasi |
| Background dominan dan occlusion | Risiko background shortcut | Flip, rotasi, zoom ringan; hindari crop agresif |
| Kelas berdekatan mirip | Confusion 1–2–3 | Error analysis pada pasangan kelas berdekatan |
| Duplikat exact | Bobot ganda | Drop `Decayed322` |

---

## 8. Kesimpulan

Dataset layak dipakai dengan split resmi. Tiga hal yang paling memengaruhi tahap berikutnya:

1. **Imbalance** — evaluasi harus berbasis macro-F1 dan recall per kelas, bukan accuracy.
2. **Near-duplicate leakage** — 21 pasangan lintas split pada ambang ≤6; data latih bersih (3.286 citra) dan data uji bersih (705 citra) dipakai sebagai pembanding, sementara test resmi tetap 718 citra.
3. **Kualitas visual** — cahaya, blur, occlusion, dan background dominan ditangani lewat augmentasi ringan dan flag kualitas, bukan dengan mengubah citra asli.
