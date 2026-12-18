# Siapa yang perlu didampingi lebih dulu?

Final Project Unsupervised Machine Learning (USML), S1 Sains Data, Departemen Statistika, FSAD ITS (Gasal 2026/2027).

## 1. Tujuan proyek

Mengelompokkan 4.424 mahasiswa sarjana (1 baris = 1 mahasiswa) dari 19 fitur data campuran (9 numerik, 8 biner, 1 ordinal, 1 nominal) dengan membandingkan K-Means, Gower-PAM, dan K-Prototypes untuk menentukan prioritas dan bentuk pendampingan akademik.

## 2. Anggota dan kontribusi

| No | Nama | NRP | Kontribusi |
| :-: | :--- | :---: | :--- |
| 1 | Rahardian Putra | 5052231018 | Rumusan masalah, EDA, audit 37 menjadi 19 fitur, `RobustScaler`, matriks jarak Gower, dan alur notebook utama. |
| 2 | Arya Avani Az Azhar | 5052231041 | Implementasi 3 model, sensitivitas gamma, stabilitas 20 *seed* & 20 *subsampling* 80%, ketahanan skaler, serta ablasi fitur dan bobot akademik. |
| 3 | Kiagus Arif Rahman | 5052231038 | Profil 19 fitur pada satuan asli, evaluasi deskriptif `status_akhir`, *baseline* aturan nilai nol & koreksi data tersensor, infografis PDF, dan `README.md`. |

## 3. Sumber data dan cara akses

Realinho dkk. (2021), *Predict Students' Dropout and Academic Success*, UCI ML Repository #697 (4.424 baris x 37 kolom, 0 *missing value*, 0 duplikat, pemisah `;`, `utf-8-sig`):
- DOI: https://doi.org/10.24432/C5MC89
- Dataset: https://archive.ics.uci.edu/dataset/697/predict+students+dropout+and+academic+success

Kolom `Target` (`status_akhir`: Lulus 49,93%, Putus Kuliah 32,12%, Masih Aktif 17,95%) dikeluarkan dari fitur, jarak, dan pelatihan untuk mencegah *data leakage*, dan hanya dipakai pasca-clustering. Unduh arsip UCI lalu letakkan `data.csv` atau `predict+students+dropout+and+academic+success.zip` di folder notebook; jika belum ada, sel 3 mengunduh otomatis.

## 4. Tautan notebook publik

- Berkas utama: [`USML_Final_Project_Kel_12.ipynb`](https://github.com/patrudd/final-project-usml/blob/main/USML_Final_Project_Kel_12.ipynb)
- Jalankan langsung di Google Colab: [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/patrudd/final-project-usml/blob/main/USML_Final_Project_Kel_12.ipynb)
- Infografis 1 halaman: [`infografis.pdf`](https://github.com/patrudd/final-project-usml/blob/main/infografis.pdf) · Preview gambar: [`infografis.png`](https://github.com/patrudd/final-project-usml/blob/main/infografis.png)

## 5. Cara menjalankan

1. Gunakan Python 3.11 (minimal 3.10) dan pasang dependensi:
   ```bash
   pip install numpy==2.4.6 pandas==3.0.2 scikit-learn==1.8.0 matplotlib==3.10.9 seaborn==0.13.2 kmodes==0.12.2
   ```
   Di Google Colab/Jupyter, sel 1 otomatis memasang `kmodes==0.12.2` bila belum ada tanpa menimpa pustaka bawaan Colab.
2. Jalankan *Restart & Run All* dari atas (~3 sampai 4 menit pada laptop standar; terlama di tahap 4.1). Ubah `n_jobs=-1` ke `1` pada `KPrototypes` bila memori terbatas.
3. Sel terakhir (tahap 6) memverifikasi kecocokan 46 angka narasi terhadap output kode.

## 6. Ringkasan hasil dan keterbatasan

Model terpilih adalah K-Prototypes (`k=4`, gamma 0,5571, `RobustScaler`). Pada 20 *subsampling* 80%, ARI rata-rata mencapai 0,9725 (K-Means `k=4`), 0,9502 (K-Prototypes `k=4`; 20 *seed* 0,9964), 0,8957 (Gower-PAM `k=4` prosedur setara; 20 *seed* 0,6548), dan 0,7296 (K-Prototypes `k=3`). K-Prototypes `k=4` dipilih untuk menyertakan fitur finansial (beasiswa, tunggakan), lebih stabil lintas *seed* dan lebih selaras dengan `status_akhir` (ARI 0,2223 vs 0,1065) daripada Gower-PAM, serta memisahkan C3.

| Profil | Anggota | Putus kuliah | Kasus final (tanpa Aktif) | Ciri utama |
|---|---:|---:|---:|---|
| C0 · Tinggi dan stabil | 1.935 (43,7%) | 9,3% (180) | 10,5% | Lulus 79,0%, nilai 13,33 ke 13,29, UKT lancar 96,1%, beasiswa 36,5%. |
| C1 · Menengah | 1.594 (36,0%) | 31,1% (496) | 45,0% | Aktif 30,9%, nilai 11,90 ke 11,89, kelas malam 17,0%. |
| C2 · Median tetap nol | 701 (15,8%) | 80,5% (564) | 88,3% | Nilai 0,00 di kedua semester, memuat seluruh 180 `tanpa_sks` (25,7%). |
| C3 · Turun tajam | 194 (4,4%) | 93,3% (181) | 100,0% | Lulus 0,0%, nilai 11,75 ke 0,00, tunggakan 22,2%. |

C2+C3 mencakup 895 mahasiswa (20,2%) dan 745 kasus putus kuliah (52,4%; 83,2% di dalamnya). Aturan satu baris `nilai_sem2 == 0` menjaring 870 mahasiswa (83,6% putus, cakupan 51,2%) dengan irisan 870/895 (97,2%), sehingga nilai tambah clustering ada pada pemisahan C0 vs C1 tanpa *threshold* manual dan pemetaan profil akademik-finansial serempak.

Keterbatasan dan cek wajib:
- Skaler & gamma: `RobustScaler` vs `StandardScaler` menghasilkan ARI 0,3863 (K-Prototypes) dan 0,4048 (K-Means); C2 kokoh (689/701 = 98,3% di cluster nol), sedangkan C3 melebur (53/194 ke cluster nol, 130/194 ke menengah-bawah 54,2%; gabungan C2+C3 82,9% di cluster nol dan 98,8% di dua cluster teratas).
- Ablasi & bobot akademik (tahap 4.1b): tambah prodi & jalur masuk (21 fitur: ARI 0,9427; C2 700/701; C3 194/194) atau 7 variabel banyak level (26 fitur: ARI 0,6976; C2 698/701; C3 194/194) tidak memecah C2/C3; bobot blok akademik 50:50 menurunkan ARI ke 0,3815 (status 0,1162) dan meleburkan C3 (68/194), sedangkan reduksi redundansi ke 6 numerik menjaga C2 (701/701) dan C3 (194/194) utuh (ARI 0,4008).
- Data tersensor & cakupan: `Masih Aktif` belum final (C1 30,9%, putus kasus final 45,0%), data berasal dari 1 institusi di Portugal dan memakai nilai akhir semester 2. Sebelum peringatan dini awal semester 2, bangun ulang model dengan fitur saat itu, verifikasi 180 mahasiswa `tanpa_sks`, serta kalibrasi ulang skaler dan gamma pada angkatan baru.

## 7. Deklarasi penggunaan AI

- Alat AI: Google Antigravity (Gemini) dan Canva.
- Tujuan penggunaan: Audit metodologi dan konsistensi kode, perbaikan evaluasi PAM dan visualisasi boxplot, pemeriksaan konsistensi angka, serta penataan tata letak infografis.
- Bagian yang dibantu: Kode `USML_Final_Project_Kel_12.ipynb` dan tata letak `infografis.pdf`.
- Verifikasi oleh tim: Tim meninjau seluruh perubahan, menjalankan *Restart & Run All* pada `data.csv` UCI #697, memastikan 46/46 pemeriksaan tahap 6 berstatus OK, mengecek grafik secara visual, dan menyinkronkan angka pada infografis serta `README.md`.

Tim bertanggung jawab penuh atas seluruh kode, analisis, visualisasi, dan kesimpulan yang dikumpulkan.
