# Security Architecture

> Version : 1.0
> Status : Draft

---

# 1. Overview

Dokumen ini menjelaskan arsitektur keamanan (Security Architecture) pada aplikasi **ChurnSight**.

Tujuan utama dokumen ini adalah memastikan bahwa aplikasi mampu memproses data pelanggan secara aman, menjaga kerahasiaan informasi, meminimalkan risiko kesalahan pengguna, serta meningkatkan keandalan sistem ketika digunakan untuk melakukan prediksi customer churn.

Walaupun aplikasi ini tidak menggunakan database maupun autentikasi pengguna, keamanan tetap menjadi aspek penting karena data yang diproses dapat berupa data pelanggan yang bersifat sensitif.

---

# 2. Security Objectives

Aplikasi dirancang untuk memenuhi tujuan keamanan berikut.

- Menjaga kerahasiaan data pelanggan.
- Mencegah pemrosesan data yang tidak valid.
- Menjaga integritas model machine learning.
- Menghindari penyimpanan data sensitif.
- Menjamin kestabilan aplikasi ketika menerima berbagai jenis input.

---

# 3. Security Principles

Pengembangan aplikasi mengikuti beberapa prinsip keamanan berikut.

## 3.1 Input Validation

Seluruh data yang diterima harus divalidasi sebelum diproses.

---

## 3.2 Data Minimization

Aplikasi hanya memproses data yang benar-benar dibutuhkan oleh model.

Data lain akan diabaikan.

---

## 3.3 Memory-only Processing

Seluruh file yang diunggah hanya diproses di memori (RAM).

Aplikasi tidak menyimpan salinan file pelanggan pada media penyimpanan.

---

## 3.4 Fail Secure

Apabila validasi gagal, proses prediksi akan dihentikan.

Aplikasi tidak akan memproses data yang tidak valid.

---

## 3.5 Least Information Exposure

Pesan kesalahan yang ditampilkan kepada pengguna hanya berisi informasi yang diperlukan.

Informasi internal aplikasi tidak ditampilkan kepada pengguna.

---

# 4. Threat Model

| Potensi Ancaman                         | Dampak                                 | Mitigasi                                |
| --------------------------------------- | -------------------------------------- | --------------------------------------- |
| File bukan CSV                          | Prediksi gagal                         | Validasi ekstensi file                  |
| Kolom tidak sesuai                      | Prediksi salah                         | Validasi nama kolom                     |
| Nilai kosong                            | Error model                            | Sanitasi data                           |
| Nilai bukan numerik                     | Error preprocessing                    | Konversi dan validasi tipe data         |
| File terlalu besar                      | Penggunaan memori berlebih             | Batas ukuran file                       |
| Model berubah                           | Prediksi tidak valid                   | Pemeriksaan integritas model (opsional) |
| Formula Injection pada CSV hasil ekspor | Risiko saat file dibuka di spreadsheet | Sanitasi nilai sebelum ekspor           |

---

# 5. Input Validation

Data pelanggan akan melalui beberapa tahapan validasi.

1. Validasi format file.
2. Validasi ukuran file.
3. Validasi nama kolom.
4. Validasi jumlah kolom.
5. Validasi tipe data.
6. Validasi nilai kosong.
7. Validasi rentang nilai.
8. Sanitasi data.

Apabila salah satu proses gagal, prediksi tidak akan dilakukan.

---

# 6. File Validation Policy

Aplikasi hanya menerima file dengan ketentuan berikut.

| Parameter       | Aturan                            |
| --------------- | --------------------------------- |
| Format          | CSV                               |
| Encoding        | UTF-8 (diutamakan)                |
| Ukuran maksimum | Akan ditentukan pada implementasi |
| Header          | Wajib tersedia                    |
| Kolom           | Harus sesuai dengan fitur model   |

---

# 7. Data Privacy

Untuk menjaga kerahasiaan data pelanggan, aplikasi menerapkan kebijakan berikut.

- Tidak menggunakan database.
- Tidak menyimpan file upload.
- Tidak melakukan logging data pelanggan.
- Tidak membagikan data ke layanan pihak ketiga.
- Seluruh proses dilakukan di dalam sesi pengguna.

---

# 8. Model Security

Model machine learning disimpan dalam format native XGBoost (`model.json`).

Pada pengembangan selanjutnya dapat ditambahkan pemeriksaan integritas menggunakan SHA-256 untuk memastikan model tidak mengalami perubahan yang tidak sah.

---

# 9. Error Handling

Kesalahan yang terjadi selama proses prediksi akan ditangani dengan prinsip berikut.

- Menampilkan pesan yang mudah dipahami pengguna.
- Tidak menampilkan stack trace internal.
- Menghentikan proses ketika validasi gagal.
- Memberikan petunjuk perbaikan apabila memungkinkan.

---

# 10. Future Security Improvements

Beberapa fitur keamanan yang direncanakan untuk pengembangan berikutnya antara lain.

- HTTPS Deployment
- Authentication
- Authorization
- Audit Log
- Enkripsi data
- Digital Signature untuk model machine learning

---

# Security Summary

Security diterapkan sebagai bagian dari proses pengembangan aplikasi, bukan sebagai fitur tambahan di akhir proyek.

Seluruh modul yang akan dikembangkan harus mengikuti prinsip keamanan yang telah ditetapkan pada dokumen ini.
