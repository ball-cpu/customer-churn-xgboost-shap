# Testing Plan

> Project : ChurnSight
>
> Version : 1.0
>
> Status : Draft

---

# 1. Overview

Dokumen ini menjelaskan rencana pengujian aplikasi **ChurnSight** untuk memastikan bahwa seluruh fitur berjalan sesuai kebutuhan, menghasilkan prediksi yang benar, menjaga keamanan data pelanggan, serta memberikan pengalaman pengguna yang baik.

Pengujian dilakukan secara bertahap mulai dari validasi fungsi dasar hingga pengujian keamanan dan performa aplikasi.

---

# 2. Testing Objectives

Tujuan pengujian meliputi:

- Memastikan seluruh fitur berjalan dengan benar.
- Memastikan model machine learning berhasil melakukan prediksi.
- Memastikan visualisasi SHAP ditampilkan dengan benar.
- Memastikan validasi input bekerja sesuai aturan.
- Memastikan aplikasi aman terhadap input yang tidak valid.
- Memastikan data pelanggan tidak disimpan selama proses prediksi.

---

# 3. Testing Scope

Modul yang akan diuji meliputi:

| Modul                 | Status  |
| --------------------- | ------- |
| Landing Page          | Planned |
| Individual Prediction | Planned |
| Global Analysis       | Planned |
| Model Loader          | Planned |
| Validator             | Planned |
| Preprocessing         | Planned |
| Predictor             | Planned |
| SHAP Visualization    | Planned |
| Export Result         | Planned |

---

# 4. Testing Types

## 4.1 Functional Testing

Menguji apakah setiap fitur berjalan sesuai kebutuhan.

Contoh:

- Tombol prediksi berfungsi.
- Model berhasil dimuat.
- Hasil prediksi muncul.
- SHAP berhasil ditampilkan.
- Upload CSV berhasil diproses.

---

## 4.2 Validation Testing

Menguji seluruh proses validasi input.

Contoh:

- Kolom kurang.
- Kolom berlebih.
- Nilai kosong.
- Nilai negatif.
- Format data salah.

---

## 4.3 Security Testing

Menguji kemampuan aplikasi menangani data yang tidak valid maupun potensi penyalahgunaan.

Contoh:

- Upload file selain CSV.
- Upload file rusak.
- Upload file terlalu besar.
- Formula Injection pada data ekspor.
- Data sensitif tidak tersimpan.

---

## 4.4 Performance Testing

Mengukur performa aplikasi.

Parameter yang diamati:

- Waktu memuat model.
- Waktu prediksi individual.
- Waktu prediksi batch.
- Waktu perhitungan SHAP.
- Penggunaan memori.

---

## 4.5 Usability Testing

Evaluasi kemudahan penggunaan aplikasi.

Aspek yang diamati:

- Kemudahan navigasi.
- Kejelasan informasi.
- Konsistensi tampilan.
- Responsivitas antarmuka.
- Kemudahan memahami hasil prediksi.

---

# 5. Test Environment

| Komponen             | Keterangan      |
| -------------------- | --------------- |
| Operating System     | Windows / Linux |
| Browser              | Chrome, Edge    |
| Framework            | Streamlit       |
| Programming Language | Python          |
| Machine Learning     | XGBoost         |
| Explainable AI       | SHAP            |

---

# 6. Test Scenarios

## Individual Prediction

| No  | Skenario              | Expected Result         |
| --- | --------------------- | ----------------------- |
| 1   | Input valid           | Prediksi berhasil       |
| 2   | Nilai kosong          | Validasi gagal          |
| 3   | Nilai di luar rentang | Validasi gagal          |
| 4   | Semua nilai minimum   | Prediksi tetap berjalan |
| 5   | Semua nilai maksimum  | Prediksi tetap berjalan |

---

## Global Analysis

| No  | Skenario            | Expected Result         |
| --- | ------------------- | ----------------------- |
| 1   | Upload CSV valid    | Prediksi batch berhasil |
| 2   | Upload file TXT     | Ditolak                 |
| 3   | Kolom tidak lengkap | Ditolak                 |
| 4   | Header salah        | Ditolak                 |
| 5   | CSV kosong          | Ditolak                 |

---

## SHAP

| No  | Skenario           | Expected Result |
| --- | ------------------ | --------------- |
| 1   | Waterfall Plot     | Tampil          |
| 2   | Summary Plot       | Tampil          |
| 3   | Feature Importance | Benar           |

---

# 7. Acceptance Criteria

Aplikasi dinyatakan siap digunakan apabila:

- Seluruh fitur utama berjalan tanpa error.
- Seluruh validasi berhasil diterapkan.
- Seluruh visualisasi tampil dengan benar.
- Tidak ditemukan kebocoran data pelanggan.
- Tidak terdapat error kritis selama pengujian.

---

# 8. Future Automated Testing

Pengujian otomatis yang direncanakan meliputi:

- Unit Testing
- Integration Testing
- Regression Testing
- Performance Benchmark
- Security Regression Test

---

# Testing Summary

Seluruh proses pengujian dilakukan untuk memastikan bahwa aplikasi ChurnSight memenuhi aspek fungsional, keamanan, performa, dan kemudahan penggunaan sebelum dipublikasikan maupun digunakan sebagai luaran penelitian.
