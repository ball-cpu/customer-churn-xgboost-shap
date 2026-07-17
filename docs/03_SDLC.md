# Software Development Life Cycle (SDLC)

> Project : ChurnSight
>
> Development Model : Agile (Iterative Development)
>
> Version : 1.0

---

# 1. Introduction

Pengembangan aplikasi **ChurnSight** menggunakan metode **Agile Development** dengan pendekatan iteratif.

Metode ini dipilih karena proses pengembangan aplikasi dilakukan secara bertahap, dimulai dari pembangunan model machine learning, dilanjutkan dengan pengembangan aplikasi web, kemudian dilakukan penyempurnaan fitur, peningkatan keamanan, pengujian, hingga deployment.

Pendekatan iteratif memungkinkan setiap fitur dievaluasi dan disempurnakan secara berkelanjutan berdasarkan hasil implementasi maupun masukan selama proses penelitian.

---

# 2. Reasons for Choosing Agile

Metode Agile dipilih dengan beberapa pertimbangan berikut.

- Struktur aplikasi masih dapat berkembang.
- Antarmuka pengguna mengalami beberapa kali penyempurnaan.
- Fitur keamanan dirancang secara bertahap.
- Pengembangan dilakukan secara modular sehingga setiap modul dapat dikembangkan secara independen.
- Mempermudah proses evaluasi selama penelitian berlangsung.

---

# 3. Development Phases

## Phase 1 — Planning

Tahap awal dilakukan untuk menentukan tujuan penelitian, kebutuhan sistem, teknologi yang digunakan, serta perancangan arsitektur perangkat lunak.

Output:

- Project Roadmap
- Project Blueprint
- Software Design Document
- Security Architecture

---

## Phase 2 — Refactoring

Tahap ini berfokus pada penyusunan struktur proyek agar modular, mudah dipelihara, dan mudah dikembangkan.

Aktivitas:

- Reorganisasi folder
- Pemisahan business logic
- Penyusunan modul utilitas
- Penyusunan Design System

Output:

- Struktur proyek baru

---

## Phase 3 — Implementation

Pada tahap ini seluruh fitur aplikasi mulai dikembangkan.

Fitur utama meliputi:

- Landing Page
- Prediksi Individual
- Analisis Global
- Visualisasi SHAP
- Validasi Data
- Keamanan Upload

Output:

- Aplikasi berfungsi sesuai kebutuhan

---

## Phase 4 — Testing

Seluruh fitur diuji untuk memastikan aplikasi berjalan dengan baik.

Jenis pengujian meliputi:

- Functional Testing
- Security Testing
- Performance Testing
- User Acceptance Testing (UAT)

Output:

- Laporan hasil pengujian

---

## Phase 5 — Deployment

Tahap akhir berupa persiapan aplikasi agar siap digunakan.

Aktivitas:

- Optimasi aplikasi
- Final review
- Penyusunan dokumentasi
- Deployment

Output:

- Release Version

---

# 4. Iterative Development

Pengembangan dilakukan melalui beberapa iterasi.

Iteration 1

Planning

↓

Architecture

↓

Refactoring

Iteration 2

Landing Page

↓

Prediction Module

↓

Testing

Iteration 3

Global Analysis

↓

SHAP

↓

Testing

Iteration 4

Security

↓

Optimization

↓

Deployment

Setiap iterasi menghasilkan peningkatan terhadap aplikasi tanpa harus mengulang seluruh proses pengembangan.

---

# 5. Deliverables

| Phase          | Deliverable             |
| -------------- | ----------------------- |
| Planning       | Blueprint, SDD, Roadmap |
| Refactoring    | Struktur Proyek Baru    |
| Implementation | Seluruh Modul Aplikasi  |
| Testing        | Laporan Pengujian       |
| Deployment     | Aplikasi Siap Digunakan |

---

# 6. Advantages of Agile for This Project

Penerapan Agile memberikan beberapa keuntungan.

- Perubahan kebutuhan dapat diakomodasi dengan mudah.
- Struktur aplikasi tetap modular.
- Memudahkan proses evaluasi.
- Risiko kesalahan implementasi dapat dikurangi.
- Dokumentasi berkembang seiring perkembangan aplikasi.

---

# SDLC Summary

Pengembangan ChurnSight menggunakan pendekatan Agile karena memberikan fleksibilitas dalam pengembangan aplikasi berbasis machine learning yang masih terus mengalami penyempurnaan selama proses penelitian.

Setiap fase menghasilkan keluaran yang menjadi dasar bagi fase berikutnya sehingga proses pengembangan berlangsung secara terstruktur dan terdokumentasi.
