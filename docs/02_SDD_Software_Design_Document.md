# Software Design Document (SDD)

> Project : ChurnSight
>
> Version : 1.0
>
> Status : Draft

---

# 1. Introduction

## 1.1 Purpose

Dokumen ini menjelaskan rancangan teknis aplikasi **ChurnSight**, meliputi struktur perangkat lunak, pembagian modul, alur data, dependensi antar komponen, serta prinsip implementasi yang digunakan selama pengembangan.

Dokumen ini menjadi acuan utama dalam proses implementasi agar seluruh komponen aplikasi dikembangkan secara konsisten, modular, dan mudah dipelihara.

---

## 1.2 Scope

SDD mencakup:

- Arsitektur aplikasi
- Struktur folder
- Modul aplikasi
- Alur data
- Dependensi
- Design System
- Error Handling
- Security Integration
- Future Scalability

---

# 2. Software Architecture

Aplikasi menggunakan arsitektur modular berbasis komponen (Modular Layered Architecture).

Setiap komponen memiliki tanggung jawab yang spesifik sehingga perubahan pada satu modul tidak memengaruhi modul lainnya secara langsung.

Arsitektur terdiri dari lima lapisan utama.

```text
Presentation Layer

↓

Business Logic Layer

↓

Machine Learning Layer

↓

Visualization Layer

↓

Assets Layer
```

---

# 3. Project Structure

```text
customer-churn/

│

├── .streamlit/
│
├── assets/
│   ├── css/
│   ├── icons/
│   ├── images/
│   └── sample_data/
│
├── docs/
│
├── models/
│   └── model.json
│
├── pages/
│   ├── 1_Beranda.py
│   ├── 2_Prediksi.py
│   └── 3_Analisis_Global.py
│
├── utils/
│   ├── constants.py
│   ├── loader.py
│   ├── preprocessing.py
│   ├── validator.py
│   ├── predictor.py
│   ├── shap_utils.py
│   ├── style.py
│   └── helpers.py
│
├── Customer_Churn.py
│
├── requirements.txt
│
└── README.md
```

---

# 4. Module Description

## 4.1 Customer_Churn.py

Application Entry Point.

Responsibilities:

- konfigurasi Streamlit
- redirect halaman awal
- inisialisasi aplikasi

---

## 4.2 Pages

Presentation Layer.

Responsibilities:

- menerima input pengguna
- menampilkan visualisasi
- memanggil business logic

Pages tidak boleh berisi proses machine learning.

---

## 4.3 Loader

Responsibilities:

- load model
- cache model
- load SHAP explainer

Output:

- XGBoost Model
- TreeExplainer

---

## 4.4 Validator

Responsibilities:

- validasi upload
- validasi kolom
- validasi tipe data
- validasi nilai

Validator tidak melakukan prediksi.

---

## 4.5 Preprocessing

Responsibilities:

- encoding
- type conversion
- cleaning
- data preparation

Output:

Data siap diprediksi.

---

## 4.6 Predictor

Responsibilities:

- menjalankan model
- menghitung probabilitas
- mengembalikan hasil prediksi

Output:

Prediction

Probability

---

## 4.7 SHAP Utilities

Responsibilities:

- membuat waterfall plot
- summary plot
- feature importance

---

## 4.8 Style

Responsibilities:

- load CSS
- load fonts
- design system

---

## 4.9 Helpers

Utility kecil yang digunakan bersama.

Contoh:

- formatter
- converter
- reusable function

---

# 5. Data Flow

Individual Prediction

```text
User

↓

Input Form

↓

Validator

↓

Preprocessing

↓

Predictor

↓

SHAP

↓

Visualization

↓

Result
```

---

Batch Prediction

```text
CSV Upload

↓

Validator

↓

Preprocessing

↓

Predictor

↓

Summary

↓

SHAP

↓

Visualization

↓

Export
```

---

# 6. Dependency Flow

```text
Pages

↓

Utils

↓

Model

↓

SHAP

↓

Visualization
```

Pages tidak boleh saling bergantung.

Seluruh logika ditempatkan pada folder utils.

---

# 7. Design System Integration

Design System dipusatkan pada folder:

```text
assets/css
```

Seluruh halaman menggunakan style yang sama.

Komponen yang distandarkan:

- Button
- Card
- Metric
- Typography
- Sidebar
- Form
- Alert
- Table

---

# 8. Error Handling Strategy

Setiap modul bertanggung jawab menangani kesalahan pada levelnya.

Validator

↓

memberikan pesan validasi.

Predictor

↓

mengembalikan hasil prediksi.

UI

↓

menampilkan pesan yang mudah dipahami.

---

# 9. Security Integration

Setiap modul mengikuti Security Architecture.

Validator

↓

mencegah input tidak valid.

Loader

↓

memastikan model berhasil dimuat.

Predictor

↓

tidak menyimpan data.

Pages

↓

tidak melakukan logging data pelanggan.

---

# 10. Coding Standards

Project mengikuti prinsip berikut.

- DRY (Don't Repeat Yourself)
- Single Responsibility Principle
- Modular Programming
- Readability First
- Maintainability
- Explicit is Better Than Implicit

---

# 11. Scalability

Struktur dirancang agar mendukung pengembangan berikut.

- Multiple Model
- REST API
- Docker
- Authentication
- Database
- Dashboard Analytics
- Cloud Deployment

---

# 12. Implementation Roadmap

Tahapan implementasi mengikuti dokumen:

Project Roadmap

↓

Blueprint

↓

Security Architecture

↓

Software Design Document

↓

Implementation

↓

Testing

↓

Deployment

---

# SDD Summary

Software Design Document menjadi acuan utama selama proses implementasi.

Seluruh perubahan struktur aplikasi harus mengikuti prinsip modular, maintainable, dan secure yang telah ditetapkan dalam dokumen ini.
