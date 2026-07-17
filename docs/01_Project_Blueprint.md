# ChurnSight Project Blueprint

Version : 1.0

---

# 1. Project Overview

## Project Name

ChurnSight

## Project Type

Machine Learning Web Application

## Purpose

Membangun aplikasi web yang mampu:

- memprediksi kemungkinan customer churn menggunakan XGBoost,
- menjelaskan alasan di balik prediksi menggunakan SHAP,
- membantu pengguna memahami faktor-faktor yang memengaruhi keputusan model secara global maupun individual.

---

# 2. Main Objectives

## Functional

- Prediksi churn pelanggan individual
- Prediksi batch menggunakan CSV
- Visualisasi SHAP lokal
- Visualisasi SHAP global
- Ekspor hasil prediksi

## Non Functional

- Mudah digunakan
- Aman terhadap data sensitif
- Struktur kode modular
- Mudah dikembangkan
- Mudah dipelihara
- Siap untuk deployment

---

# 3. Target Users

- Mahasiswa
- Peneliti
- Dosen
- Data Analyst
- Data Scientist

---

# 4. Technology Stack

Frontend

- Streamlit

Machine Learning

- XGBoost

Explainable AI

- SHAP

Programming Language

- Python

Visualization

- Matplotlib

Version Control

- Git

Deployment

- Streamlit Community Cloud (Development)
- Server Deployment (Future)

---

# 5. Proposed Project Structure

customer-churn/

```text
customer-churn/
│
├── .streamlit/
│
├── assets/
│   ├── css/
│   ├── icons/
│   └── images/
│
├── docs/
│
├── models/
│
├── pages/
│
├── utils/
│
├── Customer_Churn.py
│
├── requirements.txt
│
└── README.md
```

---

# 6. Module Responsibilities

## Customer_Churn.py

Application entry point.

---

## Pages

Berisi seluruh halaman aplikasi.

- Home
- Individual Prediction
- Global Analysis

---

## Utils

Berisi seluruh business logic.

Contoh:

- loader.py
- preprocessing.py
- validator.py
- shap_utils.py
- constants.py
- style.py

---

## Models

Menyimpan model machine learning.

Saat ini:

- model.json

---

## Assets

Berisi seluruh aset visual.

- CSS
- Logo
- Icon
- Illustration

---

## Docs

Dokumentasi pengembangan proyek.

---

# 7. Application Workflow

User

↓

Open Application

↓

Choose Feature

↓

Input Data

↓

Validation

↓

Preprocessing

↓

Prediction

↓

SHAP Explanation

↓

Visualization

↓

Result

---

# 8. Security Principles

Aplikasi menerapkan prinsip keamanan sebagai berikut:

- Tidak menyimpan data pelanggan.
- Seluruh data diproses di memori.
- Validasi file upload.
- Validasi tipe data.
- Sanitasi input.
- Error handling.
- Tidak melakukan logging data sensitif.

---

# 9. UI/UX Principles

Design Style

Neo Brutalism

Design Goals

- Clean
- Modern
- High Contrast
- Readable
- Responsive
- Consistent

---

# 10. Coding Principles

Project dikembangkan menggunakan prinsip:

- Single Responsibility Principle
- Don't Repeat Yourself (DRY)
- Modular Programming
- Readability First
- Maintainability

---

# 11. Git Workflow

main

↓

develop

↓

gpt

Seluruh pengembangan dilakukan pada branch **gpt**.

Perubahan yang telah direview dipindahkan ke **develop**.

Versi stabil dipindahkan ke **main**.

---

# 12. Future Enhancements

- Authentication
- Database
- REST API
- Docker
- Dark Mode
- Multi-language
- PDF Report
- Interactive SHAP Visualization

---

# Blueprint Status

🚧 Draft Version 1.0
