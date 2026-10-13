# ChurnSight: Analisis Customer Churn

Aplikasi web untuk memprediksi dan menginterpretasi *customer churn* pada
industri telekomunikasi, dibangun sebagai bagian dari skripsi S1 Teknik
Informatika, Universitas Malikussaleh.

## Ringkasan

Sistem menggabungkan **XGBoost** (klasifikasi churn) dengan **SHAP**
(interpretasi model) di atas Streamlit. Model dilatih pada *Iranian Churn
Dataset* dari UCI Machine Learning Repository dan mencapai:

| Metrik    | Nilai  |
| --------- | -----: |
| Accuracy  | 95,44% |
| Precision | 81,82% |
| Recall    | 91,01% |
| F1-Score  | 86,17% |

Hasil evaluasi pada 570 sampel data uji (20% dari 2.850 observasi setelah
pembersihan duplikat).

## Fitur

- **Beranda**: ringkasan penelitian, metrik model, dan alur sistem.
- **Prediksi**: input data satu pelanggan, hasil prediksi churn beserta
  penjelasan SHAP waterfall untuk pelanggan tersebut.
- **Analisis Global**: unggah CSV berisi banyak pelanggan sekaligus untuk
  prediksi batch, dengan SHAP summary plot dan grafik pengaruh fitur secara
  agregat.

## Struktur Proyek

```text
.
├── Customer_Churn.py       # Entry point + navigasi (st.navigation)
├── style.py                 # Tema dan styling
├── requirements.txt
├── model/
│   └── model.json           # Model XGBoost terlatih
├── utils/
│   ├── constants.py          # Nama fitur, label UI, metrik, info dataset
│   ├── loader.py              # Load model + SHAP TreeExplainer (cached)
│   ├── predictor.py           # Prediksi individu dan batch
│   ├── preprocessing.py       # Validasi & penyiapan 13 fitur input
│   └── shap_utils.py          # Waterfall, beeswarm, grafik pengaruh global
└── pages/
    ├── 1_Beranda.py
    ├── 2_Prediksi.py
    └── 3_Analisis_Global.py
```

## Menjalankan Secara Lokal

```bash
pip install -r requirements.txt
streamlit run Customer_Churn.py
```

Aplikasi berjalan di `http://localhost:8501`.

## Format Data untuk Analisis Global

File CSV harus memiliki 13 kolom berikut, dengan nama persis (perhatikan
spasi ganda pada beberapa nama kolom):

`Call  Failure`, `Complains`, `Subscription  Length`, `Charge  Amount`,
`Seconds of Use`, `Frequency of use`, `Frequency of SMS`,
`Distinct Called Numbers`, `Age Group`, `Tariff Plan`, `Status`, `Age`,
`Customer Value`

Encoding: `Tariff Plan` (1 = Pay as you go, 2 = Contractual), `Status`
(1 = Aktif, 2 = Non-Aktif), `Complains` (0 = Tidak, 1 = Ya).

## Dataset & Model

- **Sumber**: Iranian Churn Dataset, UCI Machine Learning Repository
  (DOI: [10.24432/C5JW3Z](https://doi.org/10.24432/C5JW3Z))
- **Algoritma**: XGBoost (200 pohon, kedalaman maksimum 5, learning rate 0,1)
- **Interpretabilitas**: SHAP TreeExplainer

## Identitas Penelitian

| | |
|---|---|
| Peneliti | Muhammad Iqbal, 220170149 |
| Program Studi | Teknik Informatika |
| Institusi | Universitas Malikussaleh |
| Pembimbing 1 | Bustami, S.Si., M.Si., M.Kom. |
| Pembimbing 2 | Said Fadlan Anshari, S.Kom., M.Kom. |
| Tahun | 2026 |