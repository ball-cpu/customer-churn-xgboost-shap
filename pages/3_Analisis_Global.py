import streamlit as st
import pandas as pd
import shap
import matplotlib.pyplot as plt
from xgboost import XGBClassifier

# import style
import sys
from utils.ui import (
    page_header,
    section_header,
    metric_row,
)

st.set_page_config(page_title="Analisis Global", page_icon="📊", layout="wide")

sys.path.append(".")
from style import apply_style

apply_style()


from utils.loader import load_model

model, explainer = load_model()

# Header
page_header(
    "Analisis Global Churn",
    "Upload data pelanggan dalam format CSV untuk prediksi batch dan analisis SHAP.",
    "📊",
)

# =====================
# Disclaimer keamanan data
# =====================
st.info(
    "🔒 **Keamanan Data**: File yang diupload hanya diproses di memori secara lokal "
    "dan tidak disimpan ke server manapun. Data tidak akan keluar dari sesi ini."
)

# =====================
# Definisi fitur yang digunakan
# =====================
FEATURES = [
    "Account length",
    "International plan",
    "Voice mail plan",
    "Number vmail messages",
    "Total day minutes",
    "Total day calls",
    "Total eve minutes",
    "Total eve calls",
    "Total night minutes",
    "Total night calls",
    "Total intl minutes",
    "Total intl calls",
    "Customer service calls",
]

# =====================
# Upload CSV
# =====================
uploaded_file = st.file_uploader(
    "Upload file CSV data pelanggan",
    type=["csv"],
    help="File harus memiliki kolom yang sesuai dengan fitur model",
)

if uploaded_file is not None:
    try:
        # Baca data
        df_upload = pd.read_csv(uploaded_file)

        st.success(
            f"✅ File berhasil dimuat: {df_upload.shape[0]} baris, {df_upload.shape[1]} kolom"
        )

        # Tampilkan preview
        with st.expander("👁️ Preview Data (5 baris pertama)"):
            st.dataframe(df_upload.head())

        # =====================
        # Validasi kolom
        # =====================
        missing_cols = [col for col in FEATURES if col not in df_upload.columns]

        if missing_cols:
            st.error(f"❌ Kolom berikut tidak ditemukan dalam file: {missing_cols}")
            st.stop()

        # =====================
        # Preprocessing otomatis
        # =====================
        df_model = df_upload[FEATURES].copy()

        from utils.preprocessing import preprocess_dataframe

        df_model = preprocess_dataframe(df_model)

        # Pastikan semua kolom numerik
        df_model = df_model.apply(pd.to_numeric, errors="coerce").fillna(0)

        # =====================
        # Prediksi Batch
        # =====================
        section_header("🔮 Hasil Prediksi Batch")

        predictions = model.predict(df_model)
        probabilities = model.predict_proba(df_model)[:, 1]

        df_result = df_upload.copy()
        df_result["Prediksi"] = [
            "⚠️ Churn" if p == 1 else "✅ Tidak Churn" for p in predictions
        ]
        df_result["Probabilitas Churn (%)"] = (probabilities * 100).round(2)

        total = len(predictions)
        churn_count = predictions.sum()

        metric_row(
            [
                {
                    "label": "Total Pelanggan",
                    "value": total,
                },
                {
                    "label": "Prediksi Churn",
                    "value": churn_count,
                    "delta": f"{churn_count/total*100:.1f}%",
                },
                {
                    "label": "Tidak Churn",
                    "value": total - churn_count,
                },
            ]
        )

        # Tabel hasil
        st.dataframe(
            df_result[["Prediksi", "Probabilitas Churn (%)"] + FEATURES],
            width="stretch",
        )

        st.divider()

        # =====================
        # SHAP Summary Plot - Global
        # =====================
        section_header(
            "📈 SHAP Summary Plot — Interpretasi Global",
            "Fitur yang paling mempengaruhi prediksi churn secara keseluruhan.",
        )

        from utils.shap_utils import plot_summary, plot_waterfall

        with st.spinner("Menghitung SHAP Values..."):
            plot_summary(
                explainer,
                df_model,
            )

        st.divider()

        # =====================
        # SHAP Lokal - Pilih Pelanggan
        # =====================
        section_header(
            "🔍 Interpretasi Lokal — Analisis Per Pelanggan",
            "Pilih pelanggan untuk melihat interpretasi SHAP secara individual.",
        )

        selected_idx = st.number_input(
            "Nomor pelanggan (index)",
            min_value=0,
            max_value=len(df_model) - 1,
            value=0,
            step=1,
        )

        col_info, col_pred = st.columns(2)

        with col_info:
            st.markdown("**Data Pelanggan:**")
            st.dataframe(
                df_model.iloc[[selected_idx]].T.rename(columns={selected_idx: "Nilai"})
            )

        with col_pred:
            pred_label = predictions[selected_idx]
            pred_prob = probabilities[selected_idx]

            if pred_label == 1:
                st.error(f"⚠️ Prediksi: **CHURN**")
            else:
                st.success(f"✅ Prediksi: **TIDAK CHURN**")

            st.metric("Probabilitas Churn", f"{pred_prob*100:.1f}%")

        # Waterfall plot untuk pelanggan terpilih
        fig2, ax2 = plt.subplots()
        plot_waterfall(
            explainer,
            df_model.iloc[[selected_idx]],
        )

    except Exception as e:
        st.error(f"❌ Terjadi kesalahan: {str(e)}")

else:
    # Tampilkan panduan format file
    st.subheader("📋 Format File yang Diperlukan")
    st.markdown("File CSV harus memiliki kolom-kolom berikut:")

    contoh = pd.DataFrame(
        [
            {
                "Account length": 100,
                "International plan": "No",
                "Voice mail plan": "No",
                "Number vmail messages": 0,
                "Total day minutes": 180.0,
                "Total day calls": 100,
                "Total eve minutes": 200.0,
                "Total eve calls": 100,
                "Total night minutes": 200.0,
                "Total night calls": 100,
                "Total intl minutes": 10.0,
                "Total intl calls": 4,
                "Customer service calls": 1,
            }
        ]
    )

    st.dataframe(contoh, width="stretch")
    st.caption(
        "Kolom International plan dan Voice mail plan bisa berisi Yes/No atau Ya/Tidak"
    )
