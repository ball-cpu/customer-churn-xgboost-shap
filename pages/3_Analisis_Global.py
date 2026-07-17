import streamlit as st
import pickle
import numpy as np
import pandas as pd
import shap
import matplotlib.pyplot as plt
from xgboost import XGBClassifier

# import style
import sys

st.set_page_config(page_title="Analisis Global", page_icon="📊", layout="wide")

sys.path.append(".")
from style import apply_style

apply_style()


# =====================
# Load Model
# =====================
@st.cache_resource
def load_model():
    model = XGBClassifier()
    model.load_model("model/model.json")
    explainer = shap.TreeExplainer(model)
    return model, explainer


model, explainer = load_model()

# =====================
# Header
# =====================
st.title("📊 Analisis Global Churn")
st.markdown(
    "Upload data pelanggan dalam format CSV untuk prediksi batch dan analisis SHAP secara menyeluruh."
)
st.divider()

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
        # Preprocessing otomatis
        df_model = df_upload[FEATURES].copy()

        # Encode Yes/No jika masih string
        for col in ["International plan", "Voice mail plan"]:
            if df_model[col].dtype == object:
                df_model[col] = (
                    df_model[col]
                    .map({"Yes": 1, "No": 0, "Ya": 1, "Tidak": 0})
                    .fillna(0)
                    .astype(int)
                )

        # Pastikan semua kolom numerik
        df_model = df_model.apply(pd.to_numeric, errors="coerce").fillna(0)

        # =====================
        # Prediksi Batch
        # =====================
        st.subheader("🔮 Hasil Prediksi Batch")

        predictions = model.predict(df_model)
        probabilities = model.predict_proba(df_model)[:, 1]

        df_result = df_upload.copy()
        df_result["Prediksi"] = [
            "⚠️ Churn" if p == 1 else "✅ Tidak Churn" for p in predictions
        ]
        df_result["Probabilitas Churn (%)"] = (probabilities * 100).round(2)

        # Ringkasan
        col1, col2, col3 = st.columns(3)
        total = len(predictions)
        churn_count = predictions.sum()

        with col1:
            st.metric("Total Pelanggan", total)
        with col2:
            st.metric(
                "Prediksi Churn", churn_count, delta=f"{churn_count/total*100:.1f}%"
            )
        with col3:
            st.metric("Prediksi Tidak Churn", total - churn_count)

        # Tabel hasil
        st.dataframe(
            df_result[["Prediksi", "Probabilitas Churn (%)"] + FEATURES],
            width="stretch",
        )

        st.divider()

        # =====================
        # SHAP Summary Plot - Global
        # =====================
        st.subheader("📈 SHAP Summary Plot — Interpretasi Global")
        st.caption("Fitur yang paling mempengaruhi prediksi churn secara keseluruhan")

        with st.spinner("Menghitung SHAP values..."):
            shap_values = explainer.shap_values(df_model)

        fig1, ax1 = plt.subplots()
        shap.summary_plot(shap_values, df_model, plot_type="dot", show=False)
        plt.title("SHAP Summary Plot — Pengaruh Fitur terhadap Churn")
        plt.tight_layout()
        st.pyplot(fig1)
        plt.close()

        st.divider()

        # =====================
        # SHAP Lokal - Pilih Pelanggan
        # =====================
        st.subheader("🔍 Interpretasi Lokal — Analisis Per Pelanggan")
        st.caption(
            "Pilih nomor pelanggan untuk melihat alasan prediksi secara individual"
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
        shap.plots.waterfall(
            shap.Explanation(
                values=shap_values[selected_idx],
                base_values=explainer.expected_value,
                data=df_model.iloc[selected_idx],
                feature_names=df_model.columns.tolist(),
            ),
            show=False,
        )
        plt.tight_layout()
        st.pyplot(fig2)
        plt.close()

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
