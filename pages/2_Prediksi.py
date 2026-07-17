import streamlit as st
import pickle
import numpy as np
import pandas as pd
import shap
import matplotlib.pyplot as plt

# import style
import sys

st.set_page_config(page_title="Prediksi Churn", page_icon="🔍", layout="wide")
sys.path.append(".")
from style import apply_style

apply_style()


# Load model
@st.cache_resource
def load_model():
    from xgboost import XGBClassifier
    import shap

    # Load model dari format native
    model = XGBClassifier()
    model.load_model("model/model.json")

    # Buat explainer baru dari model yang diload
    explainer = shap.TreeExplainer(model)

    return model, explainer


model, explainer = load_model()

st.title("🔍 Prediksi Churn Pelanggan")
st.markdown("Masukkan data pelanggan untuk memprediksi kemungkinan churn.")
st.divider()

# Form input
col1, col2, col3 = st.columns(3)

with col1:
    st.subheader("📋 Informasi Akun")
    account_length = st.number_input(
        "Account Length (hari)", min_value=1, max_value=300, value=100
    )
    international_plan = st.selectbox("International Plan", ["Tidak", "Ya"])
    voice_mail_plan = st.selectbox("Voice Mail Plan", ["Tidak", "Ya"])
    number_vmail_messages = st.number_input(
        "Jumlah Pesan Voicemail", min_value=0, max_value=50, value=0
    )
    customer_service_calls = st.number_input(
        "Panggilan ke CS", min_value=0, max_value=10, value=1
    )

with col2:
    st.subheader("☀️ Penggunaan Siang & Sore")
    total_day_minutes = st.number_input(
        "Total Menit Siang", min_value=0.0, max_value=400.0, value=180.0
    )
    total_day_calls = st.number_input(
        "Total Panggilan Siang", min_value=0, max_value=200, value=100
    )
    total_eve_minutes = st.number_input(
        "Total Menit Sore", min_value=0.0, max_value=400.0, value=200.0
    )
    total_eve_calls = st.number_input(
        "Total Panggilan Sore", min_value=0, max_value=200, value=100
    )

with col3:
    st.subheader("🌙 Penggunaan Malam & Internasional")
    total_night_minutes = st.number_input(
        "Total Menit Malam", min_value=0.0, max_value=400.0, value=200.0
    )
    total_night_calls = st.number_input(
        "Total Panggilan Malam", min_value=0, max_value=200, value=100
    )
    total_intl_minutes = st.number_input(
        "Total Menit Internasional", min_value=0.0, max_value=20.0, value=10.0
    )
    total_intl_calls = st.number_input(
        "Total Panggilan Internasional", min_value=0, max_value=20, value=4
    )

st.divider()

# Prediksi
if st.button("🔮 Prediksi Sekarang", type="primary", width="stretch"):

    # Susun input
    input_data = pd.DataFrame(
        [
            {
                "Account length": account_length,
                "International plan": 1 if international_plan == "Ya" else 0,
                "Voice mail plan": 1 if voice_mail_plan == "Ya" else 0,
                "Number vmail messages": number_vmail_messages,
                "Total day minutes": total_day_minutes,
                "Total day calls": total_day_calls,
                "Total eve minutes": total_eve_minutes,
                "Total eve calls": total_eve_calls,
                "Total night minutes": total_night_minutes,
                "Total night calls": total_night_calls,
                "Total intl minutes": total_intl_minutes,
                "Total intl calls": total_intl_calls,
                "Customer service calls": customer_service_calls,
            }
        ]
    )

    prediction = model.predict(input_data)[0]
    probability = model.predict_proba(input_data)[0]

    # Hasil prediksi
    col_hasil1, col_hasil2 = st.columns(2)

    with col_hasil1:
        if prediction == 1:
            st.error("⚠️ **CHURN** — Pelanggan ini berisiko berhenti berlangganan")
        else:
            st.success(
                "✅ **TIDAK CHURN** — Pelanggan ini kemungkinan akan tetap berlangganan"
            )

    with col_hasil2:
        st.metric("Probabilitas Churn", f"{probability[1]*100:.1f}%")
        st.metric("Probabilitas Tidak Churn", f"{probability[0]*100:.1f}%")

    # SHAP Waterfall
    st.divider()
    st.subheader("📊 Penjelasan Prediksi (SHAP)")
    st.caption("Faktor-faktor yang mempengaruhi prediksi untuk pelanggan ini")

    shap_values = explainer.shap_values(input_data)

    fig, ax = plt.subplots()
    shap.plots.waterfall(
        shap.Explanation(
            values=shap_values[0],
            base_values=explainer.expected_value,
            data=input_data.iloc[0],
            feature_names=input_data.columns.tolist(),
        ),
        show=False,
    )
    plt.tight_layout()
    st.pyplot(fig)
    plt.close()
