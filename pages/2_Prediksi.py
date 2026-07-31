import streamlit as st
import pandas as pd
import shap

# import style
import sys
from utils.ui import (
    page_header,
    section_header,
    metric_row,
    success_card,
    error_card,
)

st.set_page_config(page_title="Prediksi Churn", page_icon="🔍", layout="wide")
sys.path.append(".")
from style import apply_style

apply_style()


# Load model
from utils.loader import load_model

model, explainer = load_model()

page_header(
    "Prediksi Churn Pelanggan",
    "Masukkan data pelanggan untuk memprediksi kemungkinan churn.",
    "🔍",
)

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

    from utils.predictor import predict_single

    prediction, probability = predict_single(model, input_data)

    # Hasil prediksi
    col_hasil1, col_hasil2 = st.columns(2)

    with col_hasil1:
        if prediction == 1:
            error_card(
                "CHURN",
                "Pelanggan diprediksi berisiko berhenti berlangganan.",
            )
        else:
            success_card(
                "TIDAK CHURN",
                "Pelanggan diprediksi tetap berlangganan.",
            )

    with col_hasil2:
        metric_row(
            [
                {"label": "Probabilitas Churn", "value": f"{probability[1]*100:.1f}%"},
                {
                    "label": "Probabilitas Tidak Churn",
                    "value": f"{probability[0]*100:.1f}%",
                },
            ]
        )

    # SHAP Waterfall
    st.divider()
    section_header(
        "📊 Penjelasan Prediksi (SHAP)",
        "Faktor-faktor yang mempengaruhi prediksi untuk pelanggan ini",
    )

    from utils.shap_utils import plot_waterfall

    plot_waterfall(
        explainer,
        input_data,
    )
