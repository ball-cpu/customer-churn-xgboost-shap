import pandas as pd
import streamlit as st

from style import (
    apply_style,
    page_header,
    section_title,
)

from utils.loader import load_model
from utils.predictor import predict_single
from utils.shap_utils import plot_waterfall

FEATURES = [
    "Call  Failure",
    "Complains",
    "Subscription  Length",
    "Charge  Amount",
    "Seconds of Use",
    "Frequency of use",
    "Frequency of SMS",
    "Distinct Called Numbers",
    "Age Group",
    "Tariff Plan",
    "Status",
    "Age",
    "Customer Value",
]


st.set_page_config(
    page_title="Prediksi Customer Churn",
    layout="wide",
)

apply_style()


model, explainer = load_model()


page_header(
    "MODUL 01",
    "Prediksi Customer Churn",
    "Masukkan karakteristik satu pelanggan untuk memperoleh klasifikasi dan penjelasan model.",
)

st.divider()


# =========================================================
# INPUT DATA
# =========================================================

section_title(
    "Informasi pelanggan",
)


with st.container(
    border=True,
):

    col1, col2, col3 = st.columns(
        3,
        gap="medium",
    )

    with col1:

        subscription_length = st.number_input(
            "Subscription Length",
            min_value=0,
            value=20,
            step=1,
            help="Lama berlangganan dalam bulan.",
        )

    with col2:

        age_group = st.selectbox(
            "Age Group",
            options=[1, 2, 3, 4, 5],
        )

    with col3:

        age = st.number_input(
            "Age",
            min_value=1,
            value=30,
            step=1,
        )

    col4, col5 = st.columns(
        2,
        gap="medium",
    )

    with col4:

        tariff_plan = st.selectbox(
            "Tariff Plan",
            options=[1, 2],
            format_func=lambda value: (
                "1 · Pay as you go" if value == 1 else "2 · Contractual"
            ),
        )

    with col5:

        status = st.selectbox(
            "Status",
            options=[1, 2],
            format_func=lambda value: (
                "1 · Active" if value == 1 else "2 · Non-active"
            ),
        )


st.write("")


section_title(
    "Aktivitas penggunaan",
)


with st.container(
    border=True,
):

    col1, col2, col3 = st.columns(
        3,
        gap="medium",
    )

    with col1:

        call_failure = st.number_input(
            "Call Failure",
            min_value=0,
            value=2,
            step=1,
        )

    with col2:

        complains = st.selectbox(
            "Complains",
            options=[0, 1],
            format_func=lambda value: ("0 · Tidak" if value == 0 else "1 · Ya"),
        )

    with col3:

        distinct_called = st.number_input(
            "Distinct Called Numbers",
            min_value=0,
            value=15,
            step=1,
        )

    col4, col5 = st.columns(
        2,
        gap="medium",
    )

    with col4:

        seconds_of_use = st.number_input(
            "Seconds of Use",
            min_value=0,
            value=3000,
            step=1,
        )

    with col5:

        frequency_use = st.number_input(
            "Frequency of use",
            min_value=0,
            value=60,
            step=1,
        )

    frequency_sms = st.number_input(
        "Frequency of SMS",
        min_value=0,
        value=50,
        step=1,
    )


st.write("")


section_title(
    "Nilai pelanggan",
)


with st.container(
    border=True,
):

    col1, col2 = st.columns(
        2,
        gap="medium",
    )

    with col1:

        charge_amount = st.number_input(
            "Charge Amount",
            min_value=0,
            max_value=9,
            value=0,
            step=1,
            help="Nilai Charge Amount sesuai skala pada dataset.",
        )

    with col2:

        customer_value = st.number_input(
            "Customer Value",
            min_value=0.0,
            value=200.0,
            step=0.001,
        )


st.write("")


run_prediction = st.button(
    "Jalankan prediksi",
    type="primary",
    width="content",
)


# =========================================================
# PREDICTION
# =========================================================

if run_prediction:

    input_data = pd.DataFrame(
        [
            [
                call_failure,
                complains,
                subscription_length,
                charge_amount,
                seconds_of_use,
                frequency_use,
                frequency_sms,
                distinct_called,
                age_group,
                tariff_plan,
                status,
                age,
                customer_value,
            ]
        ],
        columns=FEATURES,
    )

    prediction, probability = predict_single(
        model,
        input_data,
    )

    churn_probability = float(probability[1])

    non_churn_probability = float(probability[0])

    st.divider()

    # =====================================================
    # RESULT
    # =====================================================

    section_title(
        "Hasil prediksi",
        "Hasil berasal dari model XGBoost yang telah dilatih.",
    )

    if prediction == 1:

        st.error(
            "Churn",
        )

        st.caption("Model mengklasifikasikan observasi ini sebagai pelanggan churn.")

    else:

        st.success(
            "Tidak Churn",
        )

        st.caption(
            "Model mengklasifikasikan observasi ini sebagai pelanggan non-churn."
        )

    st.write("")

    st.markdown("**Probabilitas model**")

    prob_1, prob_2 = st.columns(
        2,
        gap="large",
    )

    with prob_1:

        st.metric(
            label="Churn",
            value=f"{churn_probability * 100:.2f}%",
        )

    with prob_2:

        st.metric(
            label="Tidak Churn",
            value=f"{non_churn_probability * 100:.2f}%",
        )

    st.divider()

    # =====================================================
    # SHAP
    # =====================================================

    section_title(
        "Interpretasi SHAP",
        "Kontribusi fitur terhadap prediksi observasi ini.",
    )

    with st.spinner("Menghitung interpretasi..."):

        plot_waterfall(
            explainer,
            input_data,
        )

    st.caption(
        "Nilai SHAP menunjukkan kontribusi fitur terhadap output model, "
        "bukan hubungan sebab-akibat."
    )
