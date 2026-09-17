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

# =========================================================
# MODEL FEATURES
# =========================================================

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


# =========================================================
# PAGE
# =========================================================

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
# INFORMASI PELANGGAN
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
            "Lama Berlangganan",
            min_value=0,
            value=20,
            step=1,
            help="Total lama berlangganan dalam bulan.",
        )

    with col2:

        age_group = st.selectbox(
            "Kelompok Usia",
            options=[1, 2, 3, 4, 5],
            help=(
                "Kode ordinal pada dataset: "
                "1 menunjukkan kelompok usia lebih muda dan "
                "5 menunjukkan kelompok usia lebih tua. "
                "Batas usia setiap kelompok tidak dijelaskan "
                "pada dokumentasi dataset."
            ),
        )

    with col3:

        age = st.number_input(
            "Usia",
            min_value=1,
            value=30,
            step=1,
            help="Nilai usia sesuai dengan data pelanggan.",
        )

    col4, col5 = st.columns(
        2,
        gap="medium",
    )

    with col4:

        tariff_plan = st.selectbox(
            "Jenis Tarif",
            options=[1, 2],
            format_func=lambda value: (
                "1 · Pay as you go" if value == 1 else "2 · Contractual"
            ),
            help=("1 = Pay as you go, " "2 = Contractual."),
        )

    with col5:

        status = st.selectbox(
            "Status Pelanggan",
            options=[1, 2],
            format_func=lambda value: ("1 · Aktif" if value == 1 else "2 · Nonaktif"),
            help=("1 = aktif, " "2 = nonaktif."),
        )


st.write("")


# =========================================================
# AKTIVITAS
# =========================================================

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
            "Kegagalan Panggilan",
            min_value=0,
            value=2,
            step=1,
            help="Jumlah kegagalan panggilan.",
        )

    with col2:

        complains = st.selectbox(
            "Keluhan",
            options=[0, 1],
            format_func=lambda value: ("0 · Tidak ada" if value == 0 else "1 · Ada"),
            help=("0 = tidak ada keluhan, " "1 = terdapat keluhan."),
        )

    with col3:

        distinct_called = st.number_input(
            "Jumlah Nomor Tujuan Unik",
            min_value=0,
            value=15,
            step=1,
            help=("Jumlah nomor telepon berbeda " "yang dihubungi."),
        )

    col4, col5 = st.columns(
        2,
        gap="medium",
    )

    with col4:

        seconds_of_use = st.number_input(
            "Durasi Penggunaan",
            min_value=0,
            value=3000,
            step=1,
            help=("Total durasi penggunaan dalam satuan " "detik sesuai dataset."),
        )

    with col5:

        frequency_use = st.number_input(
            "Frekuensi Penggunaan",
            min_value=0,
            value=60,
            step=1,
            help="Total jumlah panggilan.",
        )

    frequency_sms = st.number_input(
        "Frekuensi SMS",
        min_value=0,
        value=50,
        step=1,
        help="Total jumlah SMS.",
    )


st.write("")


# =========================================================
# NILAI PELANGGAN
# =========================================================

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
            "Besaran Tagihan",
            min_value=0,
            max_value=9,
            value=0,
            step=1,
            help=(
                "Skala ordinal dari 0 (nilai terendah) " "hingga 9 (nilai tertinggi)."
            ),
        )

    with col2:

        customer_value = st.number_input(
            "Nilai Pelanggan",
            min_value=0.0,
            value=200.0,
            step=0.001,
            help=("Nilai pelanggan yang dihitung dalam dataset."),
        )


st.write("")


# =========================================================
# BUTTON
# =========================================================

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
    # HASIL
    # =====================================================

    section_title(
        "Hasil prediksi",
        "Hasil berasal dari model XGBoost yang telah dilatih.",
    )

    if prediction == 1:

        st.error("Churn")

        st.caption("Model mengklasifikasikan observasi ini " "sebagai pelanggan churn.")

    else:

        st.success("Tidak Churn")

        st.caption(
            "Model mengklasifikasikan observasi ini " "sebagai pelanggan non-churn."
        )

    st.write("")

    st.markdown("**Probabilitas model**")

    probability_1, probability_2 = st.columns(
        2,
        gap="large",
    )

    with probability_1:

        st.metric(
            "Churn",
            f"{churn_probability * 100:.2f}%",
        )

    with probability_2:

        st.metric(
            "Tidak Churn",
            f"{non_churn_probability * 100:.2f}%",
        )

    st.caption(
        "Probabilitas menunjukkan keluaran klasifikasi "
        "model untuk observasi yang dimasukkan."
    )

    st.divider()

    # =====================================================
    # SHAP LOCAL
    # =====================================================

    section_title(
        "Interpretasi lokal",
        "Kontribusi fitur terhadap prediksi pelanggan yang dianalisis.",
    )

    with st.spinner("Menghitung interpretasi SHAP..."):

        plot_waterfall(
            explainer,
            input_data,
        )

    st.caption(
        "Waterfall plot menunjukkan kontribusi fitur "
        "dari nilai dasar menuju output model untuk "
        "observasi yang dipilih. Nilai SHAP tidak "
        "menunjukkan hubungan sebab-akibat."
    )
