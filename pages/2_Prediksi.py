import pandas as pd
import streamlit as st

from style import (
    apply_style,
    page_header,
    section_title,
)

from utils.constants import FEATURES
from utils.loader import load_model
from utils.predictor import predict_single
from utils.shap_utils import plot_waterfall

from utils.recommendation import (
    DISCLAIMER,
    get_shap_matrix,
    local_recommendations,
)

# =========================================================
# INITIALIZATION
# =========================================================

apply_style()

model, explainer = load_model()


page_header(
    "Prediksi Customer Churn",
    "Masukkan karakteristik satu pelanggan untuk memperoleh klasifikasi dan penjelasan model",
)

st.divider()


# =========================================================
# INPUT FORM
# =========================================================

with st.form("prediction_form"):

    # -----------------------------------------------------
    # INFORMASI PELANGGAN
    # -----------------------------------------------------

    section_title("Informasi pelanggan")

    with st.container(border=True):

        col1, col2 = st.columns(
            2,
            gap="medium",
        )

        with col1:

            subscription_length = st.number_input(
                "Lama Berlangganan",
                min_value=0,
                value=20,
                step=1,
                help=("Total lama berlangganan pelanggan " "dalam bulan"),
            )

        with col2:

            age = st.number_input(
                "Usia",
                min_value=1,
                value=30,
                step=1,
                help="Usia pelanggan sesuai data",
            )

        col3, col4 = st.columns(
            2,
            gap="medium",
        )

        with col3:

            tariff_plan = st.selectbox(
                "Jenis Tarif",
                [1, 2],
                format_func=lambda value: (
                    "1 · Pay as you go" if value == 1 else "2 · Contractual"
                ),
                help="1 = Pay as you go, 2 = Contractual",
            )

        with col4:

            status = st.selectbox(
                "Status Pelanggan",
                [1, 2],
                format_func=lambda value: (
                    "1 · Aktif" if value == 1 else "2 · Nonaktif"
                ),
                help="1 = aktif, 2 = nonaktif",
            )

    st.write("")

    # -----------------------------------------------------
    # AKTIVITAS PENGGUNAAN
    # -----------------------------------------------------

    section_title("Aktivitas penggunaan")

    with st.container(border=True):

        col1, col2, col3 = st.columns(
            3,
            gap="medium",
        )

        with col1:

            call_failure = st.number_input(
                "Jumlah Panggilan Gagal",
                min_value=0,
                value=2,
                step=1,
                help="Jumlah panggilan yang mengalami kegagalan",
            )

        with col2:

            complains = st.selectbox(
                "Keluhan",
                [0, 1],
                format_func=lambda value: (
                    "0 · Tidak ada" if value == 0 else "1 · Ada"
                ),
                help="0 = tidak ada keluhan, 1 = terdapat keluhan",
            )

        with col3:

            distinct_called = st.number_input(
                "Jumlah Nomor Tujuan Unik",
                min_value=0,
                value=15,
                step=1,
                help=("Jumlah nomor telepon berbeda " "yang dihubungi"),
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
                help=("Total durasi penggunaan panggilan " "dalam detik"),
            )

        with col5:

            frequency_use = st.number_input(
                "Frekuensi Penggunaan",
                min_value=0,
                value=60,
                step=1,
                help="Total jumlah panggilan",
            )

        frequency_sms = st.number_input(
            "Frekuensi SMS",
            min_value=0,
            value=50,
            step=1,
            help="Total jumlah pesan SMS",
        )

    st.write("")

    # -----------------------------------------------------
    # NILAI PELANGGAN
    # -----------------------------------------------------

    section_title("Nilai pelanggan")

    with st.container(border=True):

        col1, col2 = st.columns(
            2,
            gap="medium",
        )

        with col1:

            charge_amount = st.number_input(
                "Charge Amount",
                min_value=0,
                max_value=10,
                value=0,
                step=1,
                help=(
                    "Atribut ordinal pada dataset yang "
                    "merepresentasikan tingkat charge"
                ),
            )

        with col2:

            customer_value = st.number_input(
                "Customer Value",
                min_value=0.0,
                value=200.00,
                step=0.01,
                format="%.2f",
                help=(
                    "Nilai pelanggan yang dihitung dalam dataset. "
                    "Dokumentasi UCI tidak mencantumkan rumus "
                    "atau satuan perhitungannya"
                ),
            )

    st.write("")

    submitted = st.form_submit_button(
        "Jalankan prediksi",
        type="primary",
        width="content",
    )


# =========================================================
# PREDICTION
# =========================================================

if submitted:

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
                tariff_plan,
                status,
                age,
                customer_value,
            ]
        ],
        columns=FEATURES,
    )

    with st.spinner("Menjalankan model..."):

        prediction, probability = predict_single(
            model,
            input_data,
        )

    churn_probability = float(probability[1])

    non_churn_probability = float(probability[0])

    st.divider()

    # =====================================================
    # HASIL PREDIKSI
    # =====================================================

    section_title(
        "Hasil prediksi",
        "Hasil berasal dari model XGBoost yang telah dilatih",
    )

    if prediction == 1:

        st.error("Churn")

        st.caption("Model mengklasifikasikan observasi ini " "sebagai pelanggan churn")

    else:

        st.success("Tidak Churn")

        st.caption(
            "Model mengklasifikasikan observasi ini " "sebagai pelanggan non-churn"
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
        "Probabilitas merupakan keluaran klasifikasi "
        "model untuk observasi yang dimasukkan"
    )

    st.divider()

    # =====================================================
    # INTERPRETASI SHAP LOKAL
    # =====================================================

    section_title(
        "Interpretasi lokal",
        "Kontribusi fitur terhadap prediksi pelanggan yang dianalisis",
    )

    with st.spinner("Menghitung interpretasi SHAP..."):

        plot_waterfall(
            explainer,
            input_data,
        )

    st.caption(
        "Waterfall plot menjelaskan kontribusi fitur "
        "dari nilai dasar menuju output model. "
        "Nilai SHAP tidak menunjukkan hubungan sebab-akibat."
    )

    # =====================================================
    # REKOMENDASI TINDAK LANJUT
    # =====================================================

    st.divider()

    section_title(
        "Rekomendasi tindak lanjut",
        "Saran awal berbasis aturan dari hasil prediksi dan kontribusi SHAP",
    )

    if prediction != 1:

        st.info(
            "Pelanggan ini diklasifikasikan sebagai tidak churn. "
            "Rekomendasi retensi berbasis aturan tidak ditampilkan "
            "untuk prediksi ini."
        )

    else:

        with st.spinner("Menyusun rekomendasi..."):

            local_explanation = explainer(
                input_data,
                check_additivity=False,
            )

            shap_matrix = get_shap_matrix(
                local_explanation,
            )

            shap_row = shap_matrix[0]

            recommendation_result = local_recommendations(
                input_data.iloc[0],
                shap_row,
            )

        # -------------------------------------------------
        # REKOMENDASI BERDASARKAN ATURAN
        # -------------------------------------------------

        if not recommendation_result["rekomendasi"]:

            st.info(
                "Belum ada aturan rekomendasi yang terpenuhi. "
                "Kontribusi fitur yang dapat ditindaklanjuti "
                "belum melewati ambang yang ditetapkan."
            )

        for item in recommendation_result["rekomendasi"]:

            with st.container(border=True):

                st.markdown(f"**{item['id']} · {item['judul']}**")

                st.markdown(
                    "\n".join(f"- {suggestion}" for suggestion in item["saran"])
                )

                trigger_text = ", ".join(
                    (f"{name} = {value:g} " f"(SHAP {shap_value:+.4f})")
                    for name, value, shap_value in item["pemicu"]
                )

                st.caption(f"Dasar rekomendasi: {trigger_text}. " f"{item['alasan']}")

                st.caption(f"Batasan interpretasi: {item['batasan']}")

                if item["referensi"]:

                    st.caption(f"Referensi: {item['referensi']}")

        # -------------------------------------------------
        # FAKTOR KONTEKSTUAL
        # -------------------------------------------------

        if recommendation_result["konteks"]:

            with st.expander(
                "Faktor konteks (bukan tindakan langsung)",
            ):

                for context in recommendation_result["konteks"]:

                    st.markdown(
                        f"- **{context['fitur']}**: "
                        f"{context['catatan']} "
                        f"(SHAP {context['shap']:+.4f})"
                    )

    st.caption(DISCLAIMER)
