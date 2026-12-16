import pandas as pd
import streamlit as st

from style import apply_style, page_header, section_title

from utils.constants import FEATURES
from utils.loader import load_model
from utils.predictor import predict_single
from utils.shap_utils import plot_waterfall

from utils.recommendation import (
    DISCLAIMER,
    get_shap_matrix,
    local_recommendations,
)

from utils.ai_recom import (
    generate_local_recommendation,
    mark_ai_pending,
)

apply_style()

model, explainer = load_model()

page_header(
    "Prediksi Customer Churn",
    "Masukkan karakteristik satu pelanggan untuk memperoleh klasifikasi dan penjelasan model",
)

st.divider()


# =====================================================
# INPUT FORM
# =====================================================

with st.form("prediction_form"):

    section_title("Informasi pelanggan")

    with st.container(border=True):

        col1, col2 = st.columns(2, gap="medium")

        with col1:
            subscription_length = st.number_input(
                "Lama Berlangganan",
                min_value=0,
                value=20,
                step=1,
                help="Total lama berlangganan pelanggan dalam bulan",
            )

        with col2:
            age = st.number_input(
                "Usia",
                min_value=1,
                value=30,
                step=1,
                help="Usia pelanggan sesuai data",
            )

        col1, col2 = st.columns(2, gap="medium")

        with col1:
            tariff_plan = st.selectbox(
                "Jenis Tarif",
                [1, 2],
                format_func=lambda value: (
                    "1 · Pay as you go" if value == 1 else "2 · Contractual"
                ),
                help="1 = Pay as you go, 2 = Contractual",
            )

        with col2:
            status = st.selectbox(
                "Status Pelanggan",
                [1, 2],
                format_func=lambda value: (
                    "1 · Aktif" if value == 1 else "2 · Nonaktif"
                ),
                help="1 = aktif, 2 = nonaktif",
            )

    st.write("")

    section_title("Aktivitas penggunaan")

    with st.container(border=True):

        col1, col2, col3 = st.columns(3, gap="medium")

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
                help="Jumlah nomor telepon berbeda yang dihubungi",
            )

        col1, col2 = st.columns(2, gap="medium")

        with col1:
            seconds_of_use = st.number_input(
                "Durasi Penggunaan",
                min_value=0,
                value=3000,
                step=1,
                help="Total durasi penggunaan panggilan dalam detik",
            )

        with col2:
            frequency_use = st.number_input(
                "Frekuensi Penggunaan",
                min_value=0,
                value=60,
                step=1,
                help="Total frekuensi penggunaan",
            )

        frequency_sms = st.number_input(
            "Frekuensi SMS",
            min_value=0,
            value=50,
            step=1,
            help="Total jumlah pesan SMS",
        )

    st.write("")

    section_title("Atribut dataset")

    with st.container(border=True):

        col1, col2 = st.columns(2, gap="medium")

        with col1:
            charge_amount = st.number_input(
                "Charge Amount",
                min_value=0,
                max_value=10,
                value=0,
                step=1,
                help=(
                    "Atribut ordinal pada dataset. Nilainya bukan "
                    "nominal uang. Dokumentasi dataset menyebutkan "
                    "rentang 0–9, tetapi data yang digunakan juga "
                    "memuat nilai 10."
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
                    "Nilai numerik pada dataset. Dokumentasi UCI "
                    "tidak mencantumkan rumus atau satuan perhitungannya."
                ),
            )

    st.write("")

    submitted = st.form_submit_button(
        "Jalankan prediksi",
        type="primary",
        width="content",
    )


# =====================================================
# RUN PREDICTION AND SAVE RESULT
# =====================================================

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

    try:
        with st.spinner("Menjalankan model dan menghitung SHAP..."):

            prediction, probability = predict_single(
                model,
                input_data,
            )

            explanation = explainer(
                input_data,
                check_additivity=False,
            )

            shap_matrix = get_shap_matrix(explanation)

        st.session_state["prediction_result"] = {
            "input_data": input_data,
            "prediction": int(prediction),
            "probability": probability.copy(),
            "shap_matrix": shap_matrix.copy(),
        }

        # Hasil AI lama tidak boleh dipakai untuk input baru.
        st.session_state.pop("prediction_ai_result", None)
        st.session_state.pop("prediction_ai_error", None)
        st.session_state.pop("prediction_ai_pending", None)

    except Exception as error:
        st.error(f"Prediksi gagal dijalankan: {error}")
        st.stop()


# =====================================================
# DISPLAY SAVED RESULT
# =====================================================

result_state = st.session_state.get("prediction_result")

if result_state is None:
    st.info("Masukkan data pelanggan, kemudian jalankan prediksi.")
    st.stop()


input_data = result_state["input_data"]
prediction = result_state["prediction"]
probability = result_state["probability"]
shap_matrix = result_state["shap_matrix"]

churn_probability = float(probability[1])
non_churn_probability = float(probability[0])


st.divider()

section_title(
    "Hasil prediksi",
    "Hasil berasal dari model XGBoost yang telah dilatih",
)

if prediction == 1:
    st.error("Churn")
    st.caption("Model mengklasifikasikan observasi ini sebagai pelanggan churn.")
else:
    st.success("Tidak Churn")
    st.caption("Model mengklasifikasikan observasi ini sebagai pelanggan non-churn.")

st.write("")
st.markdown("**Probabilitas model**")

probability_1, probability_2 = st.columns(2, gap="large")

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
    "Probabilitas merupakan keluaran klasifikasi model "
    "untuk observasi yang dimasukkan."
)

st.divider()


# =====================================================
# SHAP LOCAL
# =====================================================

section_title(
    "Interpretasi lokal",
    "Kontribusi fitur terhadap prediksi pelanggan yang dianalisis",
)

plot_waterfall(
    explainer,
    input_data,
)

st.caption(
    "Waterfall plot menjelaskan kontribusi fitur dari nilai dasar "
    "menuju output model. Nilai SHAP tidak menunjukkan hubungan sebab-akibat."
)


# =====================================================
# LOCAL RECOMMENDATIONS
# =====================================================

if prediction == 1:

    st.divider()

    section_title(
        "Rekomendasi tindak lanjut",
        "Perbandingan rekomendasi manual dan rekomendasi berbantuan AI",
    )

    manual_col, ai_col = st.columns(2, gap="large")

    # -------------------------------------------------
    # MANUAL RECOMMENDATION
    # -------------------------------------------------

    recommendation_result = local_recommendations(
        input_data.iloc[0],
        shap_matrix[0],
    )

    recommendations = recommendation_result["rekomendasi"]

    with manual_col:

        st.markdown("#### Rekomendasi manual")

        if recommendations:

            for item in recommendations:

                with st.container(border=True):

                    st.markdown(f"**{item['judul']}**")

                    st.markdown("**Saran tindak lanjut**")
                    st.write(item["saran"])

                    driver_text = ", ".join(
                        (
                            f"{driver['fitur']} = {driver['nilai']} "
                            f"(SHAP {driver['shap']:+.4f})"
                        )
                        for driver in item["drivers"]
                    )

                    st.markdown(
                        f"**Dasar pertimbangan:** {driver_text}. " f"{item['alasan']}"
                    )

                    st.caption(f"Batasan: {item['batasan']}")
                    st.caption("Dasar penelitian: " + "; ".join(item["sumber"]))

                    with st.expander("Lihat dasar rekomendasi"):
                        st.write(item["dasar_penelitian"])

        else:

            st.info(
                "Tidak ditemukan fitur dengan kontribusi SHAP positif "
                "yang memenuhi aturan rekomendasi pada observasi ini."
            )

        st.caption(DISCLAIMER)

    # -------------------------------------------------
    # AI RECOMMENDATION
    # -------------------------------------------------

    with ai_col:

        st.markdown("#### Rekomendasi AI")

        st.caption(
            "Dihasilkan oleh AI berdasarkan nilai fitur "
            "dan kontribusi SHAP observasi ini."
        )

        pending_key = "prediction_ai_pending"
        result_key = "prediction_ai_result"
        error_key = "prediction_ai_error"

        ai_result = st.session_state.get(result_key)
        ai_error = st.session_state.get(error_key)
        ai_pending = st.session_state.get(pending_key, False)

        st.button(
            "Rekomendasi sudah dibuat" if ai_result else "Buat rekomendasi AI",
            key="generate_local_ai",
            type="primary",
            width="stretch",
            disabled=bool(ai_result) or ai_pending,
            on_click=mark_ai_pending,
            args=(pending_key, result_key),
        )

        # Permintaan hanya dijalankan satu kali.
        if st.session_state.get(pending_key, False) and not st.session_state.get(
            result_key
        ):

            try:
                with st.spinner("AI sedang menyusun rekomendasi..."):

                    ai_result = generate_local_recommendation(
                        row=input_data.iloc[0],
                        shap_row=shap_matrix[0],
                        prediction=prediction,
                        churn_probability=churn_probability,
                    )

                st.session_state[result_key] = ai_result
                st.session_state.pop(error_key, None)

            except Exception as error:
                st.session_state[error_key] = str(error)

            finally:
                st.session_state[pending_key] = False

            # Perbarui kondisi tombol setelah permintaan selesai.
            st.rerun()

        ai_result = st.session_state.get(result_key)
        ai_error = st.session_state.get(error_key)

        if ai_result:

            with st.container(border=True):
                st.markdown(ai_result)

            st.caption(
                "Rekomendasi AI merupakan bahan pertimbangan awal. "
                "Validasi lebih lanjut tetap diperlukan."
            )

        elif ai_error:

            st.error(f"Rekomendasi AI gagal dibuat: {ai_error}")

        else:

            st.info(
                "Tekan tombol di atas untuk menghasilkan rekomendasi " "berbantuan AI."
            )
