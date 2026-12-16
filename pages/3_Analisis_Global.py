import hashlib
import io

import pandas as pd
import streamlit as st

from style import apply_style, page_header, section_title

from utils.constants import FEATURES
from utils.loader import load_model
from utils.predictor import predict_batch
from utils.preprocessing import prepare_features

from utils.shap_utils import (
    plot_summary,
    plot_global_importance,
    plot_waterfall,
)

from utils.recommendation import (
    DISCLAIMER,
    get_shap_matrix,
    global_feature_summary,
    global_recommendations,
    local_recommendations,
)

from utils.ai_recom import (
    generate_global_recommendation,
    generate_local_recommendation,
    mark_ai_pending,
)

# =====================================================
# CACHED ANALYSIS
# =====================================================


@st.cache_data(show_spinner=False)
def analyze_dataset(cache_key, data, _model, _explainer):
    """
    Menyimpan hasil prediksi dan SHAP berdasarkan fingerprint CSV.
    Model dan explainer tidak dimasukkan ke proses hashing.
    """

    predictions, probabilities = predict_batch(
        _model,
        data,
    )

    explanation = _explainer(
        data,
        check_additivity=False,
    )

    shap_matrix = get_shap_matrix(explanation)

    summary = global_feature_summary(
        data,
        shap_matrix,
    )

    return (
        predictions,
        probabilities,
        shap_matrix,
        summary,
    )


# =====================================================
# INITIALIZATION
# =====================================================

apply_style()

model, explainer = load_model()

page_header(
    "Analisis Global",
    "Prediksi batch dan interpretasi kontribusi fitur pada kumpulan observasi",
)

st.divider()


# =====================================================
# INPUT DATA
# =====================================================

section_title(
    "Input data",
    "Unggah file CSV dengan struktur fitur yang sama seperti dataset penelitian",
)

uploaded_file = st.file_uploader(
    "Pilih file CSV",
    type=["csv"],
    accept_multiple_files=False,
)


if uploaded_file is None:

    with st.container(border=True):

        st.markdown("### Format data")

        st.write("""
            File CSV harus memiliki 12 fitur yang digunakan model.
            Kolom **Churn** tidak diperlukan untuk menghasilkan prediksi.
        """)

        with st.expander("Lihat struktur kolom"):

            st.dataframe(
                pd.DataFrame(
                    {
                        "Nama kolom model": FEATURES,
                    }
                ),
                hide_index=True,
                width="stretch",
            )

    st.stop()


# =====================================================
# READ DATA
# =====================================================

try:

    file_bytes = uploaded_file.getvalue()

    file_fingerprint = hashlib.sha256(file_bytes).hexdigest()

    raw_data = pd.read_csv(io.BytesIO(file_bytes))

except Exception as error:

    st.error(f"File tidak dapat dibaca: {error}")
    st.stop()


# =====================================================
# VALIDATION
# =====================================================

try:

    data = prepare_features(raw_data)

except ValueError as error:

    st.error(str(error))
    st.stop()


if data.empty:

    st.error("File CSV tidak memiliki observasi yang dapat diproses.")
    st.stop()


duplicate_count = int(data.duplicated().sum())


# =====================================================
# DATA SUMMARY
# =====================================================

with st.container(border=True):

    c1, c2, c3 = st.columns(3, gap="large")

    with c1:
        st.metric(
            "Observasi",
            f"{len(data):,}",
        )

    with c2:
        st.metric(
            "Fitur model",
            len(FEATURES),
        )

    with c3:
        st.metric(
            "Duplikat",
            duplicate_count,
        )


if duplicate_count > 0:

    st.warning(
        f"Ditemukan {duplicate_count} baris duplikat. "
        "Aplikasi tidak menghapus duplikasi otomatis."
    )


with st.expander("Pratinjau data"):

    st.dataframe(
        raw_data.head(10),
        width="stretch",
    )


st.divider()


# =====================================================
# PREDICTION AND SHAP
# =====================================================

section_title(
    "Hasil prediksi",
    "Klasifikasi yang dihasilkan oleh model XGBoost",
)


try:

    with st.spinner("Memproses prediksi dan interpretasi SHAP..."):

        (
            predictions,
            probabilities,
            shap_matrix,
            global_summary,
        ) = analyze_dataset(
            file_fingerprint,
            data,
            model,
            explainer,
        )

except Exception as error:

    st.error(f"Analisis data gagal dijalankan: {error}")
    st.stop()


total = len(predictions)

churn_count = int((predictions == 1).sum())

non_churn_count = int((predictions == 0).sum())


m1, m2, m3 = st.columns(3, gap="large")

with m1:
    st.metric(
        "Total observasi",
        f"{total:,}",
    )

with m2:
    st.metric(
        "Prediksi churn",
        f"{churn_count:,}",
    )

with m3:
    st.metric(
        "Prediksi tidak churn",
        f"{non_churn_count:,}",
    )


st.write("")


# =====================================================
# RESULT TABLE
# =====================================================

result = raw_data.copy()

result["Prediksi"] = ["Churn" if value == 1 else "Tidak Churn" for value in predictions]

result["Probabilitas Churn (%)"] = (probabilities * 100).round(2)


st.dataframe(
    result,
    width="stretch",
    height=430,
)


csv_result = result.to_csv(
    index=False,
).encode("utf-8")


st.download_button(
    "Unduh hasil prediksi",
    data=csv_result,
    file_name="hasil_prediksi_churn.csv",
    mime="text/csv",
    width="content",
)


st.divider()


# =====================================================
# SHAP GLOBAL
# =====================================================

section_title(
    "Interpretasi global",
    "Analisis kontribusi fitur terhadap output model pada seluruh observasi",
)


plot_summary(
    explainer,
    data,
)


st.caption(
    "Beeswarm menunjukkan distribusi nilai SHAP untuk setiap fitur. "
    "Nilai positif menunjukkan kontribusi terhadap peningkatan output "
    "model menuju kelas churn, sedangkan nilai negatif menunjukkan "
    "kontribusi ke arah sebaliknya."
)


# =====================================================
# GLOBAL IMPORTANCE
# =====================================================

st.write("")

section_title(
    "Peringkat kontribusi fitur",
    "Mean |SHAP| digunakan untuk mengukur besarnya kontribusi rata-rata fitur terhadap output model",
)


plot_global_importance(
    explainer,
    data,
)


st.caption(
    "Semakin besar Mean |SHAP|, semakin besar kontribusi absolut "
    "rata-rata fitur terhadap output model."
)


# =====================================================
# GLOBAL FEATURE SUMMARY
# =====================================================

with st.expander("Lihat peringkat kontribusi seluruh fitur"):

    display_summary = global_summary[
        [
            "Peringkat",
            "Fitur",
            "Mean |SHAP|",
        ]
    ].copy()

    display_summary["Mean |SHAP|"] = display_summary["Mean |SHAP|"].round(4)

    st.dataframe(
        display_summary,
        hide_index=True,
        width="stretch",
    )


# =====================================================
# GLOBAL RECOMMENDATIONS
# =====================================================

st.divider()

section_title(
    "Rekomendasi tindak lanjut perusahaan",
    "Perbandingan rekomendasi manual dan rekomendasi berbantuan AI",
)


global_result = global_recommendations(
    global_summary,
    top_n=3,
)


manual_col, ai_col = st.columns(2, gap="large")


# -----------------------------------------------------
# MANUAL GLOBAL RECOMMENDATION
# -----------------------------------------------------

with manual_col:

    st.markdown("#### Rekomendasi manual")

    if global_result:

        for item in global_result:

            with st.container(border=True):

                st.markdown(f"**{item['peringkat']}. {item['judul']}**")

                st.caption(
                    f"Fitur: {item['fitur']} · "
                    f"Mean |SHAP|: {item['mean_abs_shap']:.4f}"
                )

                st.markdown("**Saran tindak lanjut**")

                st.write(item["saran"])

                st.caption(f"Batasan: {item['batasan']}")
                st.caption("Dasar penelitian: " + "; ".join(item["sumber"]))

                with st.expander("Lihat dasar rekomendasi"):
                    st.write(item["dasar_penelitian"])

    else:

        st.info(
            "Tidak terdapat fitur dalam tiga peringkat teratas "
            "yang memiliki aturan rekomendasi pada aplikasi ini. "
            "Peringkat kontribusi tetap dapat dilihat pada tabel "
            "dan visualisasi di atas."
        )

    st.caption(DISCLAIMER)


# -----------------------------------------------------
# AI GLOBAL RECOMMENDATION
# -----------------------------------------------------

with ai_col:

    st.markdown("#### Rekomendasi AI")

    st.caption(
        "Dihasilkan oleh AI berdasarkan peringkat kontribusi " "fitur secara global."
    )

    global_ai_key = f"global_ai_{file_fingerprint}"
    global_ai_error_key = f"global_ai_error_{file_fingerprint}"
    global_pending_key = f"global_ai_pending_{file_fingerprint}"

    ai_result = st.session_state.get(global_ai_key)
    ai_error = st.session_state.get(global_ai_error_key)
    ai_pending = st.session_state.get(global_pending_key, False)

    st.button(
        "Rekomendasi sudah dibuat" if ai_result else "Buat rekomendasi AI",
        key="generate_global_ai",
        type="primary",
        width="stretch",
        disabled=bool(ai_result) or ai_pending,
        on_click=mark_ai_pending,
        args=(global_pending_key, global_ai_key),
    )

    if st.session_state.get(global_pending_key, False) and not st.session_state.get(
        global_ai_key
    ):

        try:
            with st.spinner("AI sedang menganalisis kontribusi fitur..."):

                ai_result = generate_global_recommendation(global_summary)

            st.session_state[global_ai_key] = ai_result
            st.session_state.pop(global_ai_error_key, None)

        except Exception as error:

            st.session_state[global_ai_error_key] = str(error)

        finally:
            st.session_state[global_pending_key] = False

        st.rerun()

    ai_result = st.session_state.get(global_ai_key)
    ai_error = st.session_state.get(global_ai_error_key)

    if ai_result:

        with st.container(border=True):
            st.markdown(ai_result)

        # st.caption(
        #     "Rekomendasi AI merupakan bahan pertimbangan awal "
        #     "dan belum diuji pada perusahaan."
        # )

    elif ai_error:

        st.error(f"Rekomendasi AI gagal dibuat: {ai_error}")

    else:

        st.info("Tekan tombol di atas untuk menghasilkan rekomendasi " "berbantuan AI.")


st.divider()


# =====================================================
# LOCAL INTERPRETATION
# =====================================================

section_title(
    "Interpretasi satu observasi",
    "Pilih satu baris untuk melihat kontribusi fitur secara lokal",
)


selected_index = st.number_input(
    "Nomor baris",
    min_value=0,
    max_value=len(data) - 1,
    value=0,
    step=1,
    key=f"selected_row_{file_fingerprint}",
)


selected_data = data.iloc[[selected_index]]

selected_prediction = int(predictions[selected_index])

selected_probability = float(probabilities[selected_index])

selected_shap = shap_matrix[selected_index]


if selected_prediction == 1:

    st.error(f"Churn · probabilitas " f"{selected_probability * 100:.2f}%")

else:

    st.success(f"Tidak Churn · probabilitas " f"{selected_probability * 100:.2f}%")


with st.expander("Lihat nilai fitur"):

    st.dataframe(
        selected_data.T.rename(
            columns={
                selected_index: "Nilai",
            }
        ),
        width="stretch",
    )


# =====================================================
# LOCAL SHAP
# =====================================================

plot_waterfall(
    explainer,
    selected_data,
)


st.caption(
    "Waterfall plot menjelaskan kontribusi masing-masing fitur "
    "terhadap output model pada observasi yang dipilih."
)


# =====================================================
# LOCAL RECOMMENDATIONS
# =====================================================

if selected_prediction == 1:

    st.divider()

    section_title(
        "Rekomendasi tindak lanjut pelanggan",
        "Perbandingan rekomendasi manual dan rekomendasi berbantuan AI",
    )

    manual_col, ai_col = st.columns(2, gap="large")

    # -------------------------------------------------
    # MANUAL LOCAL RECOMMENDATION
    # -------------------------------------------------

    recommendation_result = local_recommendations(
        selected_data.iloc[0],
        selected_shap,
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
    # AI LOCAL RECOMMENDATION
    # -------------------------------------------------

    with ai_col:

        st.markdown("#### Rekomendasi AI")

        st.caption(
            "Dihasilkan oleh AI berdasarkan nilai fitur "
            "dan kontribusi SHAP observasi yang dipilih."
        )

        local_ai_key = f"local_ai_{file_fingerprint}_{selected_index}"

        local_ai_error_key = f"local_ai_error_{file_fingerprint}_{selected_index}"

        local_pending_key = f"local_ai_pending_{file_fingerprint}_{selected_index}"

        ai_result = st.session_state.get(local_ai_key)
        ai_error = st.session_state.get(local_ai_error_key)
        ai_pending = st.session_state.get(local_pending_key, False)

        st.button(
            "Rekomendasi sudah dibuat" if ai_result else "Buat rekomendasi AI",
            key=f"generate_local_ai_{file_fingerprint}_{selected_index}",
            type="primary",
            width="stretch",
            disabled=bool(ai_result) or ai_pending,
            on_click=mark_ai_pending,
            args=(local_pending_key, local_ai_key),
        )

        if st.session_state.get(local_pending_key, False) and not st.session_state.get(
            local_ai_key
        ):

            try:
                with st.spinner("AI sedang menyusun rekomendasi..."):

                    ai_result = generate_local_recommendation(
                        row=selected_data.iloc[0],
                        shap_row=selected_shap,
                        prediction=selected_prediction,
                        churn_probability=selected_probability,
                    )

                st.session_state[local_ai_key] = ai_result

                st.session_state.pop(
                    local_ai_error_key,
                    None,
                )

            except Exception as error:

                st.session_state[local_ai_error_key] = str(error)

            finally:
                st.session_state[local_pending_key] = False

            st.rerun()

        ai_result = st.session_state.get(local_ai_key)
        ai_error = st.session_state.get(local_ai_error_key)

        if ai_result:

            with st.container(border=True):
                st.markdown(ai_result)

            # st.caption(
            #     "Rekomendasi AI merupakan bahan pertimbangan awal. "
            #     "Validasi lebih lanjut tetap diperlukan."
            # )

        elif ai_error:

            st.error(f"Rekomendasi AI gagal dibuat: {ai_error}")

        else:

            st.info(
                "Tekan tombol di atas untuk menghasilkan rekomendasi " "berbantuan AI."
            )
