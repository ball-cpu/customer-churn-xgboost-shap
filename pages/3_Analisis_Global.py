import pandas as pd
import streamlit as st

from style import (
    apply_style,
    page_header,
    section_title,
)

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

# =========================================================
# INITIALIZATION
# =========================================================

apply_style()

model, explainer = load_model()

page_header(
    "Analisis Global",
    "Prediksi batch dan interpretasi kontribusi fitur pada kumpulan observasi",
)

st.divider()


# =========================================================
# INPUT DATA
# =========================================================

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


# =========================================================
# READ DATA
# =========================================================

try:

    raw_data = pd.read_csv(uploaded_file)

except Exception as error:

    st.error(f"File tidak dapat dibaca: {error}")

    st.stop()


# =========================================================
# VALIDATION
# =========================================================

try:

    data = prepare_features(raw_data)

except ValueError as error:

    st.error(str(error))

    st.stop()


if data.empty:

    st.error("File tidak memiliki observasi untuk dianalisis.")

    st.stop()


duplicate_count = int(data.duplicated().sum())


# =========================================================
# DATA SUMMARY
# =========================================================

with st.container(border=True):

    col1, col2, col3 = st.columns(
        3,
        gap="large",
    )

    with col1:

        st.metric(
            "Observasi",
            f"{len(data):,}",
        )

    with col2:

        st.metric(
            "Fitur model",
            len(FEATURES),
        )

    with col3:

        st.metric(
            "Duplikat",
            duplicate_count,
        )


if duplicate_count > 0:

    st.warning(
        f"Ditemukan {duplicate_count} baris duplikat. "
        "Aplikasi tidak menghapus duplikasi secara otomatis."
    )


with st.expander("Pratinjau data"):

    st.dataframe(
        raw_data.head(10),
        width="stretch",
    )


st.divider()


# =========================================================
# BATCH PREDICTION
# =========================================================

section_title(
    "Hasil prediksi",
    "Klasifikasi yang dihasilkan oleh model XGBoost",
)


with st.spinner("Menjalankan prediksi..."):

    predictions, probabilities = predict_batch(
        model,
        data,
    )


total = len(predictions)

churn_count = int((predictions == 1).sum())

non_churn_count = int((predictions == 0).sum())


col1, col2, col3 = st.columns(
    3,
    gap="large",
)

with col1:

    st.metric(
        "Total observasi",
        f"{total:,}",
    )

with col2:

    st.metric(
        "Prediksi churn",
        f"{churn_count:,}",
    )

with col3:

    st.metric(
        "Prediksi tidak churn",
        f"{non_churn_count:,}",
    )


st.write("")


# =========================================================
# RESULT TABLE
# =========================================================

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


# =========================================================
# GLOBAL SHAP INTERPRETATION
# =========================================================

section_title(
    "Interpretasi global",
    "Analisis kontribusi fitur terhadap output model pada seluruh observasi",
)


with st.spinner("Menghitung interpretasi SHAP..."):

    plot_summary(
        explainer,
        data,
    )


st.caption(
    "Beeswarm menunjukkan distribusi nilai SHAP untuk setiap fitur. "
    "Nilai positif menunjukkan kontribusi terhadap output model "
    "ke arah churn, sedangkan nilai negatif menunjukkan kontribusi "
    "ke arah sebaliknya."
)


# =========================================================
# GLOBAL FEATURE IMPORTANCE
# =========================================================

st.write("")

section_title(
    "Peringkat kontribusi fitur",
    (
        "Mean |SHAP| digunakan untuk mengukur besarnya "
        "kontribusi rata-rata fitur terhadap output model"
    ),
)


plot_global_importance(
    explainer,
    data,
)


st.caption(
    "Semakin besar Mean |SHAP|, semakin besar kontribusi rata-rata "
    "fitur terhadap output model. Nilai ini menunjukkan besarnya "
    "kontribusi, bukan arah kontribusi."
)


# =========================================================
# SHAP EXPLANATION MATRIX
# =========================================================

with st.spinner("Menyusun interpretasi SHAP..."):

    explanation = explainer(
        data,
        check_additivity=False,
    )

    shap_matrix = get_shap_matrix(
        explanation,
    )


# =========================================================
# INTERPRETATION SUMMARY
# =========================================================

with st.expander(
    "Ringkasan interpretasi",
    expanded=True,
):

    mean_abs = abs(shap_matrix).mean(axis=0)

    order = mean_abs.argsort()[::-1]

    if len(order) >= 2:

        from utils.constants import FEATURE_LABELS

        top_index = int(order[0])

        second_index = int(order[1])

        top_feature = FEATURE_LABELS.get(
            FEATURES[top_index],
            FEATURES[top_index],
        )

        second_feature = FEATURE_LABELS.get(
            FEATURES[second_index],
            FEATURES[second_index],
        )

        top_value = float(mean_abs[top_index])

        second_value = float(mean_abs[second_index])

        st.write(f"""
            Berdasarkan Mean |SHAP| pada data yang dianalisis,
            **{top_feature}** memiliki kontribusi rata-rata
            terbesar terhadap output model dengan nilai
            **{top_value:.4f}**.

            Fitur berikutnya adalah **{second_feature}**
            dengan nilai Mean |SHAP| sebesar **{second_value:.4f}**.
            """)

    elif len(order) == 1:

        top_index = int(order[0])

        top_feature = FEATURES[top_index]

        top_value = float(mean_abs[top_index])

        st.write(f"""
            Fitur dengan kontribusi rata-rata terbesar adalah
            **{top_feature}**, dengan nilai Mean |SHAP|
            sebesar **{top_value:.4f}**.
            """)

    st.caption(
        "Ringkasan dibuat berdasarkan nilai SHAP pada data input "
        "dan bukan merupakan kesimpulan kausal."
    )


# =========================================================
# GLOBAL RECOMMENDATION
# =========================================================

st.divider()

section_title(
    "Rekomendasi strategis",
    "Saran evaluasi berdasarkan fitur yang paling berpengaruh pada data",
)


global_summary = global_feature_summary(
    data,
    shap_matrix,
)


recommendations = global_recommendations(
    global_summary,
)


if not recommendations:

    st.info("Belum tersedia rekomendasi strategis untuk data ini.")


for item in recommendations:

    with st.container(border=True):

        st.markdown(f"**{item['fitur']}**")

        if item["status"] == "rekomendasi":

            st.markdown(f"**Saran:** {item['saran']}")

            st.write(f"**Alasan:** {item['arah']}")

            st.write(f"**Tindak lanjut:** {item['tindak']}")

        elif item["status"] == "ditahan":

            st.write(f"**Catatan:** {item['catatan']}")

        else:

            st.write(f"**Catatan:** {item['catatan']}")


st.caption(DISCLAIMER)


# =========================================================
# LOCAL INTERPRETATION
# =========================================================

st.divider()

section_title(
    "Interpretasi satu observasi",
    "Pilih satu baris untuk melihat kontribusi fitur dan rekomendasi tindak lanjut",
)


selected_index = st.number_input(
    "Nomor baris",
    min_value=0,
    max_value=len(data) - 1,
    value=0,
    step=1,
)


selected_index = int(selected_index)

selected_data = data.iloc[[selected_index]]

selected_prediction = int(predictions[selected_index])

selected_probability = float(probabilities[selected_index])


# ---------------------------------------------------------
# SELECTED PREDICTION
# ---------------------------------------------------------

if selected_prediction == 1:

    st.error(f"Churn · probabilitas {selected_probability * 100:.2f}%")

else:

    st.success(f"Tidak Churn · probabilitas {selected_probability * 100:.2f}%")


# ---------------------------------------------------------
# FEATURE VALUES
# ---------------------------------------------------------

with st.expander("Lihat nilai fitur"):

    st.dataframe(
        selected_data.T.rename(
            columns={
                selected_data.index[0]: "Nilai",
            }
        ),
        width="stretch",
    )


# ---------------------------------------------------------
# LOCAL SHAP WATERFALL
# ---------------------------------------------------------

with st.spinner("Menghitung interpretasi lokal..."):

    plot_waterfall(
        explainer,
        selected_data,
    )


st.caption(
    "Waterfall plot menjelaskan kontribusi masing-masing fitur "
    "terhadap output model pada observasi yang dipilih."
)


# =========================================================
# LOCAL RECOMMENDATION
# =========================================================

st.write("")

section_title(
    "Rekomendasi tindak lanjut pelanggan",
    "Saran evaluasi berdasarkan hasil prediksi dan kontribusi SHAP lokal",
)


if selected_prediction == 1:

    selected_shap = shap_matrix[selected_index]

    local_result = local_recommendations(
        selected_data.iloc[0],
        selected_shap,
    )

    if local_result["rekomendasi"]:

        for item in local_result["rekomendasi"]:

            with st.container(border=True):

                st.markdown(f"**{item['judul']}**")

                st.markdown("**Saran tindak lanjut**")

                for suggestion in item["saran"]:

                    st.markdown(f"- {suggestion}")

                st.markdown("**Alasan rekomendasi**")

                st.write(item["alasan"])

        if local_result.get("konteks"):

            with st.expander("Informasi tambahan pelanggan"):

                for context in local_result["konteks"]:

                    st.markdown(f"- **{context['fitur']}**: " f"{context['catatan']}")

    else:

        st.info("Belum ada aturan rekomendasi yang terpenuhi " "untuk pelanggan ini.")

else:

    st.info(
        "Pelanggan diprediksi tidak churn. " "Rekomendasi retensi tidak ditampilkan."
    )


st.caption(DISCLAIMER)
