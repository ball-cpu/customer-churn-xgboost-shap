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

apply_style()


model, explainer = load_model()


page_header(
    "MODUL 02",
    "Analisis Global",
    "Prediksi batch serta interpretasi kontribusi fitur pada kumpulan observasi.",
)

st.divider()


# =========================================================
# UPLOAD
# =========================================================

section_title(
    "Input data",
    "Unggah file CSV dengan struktur fitur yang sama seperti dataset penelitian.",
)


uploaded_file = st.file_uploader(
    "Pilih file CSV",
    type=["csv"],
    accept_multiple_files=False,
)


if uploaded_file is None:

    with st.container(
        border=True,
    ):

        st.markdown("### Format data")

        st.write("""
            File CSV harus memiliki 13 fitur yang digunakan model.
            Kolom **Churn** tidak diperlukan untuk menghasilkan prediksi.
            """)

        with st.expander(
            "Lihat struktur kolom",
        ):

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
# LOAD DATA
# =========================================================

try:

    raw_data = pd.read_csv(uploaded_file)

except Exception as error:

    st.error(f"File tidak dapat dibaca: {error}")

    st.stop()


# =========================================================
# VALIDATE
# =========================================================

try:

    data = prepare_features(raw_data)

except ValueError as error:

    st.error(str(error))

    st.stop()


duplicate_count = int(data.duplicated().sum())


# =========================================================
# SUMMARY
# =========================================================

with st.container(
    border=True,
):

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
        "Aplikasi tidak menghapus duplikasi otomatis."
    )


with st.expander(
    "Pratinjau data",
):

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
    "Klasifikasi yang dihasilkan oleh model XGBoost.",
)


with st.spinner("Menjalankan prediksi..."):

    predictions, probabilities = predict_batch(
        model,
        data,
    )


total = len(predictions)

churn_count = int((predictions == 1).sum())

non_churn_count = int((predictions == 0).sum())


metric1, metric2, metric3 = st.columns(
    3,
    gap="large",
)


with metric1:

    st.metric(
        "Total observasi",
        f"{total:,}",
    )


with metric2:

    st.metric(
        "Prediksi churn",
        f"{churn_count:,}",
    )


with metric3:

    st.metric(
        "Prediksi tidak churn",
        f"{non_churn_count:,}",
    )


st.write("")


# =========================================================
# TABLE
# =========================================================

result = raw_data.copy()


result["Prediksi"] = ["Churn" if value == 1 else "Tidak Churn" for value in predictions]


result["Probabilitas Churn (%)"] = (probabilities * 100).round(2)


st.dataframe(
    result,
    width="stretch",
    height=430,
)


csv_result = result.to_csv(index=False).encode("utf-8")


st.download_button(
    "Unduh hasil prediksi",
    data=csv_result,
    file_name="hasil_prediksi_churn.csv",
    mime="text/csv",
    width="content",
)


st.divider()


# =========================================================
# SHAP GLOBAL
# =========================================================

section_title(
    "Interpretasi global",
    "Analisis SHAP dilakukan setelah prediksi batch selesai.",
)


run_shap = st.button(
    "Jalankan interpretasi SHAP",
    type="secondary",
    width="content",
)


if run_shap:

    with st.spinner("Menghitung SHAP..."):

        plot_summary(
            explainer,
            data,
        )

    st.caption(
        "Beeswarm menunjukkan distribusi kontribusi "
        "setiap fitur terhadap output model."
    )

    st.write("")

    section_title(
        "Peringkat kontribusi fitur",
        "Mean |SHAP| digunakan untuk melihat besarnya kontribusi rata-rata setiap fitur.",
    )

    plot_global_importance(
        explainer,
        data,
    )

    st.caption(
        "Semakin besar Mean |SHAP|, semakin besar kontribusi "
        "rata-rata fitur terhadap output model."
    )

    with st.expander(
        "Cara membaca hasil",
    ):

        st.markdown("""
            **Beeswarm** menunjukkan distribusi nilai SHAP
            pada seluruh observasi. Posisi ke kanan menunjukkan
            kontribusi positif terhadap output model, sedangkan
            posisi ke kiri menunjukkan kontribusi negatif.

            **Peringkat kontribusi** menggunakan Mean |SHAP|
            untuk melihat besarnya kontribusi rata-rata fitur
            tanpa mempertimbangkan arah kontribusinya.

            **Waterfall** pada bagian bawah digunakan untuk
            melihat kontribusi fitur pada satu observasi.
            """)

    st.divider()

    # =====================================================
    # LOCAL SHAP
    # =====================================================

    section_title(
        "Interpretasi satu observasi",
        "Pilih satu baris untuk melihat kontribusi fitur secara lokal.",
    )

    selected_index = st.number_input(
        "Nomor baris",
        min_value=0,
        max_value=max(
            len(data) - 1,
            0,
        ),
        value=0,
        step=1,
    )

    selected_data = data.iloc[[selected_index]]

    selected_prediction = int(predictions[selected_index])

    selected_probability = float(probabilities[selected_index])

    if selected_prediction == 1:

        st.error(f"Churn · probabilitas " f"{selected_probability * 100:.2f}%")

    else:

        st.success(f"Tidak Churn · probabilitas " f"{selected_probability * 100:.2f}%")

    with st.expander(
        "Lihat nilai fitur",
    ):

        st.dataframe(
            selected_data.T.rename(columns={selected_index: "Nilai"}),
            width="stretch",
        )

    with st.spinner("Menghitung interpretasi lokal..."):

        plot_waterfall(
            explainer,
            selected_data,
        )

    st.caption(
        "Waterfall plot menjelaskan kontribusi fitur "
        "terhadap output model pada observasi yang dipilih."
    )
