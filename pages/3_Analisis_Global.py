import pandas as pd
import streamlit as st

from style import (
    apply_style,
    page_header,
    section_title,
)

from utils.loader import load_model
from utils.predictor import predict_batch
from utils.preprocessing import prepare_features
from utils.shap_utils import (
    plot_summary,
    plot_global_importance,
    plot_waterfall,
)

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
    page_title="Analisis Data Pelanggan",
    layout="wide",
)

apply_style()


model, explainer = load_model()


page_header(
    "MODUL 02",
    "Analisis Data Pelanggan",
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

            schema = pd.DataFrame(
                {
                    "Kolom": FEATURES,
                }
            )

            st.dataframe(
                schema,
                hide_index=True,
                width="stretch",
            )

    st.stop()


# =========================================================
# READ FILE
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


# =========================================================
# DATA INFO
# =========================================================

duplicate_count = int(data.duplicated().sum())


with st.container(
    border=True,
):

    info1, info2, info3 = st.columns(
        3,
        gap="large",
    )

    with info1:

        st.metric(
            "Observasi",
            f"{len(data):,}",
        )

    with info2:

        st.metric(
            "Fitur model",
            len(FEATURES),
        )

    with info3:

        st.metric(
            "Duplikat",
            duplicate_count,
        )


if duplicate_count > 0:

    st.warning(
        f"Terdapat {duplicate_count} baris duplikat. "
        "Aplikasi tidak menghapus duplikasi secara otomatis."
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
# RESULT DATAFRAME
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
# GLOBAL SHAP
# =========================================================

section_title(
    "Interpretasi global",
    "Distribusi kontribusi fitur terhadap output model pada seluruh observasi.",
)


with st.spinner("Menghitung nilai SHAP..."):

    plot_summary(
        explainer,
        data,
    )


st.caption(
    "Beeswarm menunjukkan distribusi kontribusi SHAP untuk setiap fitur. "
    "Posisi ke kanan menunjukkan kontribusi positif terhadap output model, "
    "sedangkan posisi ke kiri menunjukkan kontribusi negatif."
)


st.write("")


# =========================================================
# MEAN ABSOLUTE SHAP
# =========================================================

section_title(
    "Peringkat kontribusi fitur",
    "Mean |SHAP| digunakan untuk melihat besarnya kontribusi rata-rata setiap fitur.",
)


plot_global_importance(
    explainer,
    data,
)


st.caption(
    "Semakin besar nilai Mean |SHAP|, semakin besar kontribusi rata-rata "
    "fitur terhadap output model."
)


st.divider()


# =========================================================
# LOCAL SHAP
# =========================================================

section_title(
    "Interpretasi satu observasi",
    "Pilih satu baris untuk melihat kontribusi fitur terhadap prediksi individu.",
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
    "Waterfall plot menjelaskan kontribusi masing-masing fitur "
    "terhadap output model untuk observasi yang dipilih."
)
