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

    with st.container(
        border=True,
    ):

        st.markdown("### Format data")

        st.write("""
            File CSV harus memiliki 12 fitur yang digunakan model.
            Kolom **Churn** tidak diperlukan untuk menghasilkan prediksi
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


duplicate_count = int(data.duplicated().sum())


# =========================================================
# DATA SUMMARY
# =========================================================

with st.container(
    border=True,
):

    c1, c2, c3 = st.columns(
        3,
        gap="large",
    )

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
        "Aplikasi tidak menghapus duplikasi otomatis"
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
# PREDICTION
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


m1, m2, m3 = st.columns(
    3,
    gap="large",
)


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
    "Analisis kontribusi fitur terhadap output model pada seluruh observasi",
)


with st.spinner("Menghitung interpretasi SHAP..."):

    plot_summary(
        explainer,
        data,
    )


st.caption(
    "Beeswarm menunjukkan distribusi nilai SHAP untuk setiap fitur. "
    "Nilai yang berada di kanan menunjukkan kontribusi positif "
    "terhadap output model, sedangkan nilai di kiri menunjukkan kontribusi negatif"
)


# =========================================================
# GLOBAL IMPORTANCE
# =========================================================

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
    "Semakin besar Mean |SHAP|, semakin besar kontribusi rata-rata "
    "fitur terhadap output model"
)


# =========================================================
# DATA-DRIVEN EXPLANATION
# =========================================================

with st.expander(
    "Ringkasan interpretasi",
    expanded=True,
):

    # Hitung ulang secara ringan dari data SHAP
    explanation = explainer(
        data,
        check_additivity=False,
    )

    values = explanation.values

    if values.ndim == 3:
        values = values[:, :, 0]

    mean_abs = abs(values).mean(axis=0)

    order = mean_abs.argsort()[::-1]

    if order is not None:

        top_index = int(order[0])

        second_index = int(order[1])

        from utils.constants import FEATURE_LABELS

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
                **{top_value:.4f}**

                Fitur berikutnya adalah **{second_feature}**
                dengan nilai Mean |SHAP| sebesar **{second_value:.4f}**
                """)

        st.caption(
            "Ringkasan ini dibuat langsung dari nilai SHAP yang dihitung "
            "pada data input dan bukan merupakan kesimpulan kausal"
        )


st.divider()


# =========================================================
# LOCAL INTERPRETATION
# =========================================================

section_title(
    "Interpretasi satu observasi",
    "Pilih satu baris untuk melihat kontribusi fitur secara lokal",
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
    "terhadap output model pada observasi yang dipilih"
)
