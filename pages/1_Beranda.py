import streamlit as st

from style import (
    apply_style,
    page_header,
    section_title,
)

from utils.constants import (
    DATASET_INFO,
    MODEL_INFO,
    MODEL_METRICS,
)

apply_style()


page_header(
    "SKRIPSI · TEKNIK INFORMATIKA",
    "Analisis Customer Churn",
    "Implementasi XGBoost dan SHAP untuk klasifikasi serta interpretasi prediksi customer churn.",
)

st.divider()


# =========================================================
# INTRODUCTION
# =========================================================

left, right = st.columns(
    [1.45, 1],
    gap="large",
)


with left:

    section_title("Tentang penelitian")

    st.write("""
        Penelitian ini menggunakan **Extreme Gradient Boosting (XGBoost)**
        sebagai model klasifikasi untuk memprediksi customer churn.
        """)

    st.write("""
        Metode **SHapley Additive exPlanations (SHAP)** digunakan
        untuk menjelaskan kontribusi fitur terhadap hasil prediksi
        model pada tingkat global dan lokal.
        """)


with right:

    with st.container(
        border=True,
    ):

        st.markdown("**Informasi penelitian**")

        st.write("**Dataset**")

        st.caption(DATASET_INFO["name"])

        st.write("**Sumber**")

        st.caption("UCI Machine Learning Repository")

        st.write("**DOI**")

        st.code(
            DATASET_INFO["doi"],
            language=None,
        )

        st.link_button(
            "Buka dataset UCI",
            DATASET_INFO["url"],
            width="content",
        )


st.divider()


# =========================================================
# DATASET SUMMARY
# =========================================================

section_title("Data penelitian")


data1, data2, data3 = st.columns(
    3,
    gap="large",
)


with data1:

    st.metric(
        "Observasi awal",
        f"{DATASET_INFO['instances_initial']:,}",
    )

    st.caption("Jumlah observasi pada dataset UCI.")


with data2:

    st.metric(
        "Duplikat dihapus",
        f"{DATASET_INFO['duplicates_removed']:,}",
    )

    st.caption("Hasil pemeriksaan kualitas data.")


with data3:

    st.metric(
        "Data pemodelan",
        f"{DATASET_INFO['instances_modeling']:,}",
    )

    st.caption("Observasi setelah penghapusan duplikasi.")


st.divider()


# =========================================================
# MODEL PERFORMANCE
# =========================================================

section_title(
    "Performa model",
    "Hasil evaluasi XGBoost pada data uji.",
)


metric1, metric2, metric3, metric4 = st.columns(
    4,
    gap="large",
)


with metric1:

    st.metric(
        "Accuracy",
        f"{MODEL_METRICS['Accuracy']:.2f}%",
    )


with metric2:

    st.metric(
        "Precision",
        f"{MODEL_METRICS['Precision']:.2f}%",
    )


with metric3:

    st.metric(
        "Recall",
        f"{MODEL_METRICS['Recall']:.2f}%",
    )


with metric4:

    st.metric(
        "F1-Score",
        f"{MODEL_METRICS['F1-Score']:.2f}%",
    )


st.caption("Model menggunakan 200 pohon, max depth 5, dan learning rate 0.1.")


st.divider()


# =========================================================
# MODULES
# =========================================================

section_title("Modul aplikasi")


module1, module2 = st.columns(
    2,
    gap="large",
)


with module1:

    with st.container(
        border=True,
    ):

        st.caption("01 · PREDIKSI")

        st.markdown("### Prediksi individu")

        st.write("""
            Masukkan karakteristik satu pelanggan untuk melihat
            hasil klasifikasi, probabilitas churn, dan interpretasi
            SHAP secara lokal.
            """)


with module2:

    with st.container(
        border=True,
    ):

        st.caption("02 · ANALISIS GLOBAL")

        st.markdown("### Analisis data pelanggan")

        st.write("""
            Unggah data pelanggan untuk menghasilkan prediksi batch
            dan menganalisis kontribusi fitur menggunakan SHAP.
            """)


st.divider()


with st.container(
    border=True,
):

    st.caption("Interpretasi")

    st.write("""
        Nilai SHAP digunakan untuk menjelaskan kontribusi fitur
        terhadap output model. Nilai tersebut tidak digunakan
        sebagai bukti hubungan sebab-akibat.
        """)


st.write("")

st.caption(
    "Muhammad Iqbal · 220170149 · Teknik Informatika · Universitas Malikussaleh · 2026"
)
