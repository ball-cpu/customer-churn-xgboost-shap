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
    "Analisis Faktor-Faktor Kunci yang Memengaruhi Customer Churn",
    "Implementasi model Extreme Gradient Boosting (XGBoost) "
    "dan metode SHapley Additive exPlanations (SHAP) "
    "untuk klasifikasi dan interpretasi prediksi customer churn",
)

st.divider()


# =========================================================
# PENELITIAN + INFORMASI
# =========================================================

left, right = st.columns(
    [1.55, 1],
    gap="large",
)


with left:

    section_title("Tentang penelitian")

    st.write("""
        Penelitian ini menggunakan **Extreme Gradient Boosting (XGBoost)**
        sebagai model klasifikasi untuk memprediksi customer churn
        """)

    st.write("""
        Metode **SHapley Additive exPlanations (SHAP)** digunakan untuk
        menjelaskan kontribusi fitur terhadap hasil prediksi model
        pada tingkat global dan lokal
        """)

    st.write("")

    st.markdown("""
        **Alur penelitian**

        Data pelanggan → prapemrosesan → XGBoost → evaluasi →
        interpretasi SHAP
        """)


with right:

    with st.container(
        border=True,
    ):

        st.markdown("### Informasi penelitian")

        st.write("**Dataset**")

        st.caption(DATASET_INFO["name"])

        st.write("**Sumber**")

        st.caption("UCI Machine Learning Repository")

        st.markdown(f"""
            **DOI**
            [10.24432/C5JW3Z]({DATASET_INFO["doi_url"]})
            """)

        st.write("")


st.divider()


# =========================================================
# DATA PENELITIAN
# =========================================================

section_title("Data penelitian")


dataset1, dataset2, dataset3 = st.columns(
    3,
    gap="large",
)


with dataset1:

    st.metric(
        "Observasi awal",
        f"{DATASET_INFO['instances_initial']:,}",
    )

    st.caption("Data sebelum pemeriksaan duplikasi")


with dataset2:

    st.metric(
        "Duplikat",
        f"{DATASET_INFO['duplicates_removed']:,}",
    )

    st.caption("Observasi yang dihapus sebelum pemodelan")


with dataset3:

    st.metric(
        "Data pemodelan",
        f"{DATASET_INFO['instances_modeling']:,}",
    )

    st.caption("Data setelah penghapusan duplikasi")


st.divider()


# =========================================================
# PERFORMA MODEL
# =========================================================

section_title(
    "Performa model",
    "Hasil evaluasi XGBoost pada 570 data uji",
)


m1, m2, m3, m4 = st.columns(
    4,
    gap="large",
)


with m1:

    st.metric(
        "Accuracy",
        f"{MODEL_METRICS['Accuracy']:.2f}%",
    )


with m2:

    st.metric(
        "Precision",
        f"{MODEL_METRICS['Precision']:.2f}%",
    )


with m3:

    st.metric(
        "Recall",
        f"{MODEL_METRICS['Recall']:.2f}%",
    )


with m4:

    st.metric(
        "F1-Score",
        f"{MODEL_METRICS['F1-Score']:.2f}%",
    )


st.caption("XGBoost: 200 trees · max depth 5 · learning rate 0.1")


st.divider()


# =========================================================
# MODUL
# =========================================================

section_title("Fitur aplikasi")


module1, module2 = st.columns(
    2,
    gap="large",
)


with module1:

    with st.container(
        border=True,
    ):

        st.caption("PREDIKSI")

        st.markdown("### Prediksi individu")

        st.write("""
            Masukkan karakteristik satu pelanggan untuk melihat
            hasil klasifikasi, probabilitas churn, dan interpretasi
            SHAP secara lokal
            """)


with module2:

    with st.container(
        border=True,
    ):

        st.caption("ANALISIS GLOBAL")

        st.markdown("### Analisis data pelanggan")

        st.write("""
            Unggah data pelanggan untuk menghasilkan prediksi batch
            dan menganalisis kontribusi fitur menggunakan SHAP
            """)


st.divider()


st.caption(
    "Muhammad Iqbal · 220170149 · Teknik Informatika · Universitas Malikussaleh · 2026"
)
