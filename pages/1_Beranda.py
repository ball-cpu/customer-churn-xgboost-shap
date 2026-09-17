import streamlit as st

from style import (
    apply_style,
    page_header,
    section_title,
)

st.set_page_config(
    page_title="Analisis Customer Churn",
    layout="wide",
)

apply_style()


page_header(
    # "SKRIPSI · TEKNIK INFORMATIKA",
    "Analisis Customer Churn",
    "Implementasi XGBoost dan SHAP untuk klasifikasi serta interpretasi prediksi customer churn.",
)

st.divider()


# =========================================================
# INTRO
# =========================================================

intro_left, intro_right = st.columns(
    [1.5, 1],
    gap="large",
)


with intro_left:

    section_title(
        "Tentang aplikasi",
    )

    st.write("""
        Aplikasi ini merupakan luaran implementasi penelitian
        customer churn menggunakan model **Extreme Gradient Boosting
        (XGBoost)** dan metode **SHapley Additive exPlanations (SHAP)**.
        """)

    st.write("""
        XGBoost digunakan untuk mengklasifikasikan pelanggan ke dalam
        kelas churn atau non-churn, sedangkan SHAP digunakan untuk
        menjelaskan kontribusi fitur terhadap hasil prediksi model.
        """)


with intro_right:

    with st.container(
        border=True,
    ):

        st.markdown("**Informasi penelitian**")

        st.write("**Dataset**")
        st.caption("Iranian Churn Dataset")

        st.write("**Model**")
        st.caption("Extreme Gradient Boosting (XGBoost)")

        st.write("**Interpretasi**")
        st.caption("SHapley Additive exPlanations (SHAP)")


st.divider()


# =========================================================
# DATASET
# =========================================================

section_title(
    "Dataset penelitian",
)


dataset_1, dataset_2, dataset_3 = st.columns(
    3,
    gap="large",
)


with dataset_1:
    st.metric(
        "Observasi",
        "3.150",
    )
    st.caption("Jumlah baris pada dataset.")


with dataset_2:
    st.metric(
        "Fitur",
        "13",
    )
    st.caption("Variabel input yang tersedia untuk model.")


with dataset_3:
    st.metric(
        "Target",
        "Churn",
    )
    st.caption("Klasifikasi biner.")


st.divider()


# =========================================================
# MODULES
# =========================================================

section_title(
    "Modul analisis",
)


module_1, module_2 = st.columns(
    2,
    gap="large",
)


with module_1:

    with st.container(
        border=True,
    ):

        st.caption("01 · PREDIKSI")

        st.markdown("### Prediksi individu")

        st.write("""
            Memasukkan satu observasi pelanggan untuk melihat
            klasifikasi, probabilitas churn, dan penjelasan
            SHAP secara lokal.
            """)


with module_2:

    with st.container(
        border=True,
    ):

        st.caption("02 · ANALISIS")

        st.markdown("### Analisis data pelanggan")

        st.write("""
            Mengolah file CSV untuk memperoleh prediksi batch
            dan melihat kontribusi fitur secara global.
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

st.caption("Muhammad Iqbal · 220170149 · Universitas Malikussaleh · 2026")
