import streamlit as st

st.set_page_config(
    page_title="Analisis Customer Churn",
    layout="wide",
    initial_sidebar_state="collapsed",
)


beranda = st.Page(
    "pages/1_Beranda.py",
    title="Beranda",
)

prediksi = st.Page(
    "pages/2_Prediksi.py",
    title="Prediksi",
)

analisis_global = st.Page(
    "pages/3_Analisis_Global.py",
    title="Analisis Global",
)


pg = st.navigation(
    [
        beranda,
        prediksi,
        analisis_global,
    ],
    position="top",
)


pg.run()
