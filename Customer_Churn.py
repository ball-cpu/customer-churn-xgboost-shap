import streamlit as st

st.set_page_config(
    page_title="ChurnSight",
    page_icon="📡",
    layout="wide",
    initial_sidebar_state="expanded",
)

# Redirect langsung ke Beranda
st.switch_page("pages/1_Beranda.py")
