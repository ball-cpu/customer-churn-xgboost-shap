import streamlit as st

# import style
import sys

st.set_page_config(page_title="Beranda", page_icon="🏠", layout="wide")
sys.path.append(".")
from style import apply_style
from utils.ui import page_header

apply_style()


page_header(
    "Sistem Prediksi Customer Churn",
    "Berbasis Extreme Gradient Boosting (XGBoost) dan SHAP",
    "📡",
)

col1, col2 = st.columns([2, 1])

with col1:
    st.markdown("""
    ### Tentang Aplikasi
    
    Aplikasi ini dikembangkan sebagai luaran dari penelitian skripsi 
    Program Studi Teknik Informatika, Universitas Malikussaleh.
    
    Sistem ini menggabungkan dua pendekatan utama:
    - **XGBoost** sebagai mesin prediksi customer churn
    - **SHAP** sebagai mesin interpretabilitas — menjelaskan *mengapa* 
    seorang pelanggan diprediksi akan churn
    
    ### Latar Belakang
    
    Industri telekomunikasi menghadapi tantangan serius berupa **customer churn** — 
    fenomena ketika pelanggan berhenti berlangganan layanan. 
    Kehilangan satu pelanggan bukan hanya kehilangan pendapatan bulanan, 
    tetapi juga hilangnya seluruh **Customer Lifetime Value (CLV)** pelanggan tersebut.
    
    Model prediksi konvensional hanya memberitahu *siapa* yang akan churn — 
    tanpa menjelaskan *mengapa*. Aplikasi ini menjawab keduanya.
    """)

with col2:
    st.info("""
    **Peneliti**
    
    Muhammad Iqbal
    
    NIM: 220170149
    
    Teknik Informatika
    
    Universitas Malikussaleh
    
    2026
    """)

st.divider()

col3, col4, col5 = st.columns(3)

with col3:
    st.success("""
    ### 🔍 Prediksi Individual
    Input data satu pelanggan secara manual dan dapatkan prediksi 
    churn beserta penjelasan SHAP per fitur secara lokal.
    """)

with col4:
    st.warning("""
    ### 📊 Analisis Global
    Upload file CSV berisi data seluruh pelanggan untuk prediksi 
    batch dan analisis faktor churn secara menyeluruh.
    """)

with col5:
    st.error("""
    ### 📈 SHAP Insight
    Visualisasi kontribusi setiap fitur terhadap prediksi — 
    global maupun per individu pelanggan.
    """)

st.divider()
st.caption(
    "Skripsi S1 — Teknik Informatika, Fakultas Teknik, "
    "Universitas Malikussaleh — 2026"
)
