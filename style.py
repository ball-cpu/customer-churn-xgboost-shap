import streamlit as st


def apply_style():
    st.markdown(
        """
    <style>
    /* ==================== */
    /* NEOBRUTALISM GLOBAL  */
    /* ==================== */

    /* Import font tebal */
    @import url('https://fonts.googleapis.com/css2?family=Space+Grotesk:wght@400;600;700&display=swap');

    /* Seluruh app */
    html, body, [class*="css"] {
        font-family: 'Space Grotesk', sans-serif;
    }

    /* Sembunyikan header default Streamlit */
    #MainMenu {visibility: hidden;}
    footer {visibility: hidden;}
    header {visibility: hidden;}

    /* Sidebar */
    [data-testid="stSidebar"] {
        background-color: #FFFDF5;
        border-right: 3px solid #0A0A0A;
    }

    /* Sidebar navigation items */
    [data-testid="stSidebarNav"] a {
        font-weight: 700;
        font-size: 0.95rem;
        letter-spacing: 0.05em;
        text-transform: uppercase;
        color: #0A0A0A !important;
        padding: 8px 12px;
        border: 2px solid transparent;
        border-radius: 0px;
        transition: all 0.1s;
    }

    [data-testid="stSidebarNav"] a:hover {
        background-color: #F5C518;
        border: 2px solid #0A0A0A;
        box-shadow: 3px 3px 0px #0A0A0A;
    }

    /* Metric cards */
    [data-testid="stMetric"] {
        background-color: #FFFDF5;
        border: 3px solid #0A0A0A;
        box-shadow: 5px 5px 0px #0A0A0A;
        padding: 16px;
        border-radius: 0px;
    }

    /* Tombol primary */
    .stButton > button {
        background-color: #F5C518 !important;
        color: #0A0A0A !important;
        border: 3px solid #0A0A0A !important;
        box-shadow: 4px 4px 0px #0A0A0A !important;
        border-radius: 0px !important;
        font-weight: 700 !important;
        font-size: 1rem !important;
        text-transform: uppercase !important;
        letter-spacing: 0.05em !important;
        transition: all 0.1s !important;
        padding: 0.5rem 1.5rem !important;
    }

    .stButton > button:hover {
        box-shadow: 2px 2px 0px #0A0A0A !important;
        transform: translate(2px, 2px) !important;
    }

    .stButton > button:active {
        box-shadow: 0px 0px 0px #0A0A0A !important;
        transform: translate(4px, 4px) !important;
    }

    /* Input fields */
    [data-testid="stNumberInput"] input,
    [data-testid="stTextInput"] input,
    .stSelectbox select {
        border: 2.5px solid #0A0A0A !important;
        border-radius: 0px !important;
        background-color: #FFFDF5 !important;
        font-weight: 600 !important;
    }

    /* Selectbox */
    [data-testid="stSelectbox"] > div > div {
        border: 2.5px solid #0A0A0A !important;
        border-radius: 0px !important;
        background-color: #FFFDF5 !important;
    }

    /* Info box */
    [data-testid="stInfo"] {
        border: 3px solid #0A0A0A;
        border-radius: 0px;
        box-shadow: 4px 4px 0px #0A0A0A;
        background-color: #E8F4FD;
    }

    /* Success box */
    [data-testid="stSuccess"] {
        border: 3px solid #0A0A0A;
        border-radius: 0px;
        box-shadow: 4px 4px 0px #0A0A0A;
        background-color: #D4EDDA;
    }

    /* Error box */
    [data-testid="stError"] {
        border: 3px solid #0A0A0A;
        border-radius: 0px;
        box-shadow: 4px 4px 0px #0A0A0A;
        background-color: #F8D7DA;
    }

    /* Warning box */
    [data-testid="stWarning"] {
        border: 3px solid #0A0A0A;
        border-radius: 0px;
        box-shadow: 4px 4px 0px #0A0A0A;
        background-color: #FFF3CD;
    }

    /* Divider */
    hr {
        border: 2px solid #0A0A0A !important;
    }

    /* Dataframe */
    [data-testid="stDataFrame"] {
        border: 3px solid #0A0A0A;
        box-shadow: 5px 5px 0px #0A0A0A;
    }

    /* Expander */
    [data-testid="stExpander"] {
        border: 2.5px solid #0A0A0A !important;
        border-radius: 0px !important;
        box-shadow: 4px 4px 0px #0A0A0A !important;
    }

    /* File uploader */
    [data-testid="stFileUploader"] {
        border: 3px dashed #0A0A0A !important;
        border-radius: 0px !important;
        background-color: #F0EDE0 !important;
        padding: 1rem !important;
    }

    /* Spinner */
    [data-testid="stSpinner"] {
        color: #F5C518 !important;
    }

    </style>
    """,
        unsafe_allow_html=True,
    )
