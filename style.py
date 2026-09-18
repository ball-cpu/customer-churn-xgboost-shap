import streamlit as st


def apply_style():
    st.markdown(
        """
        <style>

        :root {
            --bg: #0E1117;
            --surface: #151922;
            --surface-2: #1B202A;
            --border: #282E39;

            --text: #E6E8EB;
            --muted: #9299A5;

            --accent: #5B8DEF;
            --success: #3FB477;
            --danger: #E76B6B;
        }


        .stApp {
            background: var(--bg);
            color: var(--text);
        }


        .block-container {
            max-width: 1120px;
            padding-top: 2.3rem;
            padding-bottom: 4rem;
        }


        h1,
        h2,
        h3,
        h4 {
            letter-spacing: -0.025em;
        }


        h1 {
            font-weight: 720 !important;
        }


        h2,
        h3 {
            font-weight: 650 !important;
        }


        .eyebrow {
            color: var(--accent);
            font-size: 0.70rem;
            font-weight: 700;
            letter-spacing: 0.12em;
            text-transform: uppercase;
            margin-bottom: 0.45rem;
        }


        .lead {
            max-width: 760px;
            color: var(--muted);
            font-size: 0.94rem;
            line-height: 1.7;
        }


        .muted {
            color: var(--muted);
            font-size: 0.84rem;
            line-height: 1.6;
        }


        /* Top navigation */
        [data-testid="stHeader"] {
            background: var(--bg);
        }


        /* Native bordered containers */
        [data-testid="stVerticalBlockBorderWrapper"] {
            background: var(--surface);
            border-color: var(--border) !important;
            border-radius: 9px !important;
        }


        /* Inputs */
        div[data-baseweb="select"] > div {
            background: var(--surface);
            border-color: #303744;
            border-radius: 7px;
        }


        input,
        textarea {
            background: var(--surface) !important;
            color: var(--text) !important;
            border-color: #303744 !important;
            border-radius: 7px !important;
        }


        input:focus,
        textarea:focus {
            border-color: var(--accent) !important;
            box-shadow: 0 0 0 1px var(--accent) !important;
        }


        /* Buttons */
        .stButton > button {
            border-radius: 7px;
            min-height: 2.55rem;
            font-weight: 650;
            box-shadow: none;
        }


        /* File uploader */
        [data-testid="stFileUploader"] {
            background: var(--surface);
            border: 1px dashed #343B48;
            border-radius: 9px;
        }


        /* Metrics */
        div[data-testid="stMetric"] {
            background: transparent;
            border: none;
            padding: 0.15rem 0;
        }


        div[data-testid="stMetricLabel"] {
            color: var(--muted);
        }


        div[data-testid="stMetricValue"] {
            color: var(--text);
        }


        /* Dataframe */
        [data-testid="stDataFrame"] {
            border: 1px solid var(--border);
            border-radius: 8px;
            overflow: hidden;
        }


        /* Divider */
        hr {
            border: none !important;
            border-top: 1px solid var(--border) !important;
            margin: 1.5rem 0 !important;
        }


        /* Alert */
        [data-testid="stAlert"] {
            border-radius: 8px;
        }

        </style>
        """,
        unsafe_allow_html=True,
    )


def page_header(
    eyebrow: str,
    title: str,
    description: str = "",
):
    st.markdown(
        f'<div class="eyebrow">{eyebrow}</div>',
        unsafe_allow_html=True,
    )

    st.title(title)

    if description:
        st.markdown(
            f'<div class="lead">{description}</div>',
            unsafe_allow_html=True,
        )


def section_title(
    title: str,
    description: str = "",
):
    st.subheader(title)

    if description:
        st.markdown(
            f'<div class="muted">{description}</div>',
            unsafe_allow_html=True,
        )
