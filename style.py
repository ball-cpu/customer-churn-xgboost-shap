import streamlit as st


def apply_style():
    st.markdown(
        """
        <style>

        /* =========================================================
           COLOR SYSTEM
        ========================================================= */

        :root {
            --bg: #0E1117;
            --surface: #151922;
            --surface-2: #1A1F29;
            --border: #282E39;

            --text: #E6E8EB;
            --muted: #9299A5;

            --accent: #5B8DEF;
            --accent-soft: #18243A;

            --success: #3FB477;
            --danger: #E76B6B;
        }


        /* =========================================================
           MAIN APP
        ========================================================= */

        .stApp {
            background: var(--bg);
            color: var(--text);
        }

        .block-container {
            max-width: 1120px;
            padding-top: 2.5rem;
            padding-bottom: 4rem;
        }


        /* =========================================================
           TYPOGRAPHY
        ========================================================= */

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


        /* =========================================================
           SIDEBAR
        ========================================================= */

        section[data-testid="stSidebar"] {
            background: #0B0E13;
            border-right: 1px solid var(--border);
        }

        section[data-testid="stSidebar"] > div {
            padding-top: 1.5rem;
        }

        section[data-testid="stSidebar"]
        [data-testid="stSidebarNavLink"] {
            border-radius: 7px;
            margin: 0.12rem 0.4rem;
        }

        section[data-testid="stSidebar"]
        [data-testid="stSidebarNavLink"]:hover {
            background: #151A23;
        }

        section[data-testid="stSidebar"]
        [data-testid="stSidebarNavLink"][aria-current="page"] {
            background: #171D28;
        }

        section[data-testid="stSidebar"]
        [data-testid="stSidebarNavLink"][aria-current="page"] span {
            color: #FFFFFF;
            font-weight: 650;
        }


        /* =========================================================
           NATIVE CONTAINERS
        ========================================================= */

        [data-testid="stVerticalBlockBorderWrapper"] {
            background: var(--surface);
            border-color: var(--border) !important;
            border-radius: 9px !important;
        }


        /* =========================================================
           METRICS
        ========================================================= */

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


        /* =========================================================
           INPUTS
        ========================================================= */

        div[data-baseweb="select"] > div {
            background: #151922;
            border-color: #303744;
            border-radius: 7px;
        }

        input,
        textarea {
            background: #151922 !important;
            color: var(--text) !important;
            border-color: #303744 !important;
            border-radius: 7px !important;
        }

        input:focus,
        textarea:focus {
            border-color: var(--accent) !important;
            box-shadow: 0 0 0 1px var(--accent) !important;
        }


        /* =========================================================
           BUTTONS
        ========================================================= */

        .stButton > button {
            border-radius: 7px;
            min-height: 2.55rem;
            font-weight: 650;
            box-shadow: none;
        }


        /* =========================================================
           FILE UPLOADER
        ========================================================= */

        [data-testid="stFileUploader"] {
            background: var(--surface);
            border: 1px dashed #343B48;
            border-radius: 9px;
        }


        /* =========================================================
           DATAFRAME
        ========================================================= */

        [data-testid="stDataFrame"] {
            border: 1px solid var(--border);
            border-radius: 8px;
            overflow: hidden;
        }


        /* =========================================================
           DIVIDER
        ========================================================= */

        hr {
            border: none !important;
            border-top: 1px solid var(--border) !important;
            margin: 1.5rem 0 !important;
        }


        /* =========================================================
           SHAP / MATPLOTLIB IMAGE
        ========================================================= */

        [data-testid="stImage"] img {
            border-radius: 8px;
        }


        /* =========================================================
           CAPTION
        ========================================================= */

        .stCaption {
            color: var(--muted) !important;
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
