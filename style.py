from pathlib import Path
import streamlit as st

CSS_PATH = Path("assets/css/theme.css")


def apply_style():
    css = CSS_PATH.read_text(encoding="utf-8")

    st.markdown(
        f"<style>{css}</style>",
        unsafe_allow_html=True,
    )
