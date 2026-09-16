import streamlit as st


def page_header(title, subtitle=None):
    st.title(title)

    if subtitle:
        st.caption(subtitle)


def section_header(title, caption=None):
    st.subheader(title)

    if caption:
        st.caption(caption)
