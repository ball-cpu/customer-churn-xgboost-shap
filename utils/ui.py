import streamlit as st


def page_header(title: str, subtitle: str, icon: str):
    """
    Header utama setiap halaman.
    """
    st.title(f"{icon} {title}")
    st.markdown(subtitle)
    st.divider()


def section_header(title: str, caption: str | None = None):
    """
    Header setiap section.
    """
    st.subheader(title)

    if caption:
        st.caption(caption)


def info_card(title: str, body: str):
    """
    Card informasi.
    """
    st.info(f"""
**{title}**

{body}
""")


def success_card(title: str, body: str):
    """
    Card sukses.
    """
    st.success(f"""
**{title}**

{body}
""")


def warning_card(title: str, body: str):
    """
    Card peringatan.
    """
    st.warning(f"""
**{title}**

{body}
""")


def error_card(title: str, body: str):
    """
    Card error.
    """
    st.error(f"""
**{title}**

{body}
""")


def metric_row(metrics: list[dict]):
    """
    Menampilkan beberapa metric dalam satu baris.

    Contoh:

    metric_row([
        {
            "label": "Accuracy",
            "value": "93%"
        },
        {
            "label": "Precision",
            "value": "91%",
            "delta": "+1.2%"
        }
    ])
    """

    cols = st.columns(len(metrics))

    for col, metric in zip(cols, metrics):

        with col:

            st.metric(
                label=metric["label"],
                value=metric["value"],
                delta=metric.get("delta"),
            )
