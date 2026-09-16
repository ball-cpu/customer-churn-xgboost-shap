import matplotlib.pyplot as plt
import shap
import streamlit as st


def _dark_figure(width=9, height=5.5):
    fig = plt.figure(
        figsize=(width, height),
        facecolor="#151922",
    )

    return fig


def plot_waterfall(
    explainer,
    data,
):
    """
    Display local SHAP waterfall explanation.
    """

    explanation = explainer(
        data,
        check_additivity=False,
    )[0]

    fig = _dark_figure()

    shap.plots.waterfall(
        explanation,
        max_display=13,
        show=False,
    )

    ax = plt.gca()

    ax.set_facecolor("#151922")

    for text in ax.get_xticklabels() + ax.get_yticklabels():
        text.set_color("#E6E8EB")

    plt.tight_layout()

    st.pyplot(
        fig,
        use_container_width=True,
    )

    plt.close(fig)


def plot_summary(
    explainer,
    data,
):
    """
    Display global SHAP beeswarm plot.
    """

    explanation = explainer(
        data,
        check_additivity=False,
    )

    fig = _dark_figure(
        width=9,
        height=6,
    )

    shap.plots.beeswarm(
        explanation,
        max_display=13,
        show=False,
    )

    ax = plt.gca()

    ax.set_facecolor("#151922")

    for text in ax.get_xticklabels() + ax.get_yticklabels():
        text.set_color("#E6E8EB")

    plt.tight_layout()

    st.pyplot(
        fig,
        use_container_width=True,
    )

    plt.close(fig)
