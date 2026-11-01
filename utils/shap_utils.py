import numpy as np
import matplotlib.pyplot as plt
import shap
import streamlit as st

from utils.constants import FEATURE_LABELS

BG = "#0E1117"
SURFACE = "#151922"

TEXT = "#E6E8EB"
GRID = "#303744"

ACCENT = "#5B8DEF"


def translate_features(names):

    return [
        FEATURE_LABELS.get(
            str(name),
            str(name),
        )
        for name in names
    ]


def style_axis(
    ax,
):

    ax.set_facecolor(SURFACE)

    ax.tick_params(
        axis="both",
        colors=TEXT,
        labelsize=9,
    )

    ax.xaxis.label.set_color(TEXT)

    ax.yaxis.label.set_color(TEXT)

    for spine in ax.spines.values():

        spine.set_color(GRID)

    ax.grid(
        color=GRID,
        linestyle=":",
        linewidth=0.7,
        alpha=0.35,
    )

    ax.set_axisbelow(True)


def style_text(
    fig,
):

    for ax in fig.axes:

        for text in ax.texts:

            text.set_color(TEXT)

        for label in ax.get_xticklabels():

            label.set_color(TEXT)

        for label in ax.get_yticklabels():

            label.set_color(TEXT)


def plot_waterfall(
    explainer,
    data,
):

    explanation = explainer(
        data,
        check_additivity=False,
    )[0]

    explanation.feature_names = translate_features(data.columns)

    fig = plt.figure(
        figsize=(10, 6.2),
        facecolor=BG,
    )

    shap.plots.waterfall(
        explanation,
        max_display=13,
        show=False,
    )

    fig.patch.set_facecolor(BG)

    for ax in fig.axes:

        style_axis(ax)

    style_text(fig)

    fig.subplots_adjust(
        left=0.35,
        right=0.97,
        top=0.92,
        bottom=0.11,
    )

    st.pyplot(
        fig,
        width="stretch",
    )

    plt.close(fig)


def plot_summary(
    explainer,
    data,
):

    explanation = explainer(
        data,
        check_additivity=False,
    )

    explanation.feature_names = translate_features(data.columns)

    fig = plt.figure(
        figsize=(10, 7),
        facecolor=BG,
    )

    shap.plots.beeswarm(
        explanation,
        max_display=13,
        show=False,
    )

    fig.patch.set_facecolor(BG)

    for ax in fig.axes:

        style_axis(ax)

    style_text(fig)

    if len(fig.axes) > 1:

        colorbar = fig.axes[-1]

        colorbar.tick_params(
            colors=TEXT,
            labelsize=9,
        )

        colorbar.yaxis.label.set_color(TEXT)

        for label in colorbar.get_yticklabels():

            label.set_color(TEXT)

    fig.subplots_adjust(
        left=0.31,
        right=0.90,
        top=0.94,
        bottom=0.12,
    )

    st.pyplot(
        fig,
        width="stretch",
    )

    plt.close(fig)


def plot_global_importance(
    explainer,
    data,
):

    explanation = explainer(
        data,
        check_additivity=False,
    )

    values = np.asarray(explanation.values)

    if values.ndim == 3:

        values = values[:, :, 0]

    mean_abs_shap = np.abs(values).mean(axis=0)

    original_names = list(data.columns)

    display_names = translate_features(original_names)

    order = np.argsort(mean_abs_shap)

    sorted_values = mean_abs_shap[order]

    sorted_names = [display_names[index] for index in order]

    fig, ax = plt.subplots(
        figsize=(9, 5.8),
        facecolor=BG,
    )

    ax.set_facecolor(SURFACE)

    ax.barh(
        sorted_names,
        sorted_values,
        color=ACCENT,
        height=0.58,
    )

    ax.set_xlabel(
        "Rata-rata |Nilai SHAP|",
        color=TEXT,
        fontsize=10,
        labelpad=10,
    )

    ax.tick_params(
        axis="both",
        colors=TEXT,
        labelsize=9,
    )

    for spine in ax.spines.values():

        spine.set_color(GRID)

    ax.grid(
        axis="x",
        color=GRID,
        linestyle="--",
        linewidth=0.7,
        alpha=0.4,
    )

    ax.set_axisbelow(True)

    fig.subplots_adjust(
        left=0.30,
        right=0.96,
        top=0.95,
        bottom=0.13,
    )

    st.pyplot(
        fig,
        width="stretch",
    )

    plt.close(fig)
