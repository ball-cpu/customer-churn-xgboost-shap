import numpy as np
import matplotlib.pyplot as plt
import shap
import streamlit as st

# =========================================================
# THEME
# =========================================================

BG = "#0E1117"
SURFACE = "#151922"

TEXT = "#E6E8EB"
MUTED = "#9299A5"
GRID = "#303744"

ACCENT = "#5B8DEF"


# =========================================================
# DISPLAY NAME
# Internal column names remain unchanged because the
# trained XGBoost model expects those names.
# These names are only used for charts and UI.
# =========================================================

FEATURE_LABELS = {
    "Call  Failure": "Kegagalan Panggilan",
    "Complains": "Keluhan",
    "Subscription  Length": "Lama Berlangganan",
    "Charge  Amount": "Besaran Tagihan",
    "Seconds of Use": "Durasi Penggunaan",
    "Frequency of use": "Frekuensi Penggunaan",
    "Frequency of SMS": "Frekuensi SMS",
    "Distinct Called Numbers": "Jumlah Nomor Tujuan Unik",
    "Age Group": "Kelompok Usia",
    "Tariff Plan": "Jenis Tarif",
    "Status": "Status Pelanggan",
    "Age": "Usia",
    "Customer Value": "Nilai Pelanggan",
}


# =========================================================
# HELPERS
# =========================================================


def _style_axis(ax):
    """
    Menyesuaikan elemen Matplotlib dengan tema dark.
    """

    ax.set_facecolor(SURFACE)

    ax.tick_params(
        axis="both",
        colors=TEXT,
        labelsize=10,
    )

    ax.xaxis.label.set_color(TEXT)
    ax.yaxis.label.set_color(TEXT)

    for spine in ax.spines.values():
        spine.set_color(GRID)

    ax.grid(
        color=GRID,
        linestyle=":",
        linewidth=0.7,
        alpha=0.40,
    )

    ax.set_axisbelow(True)


def _style_all_text(fig):
    """
    Memaksa seluruh text yang dibuat Matplotlib/SHAP
    menggunakan warna terang.
    """

    for ax in fig.axes:

        for text in ax.texts:
            text.set_color(TEXT)

        for label in ax.get_xticklabels():
            label.set_color(TEXT)

        for label in ax.get_yticklabels():
            label.set_color(TEXT)

        ax.xaxis.label.set_color(TEXT)
        ax.yaxis.label.set_color(TEXT)


def _translate_feature_names(names):
    """
    Menerjemahkan nama fitur hanya untuk tampilan.
    """

    return [
        FEATURE_LABELS.get(
            str(name),
            str(name),
        )
        for name in names
    ]


# =========================================================
# LOCAL SHAP
# =========================================================


def plot_waterfall(
    explainer,
    data,
):
    """
    Menampilkan SHAP Waterfall untuk satu observasi.
    """

    explanation = explainer(
        data,
        check_additivity=False,
    )[0]

    # Terjemahkan nama fitur hanya pada objek
    # visualisasi, bukan pada data model.
    explanation.feature_names = _translate_feature_names(data.columns)

    fig = plt.figure(
        figsize=(10, 6.2),
        facecolor=BG,
    )

    shap.plots.waterfall(
        explanation,
        max_display=13,
        show=False,
    )

    for ax in fig.axes:
        _style_axis(ax)

    _style_all_text(fig)

    fig.subplots_adjust(
        left=0.34,
        right=0.97,
        top=0.92,
        bottom=0.11,
    )

    st.pyplot(
        fig,
        width="stretch",
    )

    plt.close(fig)


# =========================================================
# GLOBAL SHAP
# =========================================================


def plot_summary(
    explainer,
    data,
):
    """
    SHAP Beeswarm untuk melihat distribusi kontribusi
    setiap fitur pada seluruh observasi.
    """

    explanation = explainer(
        data,
        check_additivity=False,
    )

    explanation.feature_names = _translate_feature_names(data.columns)

    fig = plt.figure(
        figsize=(10, 7),
        facecolor=BG,
    )

    shap.plots.beeswarm(
        explanation,
        max_display=13,
        show=False,
    )

    for ax in fig.axes:
        _style_axis(ax)

    _style_all_text(fig)

    # Colorbar
    if len(fig.axes) > 1:

        colorbar_ax = fig.axes[-1]

        colorbar_ax.tick_params(
            colors=TEXT,
            labelsize=9,
        )

        colorbar_ax.yaxis.label.set_color(TEXT)

        for label in colorbar_ax.get_yticklabels():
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


# =========================================================
# MEAN ABSOLUTE SHAP
# =========================================================


def plot_global_importance(
    explainer,
    data,
):
    """
    Menampilkan ranking kontribusi fitur berdasarkan
    Mean Absolute SHAP Value.
    """

    explanation = explainer(
        data,
        check_additivity=False,
    )

    values = np.asarray(explanation.values)

    # Untuk beberapa versi/model SHAP,
    # output dapat mempunyai dimensi tambahan.
    if values.ndim == 3:
        values = values[:, :, 0]

    mean_abs_shap = np.abs(values).mean(axis=0)

    original_names = list(data.columns)

    display_names = _translate_feature_names(original_names)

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
