import matplotlib.pyplot as plt
import shap
import streamlit as st


def plot_waterfall(explainer, input_data):
    """
    Menampilkan SHAP Waterfall Plot untuk satu pelanggan.
    """

    shap_values = explainer.shap_values(input_data)

    fig, ax = plt.subplots()

    shap.plots.waterfall(
        shap.Explanation(
            values=shap_values[0],
            base_values=explainer.expected_value,
            data=input_data.iloc[0],
            feature_names=input_data.columns.tolist(),
        ),
        show=False,
    )

    plt.tight_layout()
    st.pyplot(fig)
    plt.close()


def plot_summary(explainer, df_model):
    """
    Menampilkan SHAP Summary Plot untuk analisis global.
    """

    shap_values = explainer.shap_values(df_model)

    fig, ax = plt.subplots()

    shap.summary_plot(
        shap_values,
        df_model,
        plot_type="dot",
        show=False,
    )

    plt.title("SHAP Summary Plot — Pengaruh Fitur terhadap Churn")

    plt.tight_layout()

    st.pyplot(fig)

    plt.close()
