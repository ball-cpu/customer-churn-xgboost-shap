import streamlit as st
import shap

from xgboost import XGBClassifier

MODEL_PATH = "model/model.json"


@st.cache_resource
def load_model():
    """
    Memuat model XGBoost dan SHAP TreeExplainer.
    Resource dicache agar tidak dimuat ulang pada setiap interaksi.
    """

    model = XGBClassifier()

    model.load_model(MODEL_PATH)

    explainer = shap.TreeExplainer(model)

    return model, explainer
