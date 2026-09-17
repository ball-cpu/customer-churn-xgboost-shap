import streamlit as st
import shap
from xgboost import XGBClassifier

MODEL_PATH = "model/model.json"


@st.cache_resource
def load_model():
    """
    Memuat model XGBoost yang telah dilatih
    serta TreeExplainer untuk interpretasi SHAP.
    """

    model = XGBClassifier()

    model.load_model(MODEL_PATH)

    explainer = shap.TreeExplainer(model)

    return model, explainer
