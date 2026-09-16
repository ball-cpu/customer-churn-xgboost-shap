import streamlit as st
import shap
from xgboost import XGBClassifier

MODEL_PATH = "model/model.json"


@st.cache_resource
def load_model():
    """
    Load the trained XGBoost model and its SHAP TreeExplainer.

    The model is cached so Streamlit does not reload the JSON
    every time the user interacts with the page.
    """

    model = XGBClassifier()

    model.load_model(MODEL_PATH)

    explainer = shap.TreeExplainer(model)

    return model, explainer
