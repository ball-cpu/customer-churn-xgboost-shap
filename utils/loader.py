import streamlit as st
import pickle
import numpy as np
import pandas as pd
import shap
import matplotlib.pyplot as plt
from xgboost import XGBClassifier


@st.cache_resource
def load_model():
    from xgboost import XGBClassifier
    import shap

    # Load model dari format native
    model = XGBClassifier()
    model.load_model("models/model.json")

    # Buat explainer baru dari model yang diload
    explainer = shap.TreeExplainer(model)

    return model, explainer
