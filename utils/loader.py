# import streamlit as st
# import shap

# from xgboost import XGBClassifier

# MODEL_PATH = "model/model.json"


# @st.cache_resource
# def load_model():
#     """
#     Memuat model XGBoost dan SHAP TreeExplainer.
#     Resource dicache agar tidak dimuat ulang pada setiap interaksi.
#     """

#     model = XGBClassifier()

#     model.load_model(MODEL_PATH)

#     explainer = shap.TreeExplainer(model)

#     return model, explainer

from pathlib import Path

import shap
import streamlit as st
from xgboost import XGBClassifier

from utils.constants import FEATURES

MODEL_PATH = Path(__file__).resolve().parents[1] / "model" / "model.json"


@st.cache_resource
def load_model():
    """Memuat model XGBoost dan SHAP TreeExplainer."""

    model = XGBClassifier()
    model.load_model(str(MODEL_PATH))

    model_features = model.get_booster().feature_names

    if model_features is None:
        raise RuntimeError(
            "Nama fitur model tidak tersedia; skema input tidak dapat diverifikasi."
        )

    if list(model_features) != FEATURES:
        raise RuntimeError(
            "Skema fitur model tidak cocok dengan aplikasi. "
            f"Diharapkan {len(FEATURES)} fitur, "
            f"ditemukan {len(model_features)}. "
            "Periksa model/model.json dan utils/constants.py."
        )

    explainer = shap.TreeExplainer(model)

    return model, explainer
