# Analisis Customer Churn

A Streamlit web application for customer churn prediction using a pre-trained XGBoost model and SHAP feature-attribution analysis.

## Features

- Individual customer churn prediction and probability estimation.
- Local interpretation using SHAP Waterfall Plots.
- Batch prediction from uploaded CSV files.
- Global interpretation using SHAP Summary Plots and Mean Absolute SHAP values.
- CSV export of prediction results.
- Input validation for required columns and numeric values.

## Dataset

This project uses the Iranian Churn Dataset from the UCI Machine Learning Repository.

- Source: https://doi.org/10.24432/C5JW3Z
- Original observations: 3,150
- Duplicate rows removed: 300
- Observations after cleaning: 2,850
- Predictor features used: 12
- Target encoding: `0` = Non-Churn, `1` = Churn

`Age Group` is excluded from the model, while `Age` is retained.

## Model Performance

Evaluation results on the 570-observation test set:

| Metric    |  Value |
| --------- | -----: |
| Accuracy  | 94.91% |
| Precision | 78.30% |
| Recall    | 93.26% |
| F1-Score  | 85.13% |

SMOTE is applied only to the training subset. The test subset is not oversampled. These results correspond to the reported experiment and should not be interpreted as a guarantee of performance on other datasets.

## Required CSV Columns

CSV uploads must contain the following 12 numeric predictor columns. Three column names contain double spaces and must match the model schema exactly.

```csv
Call  Failure,Complains,Subscription  Length,Charge  Amount,Seconds of Use,Frequency of use,Frequency of SMS,Distinct Called Numbers,Tariff Plan,Status,Age,Customer Value
0,0,36,0,133,2,0,2,1,2,30,5.4
```

The `Churn` target column is not required for inference. Additional columns are ignored when the required predictor columns are available.

## Installation

Python 3.13 is recommended.

```bash
python -m venv .venv
```

Activate the environment, then install the dependencies:

```bash
python -m pip install --upgrade pip
pip install -r requirements.txt
```

## Run the Application

Run this command from the project root:

```bash
streamlit run Customer_Churn.py
```

The application loads the pre-trained model from `model/model.json`. It does not retrain the model when launched.

## Limitations

- Evaluation is based on one stratified train-test split.
- Hyperparameter optimization and external validation are outside the current experiment.
- SHAP values describe feature contributions to model outputs and do not establish causal relationships.
- The application does not integrate with a live telecommunications provider or automatically execute customer-retention campaigns.
- Do not upload identifiable or sensitive customer information without appropriate authorization.
