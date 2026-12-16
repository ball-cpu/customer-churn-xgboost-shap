# Customer Churn Prediction using XGBoost and SHAP

A machine learning project for customer churn prediction using Extreme Gradient Boosting (XGBoost), Synthetic Minority Over-sampling Technique (SMOTE), and SHapley Additive exPlanations (SHAP).

This project includes a research notebook for model development and evaluation, as well as an interactive Streamlit application for customer churn prediction and model interpretation.

## Features

- **Customer Churn Prediction:** Predict individual customer churn probability.
- **Batch Prediction:** Upload CSV files to predict multiple customer records.
- **Local Interpretation:** Explain individual predictions using SHAP waterfall plots.
- **Global Interpretation:** Analyze feature contributions using SHAP summary plots and mean absolute SHAP values.
- **Recommendation Support:** Generate recommendations based on model interpretation and supporting research.
- **CSV Export:** Export prediction results for further analysis.
- **Input Validation:** Validate required columns and numeric values.

## Dataset

This project uses the [Iranian Churn Dataset](https://archive.ics.uci.edu/dataset/563/iranian+churn+dataset) from the UCI Machine Learning Repository.

**Dataset information:**

- Original observations: 3,150
- Duplicate rows removed: 300
- Observations after cleaning: 2,850
- Predictor features used: 12
- Target variable: `Churn`
- Target encoding: `0` = Non-Churn, `1` = Churn

The `Age Group` feature is excluded from the model, while `Age` is retained.

The dataset is not included in this repository. Download `Customer Churn.csv` from the UCI repository before running the research notebook.

## Methodology

The research workflow consists of the following stages:

1. Data preprocessing and duplicate removal.
2. Stratified train-test split using an 80:20 ratio.
3. Class imbalance handling using SMOTE on the training subset only.
4. Model training using XGBoost.
5. Model evaluation using accuracy, precision, recall, F1-score, and confusion matrix.
6. Model interpretation using SHAP for global and individual predictions.

SHAP values represent feature contributions to model outputs and do not establish causal relationships.

## Model Performance

Evaluation results on the 570-observation test set:

| Metric    |  Value |
| :-------- | -----: |
| Accuracy  | 94.91% |
| Precision | 78.30% |
| Recall    | 93.26% |
| F1-Score  | 85.13% |

SMOTE was applied exclusively to the training subset. The test subset retained its original class distribution.

These results represent one stratified train-test experiment and should not be interpreted as a guarantee of performance on other datasets or real-world telecommunications environments.

## Project Structure

```text
customer-churn-xgboost-shap/
├── .streamlit/
│   └── config.toml
├── model/
│   └── model.json
├── notebooks/
│   └── customer_churn_xgboost_shap.ipynb
├── pages/
│   ├── 1_Beranda.py
│   ├── 2_Prediksi.py
│   └── 3_Analisis_Global.py
├── utils/
│   ├── __init__.py
│   ├── ai_recom.py
│   ├── constants.py
│   ├── loader.py
│   ├── predictor.py
│   ├── preprocessing.py
│   ├── recommendation.py
│   └── shap_utils.py
├── Customer_Churn.py
├── style.py
├── requirements.txt
└── README.md
```

## Installation

### 1. Clone the Repository

```bash
git clone https://github.com/ball-cpu/customer-churn-xgboost-shap.git
cd customer-churn-xgboost-shap
```

### 2. Create a Virtual Environment

Python 3.13 is recommended.

**Windows (PowerShell):**

```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
```

**Linux/macOS:**

```bash
python3 -m venv .venv
source .venv/bin/activate
```

### 3. Install Dependencies

```bash
python -m pip install --upgrade pip
pip install -r requirements.txt
```

## API Configuration

The application uses the Google Gemini API to support AI-generated recommendations.

An API key is required to use this feature.

### 1. Get a Gemini API Key

Obtain an API key through [Google AI Studio](https://aistudio.google.com/apikey).

### 2. Configure Streamlit Secrets

Create a `.streamlit/secrets.toml` file in the project root directory.

Add your API key:

```toml
API_KEY = "YOUR_GEMINI_API_KEY"
```

Replace `YOUR_GEMINI_API_KEY` with your actual API key.

**Important:**

- Never publish your API key in a public repository.
- Do not commit `.streamlit/secrets.toml` to Git.
- Keep your API key private and use Streamlit Secrets for local configuration.
- The `.gitignore` file excludes `.streamlit/secrets.toml` from Git tracking.

The Gemini API configuration is used by the AI recommendation feature. It is separate from the pre-trained XGBoost model.

## Running the Streamlit Application

After installing the dependencies and configuring the API key, run:

```bash
streamlit run Customer_Churn.py
```

The application will be available at:

```text
http://localhost:8501
```

The application loads the pre-trained XGBoost model from `model/model.json`. Model training is not performed when launching the application.

A dataset download is not required to run the pre-trained prediction application.

## Running the Research Notebook

The research notebook is available at:

`notebooks/customer_churn_xgboost_shap.ipynb`

To run the notebook:

1. Download the `Customer Churn.csv` file from the [UCI Iranian Churn Dataset page](https://archive.ics.uci.edu/dataset/563/iranian+churn+dataset).
2. Open the notebook using Jupyter Notebook or JupyterLab.
3. Place the downloaded dataset in the location expected by the notebook. If running in Google Colab, upload it to `/content/Customer Churn.csv` when the notebook uses that path.
4. Execute the notebook cells sequentially.

To launch Jupyter Notebook:

```bash
jupyter notebook
```

Or launch JupyterLab:

```bash
jupyter lab
```

## Required CSV Columns for Prediction

CSV files uploaded to the application must contain the following 12 numeric predictor columns. Column names must match the model schema exactly, including spaces.

```csv
Call  Failure,Complains,Subscription  Length,Charge  Amount,Seconds of Use,Frequency of use,Frequency of SMS,Distinct Called Numbers,Tariff Plan,Status,Age,Customer Value
0,0,36,0,133,2,0,2,1,2,30,5.4
```

The `Churn` target column is not required for inference. Additional columns are ignored when all required predictor columns are available.

## Limitations

- Model evaluation is based on a single stratified train-test split.
- Hyperparameter optimization and external validation are outside the scope of the current experiment.
- SHAP values explain model contributions, not causal relationships.
- Recommendations are intended as decision-support references and have not been experimentally validated in a telecommunications company.
- The application does not connect to a live telecommunications provider or automatically execute customer-retention campaigns.
- Do not upload identifiable or sensitive customer information without appropriate authorization.

## Dataset License and Citation

The Iranian Churn Dataset is licensed under the **Creative Commons Attribution 4.0 International (CC BY 4.0)** license.

This license permits sharing and adaptation of the dataset, provided appropriate attribution is given.

**Dataset citation:**

Iranian Churn [Dataset]. (2020). UCI Machine Learning Repository. https://doi.org/10.24432/C5JW3Z.

- [Dataset source and download](https://archive.ics.uci.edu/dataset/563/iranian+churn+dataset)
- [CC BY 4.0 License](https://creativecommons.org/licenses/by/4.0/)

The dataset license applies to the dataset and does not specify an open-source license for the project code.
