import numpy as np
import pandas as pd

FEATURES = [
    "Call  Failure",
    "Complains",
    "Subscription  Length",
    "Charge  Amount",
    "Seconds of Use",
    "Frequency of use",
    "Frequency of SMS",
    "Distinct Called Numbers",
    "Age Group",
    "Tariff Plan",
    "Status",
    "Age",
    "Customer Value",
]


def prepare_features(df: pd.DataFrame) -> pd.DataFrame:
    """
    Validate and prepare model input.

    The application expects the same 13 feature names
    and ordering used by the trained XGBoost model.
    """

    missing_columns = [column for column in FEATURES if column not in df.columns]

    if missing_columns:
        raise ValueError("Kolom berikut tidak ditemukan: " + ", ".join(missing_columns))

    data = df[FEATURES].copy()

    for column in FEATURES:
        data[column] = pd.to_numeric(
            data[column],
            errors="coerce",
        )

    if data.isna().any().any():
        invalid_columns = data.columns[data.isna().any()].tolist()

        raise ValueError(
            "Terdapat nilai kosong atau non-numerik pada: " + ", ".join(invalid_columns)
        )

    values = data.to_numpy(dtype=float)

    if not np.isfinite(values).all():
        raise ValueError("Ditemukan nilai numerik yang tidak valid.")

    return data
