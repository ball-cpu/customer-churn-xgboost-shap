import numpy as np
import pandas as pd

from utils.constants import FEATURES


def prepare_features(
    df: pd.DataFrame,
) -> pd.DataFrame:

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
