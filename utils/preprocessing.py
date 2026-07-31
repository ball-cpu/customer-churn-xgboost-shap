import pandas as pd


def preprocess_dataframe(df):

    df = df.copy()

    for col in ["International plan", "Voice mail plan"]:

        if df[col].dtype == object:

            df[col] = (
                df[col]
                .map({"Yes": 1, "No": 0, "Ya": 1, "Tidak": 0})
                .fillna(0)
                .astype(int)
            )

    return df
