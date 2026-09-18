import pandas as pd


def predict_single(
    model,
    data: pd.DataFrame,
):

    prediction = int(model.predict(data)[0])

    probabilities = model.predict_proba(data)[0]

    return (
        prediction,
        probabilities,
    )


def predict_batch(
    model,
    data: pd.DataFrame,
):

    predictions = model.predict(data).astype(int)

    probabilities = model.predict_proba(data)[:, 1]

    return (
        predictions,
        probabilities,
    )
