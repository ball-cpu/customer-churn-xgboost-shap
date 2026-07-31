def predict_single(model, data):
    prediction = model.predict(data)[0]
    probability = model.predict_proba(data)[0]

    return prediction, probability


def predict_batch(model, data):
    prediction = model.predict(data)
    probability = model.predict_proba(data)[:, 1]

    return prediction, probability
