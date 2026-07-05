import pickle

with open("saved_models/models/rf/random_forest.pkl", "rb") as f:
    model = pickle.load(f)


def predict(features):
    return model.predict(features)


def predict_proba(features):
    return model.predict_proba(features)