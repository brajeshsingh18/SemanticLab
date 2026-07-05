from joblib import load

vectorizer = load("saved_models/embeddings/bow/count_vectorizer.joblib")


def get_bow_embedding(text):
    return vectorizer.transform([text]).toarray()