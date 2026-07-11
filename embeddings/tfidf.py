from joblib import load
import os
TFIDF_PATH = os.path.join(
    "saved_models",
    "tfidf",
    "tfidf_vectorizer.joblib"
)
tfidf_vectorizer = load(TFIDF_PATH)

def get_tfidf_embedding(text):
    return tfidf_vectorizer.transform([text])

def get_tfidf_embeddings(texts):
    return tfidf_vectorizer.transform(texts)