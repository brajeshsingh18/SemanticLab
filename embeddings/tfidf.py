

from joblib import load
import os

# Path to the saved TF-IDF vectorizer
TFIDF_PATH = os.path.join(
    "saved_models",
    "tfidf",
    "tfidf_vectorizer.joblib"
)

# Load the vectorizer once
tfidf_vectorizer = load(TFIDF_PATH)


def get_tfidf_embedding(text):
    """
    Generate TF-IDF embedding for a single text.

    Parameters
    ----------
    text : str
        Input sentence.

    Returns
    -------
    scipy.sparse.csr_matrix
        TF-IDF feature vector.
    """
    return tfidf_vectorizer.transform([text])


def get_tfidf_embeddings(texts):
    """
    Generate TF-IDF embeddings for multiple texts.

    Parameters
    ----------
    texts : list[str]
        List of sentences.

    Returns
    -------
    scipy.sparse.csr_matrix
        TF-IDF feature matrix.
    """
    return tfidf_vectorizer.transform(texts)