"""
Generate TF-IDF features and save them.
"""

import os
import pandas as pd
from joblib import dump
from scipy.sparse import save_npz
from sklearn.feature_extraction.text import TfidfVectorizer

# ------------------------------------
# Paths
# ------------------------------------

DATA_PATH = "data/processed/train.csv"

FEATURE_PATH = "data/processed/tfidf"

MODEL_PATH = "saved_models/tfidf"

os.makedirs(FEATURE_PATH, exist_ok=True)
os.makedirs(MODEL_PATH, exist_ok=True)

# ------------------------------------
# Load Dataset
# ------------------------------------

df = pd.read_csv(DATA_PATH)

q1 = df["question1"].fillna("").astype(str)

q2 = df["question2"].fillna("").astype(str)

# ------------------------------------
# Train TF-IDF Vectorizer
# ------------------------------------

vectorizer = TfidfVectorizer(
    max_features=5000,
    ngram_range=(1, 2)
)

# Fit on complete corpus

corpus = pd.concat([q1, q2])

vectorizer.fit(corpus)

# ------------------------------------
# Generate Features
# ------------------------------------

X_q1 = vectorizer.transform(q1)

X_q2 = vectorizer.transform(q2)

# ------------------------------------
# Save Features
# ------------------------------------

save_npz(
    os.path.join(FEATURE_PATH, "q1_features.npz"),
    X_q1
)

save_npz(
    os.path.join(FEATURE_PATH, "q2_features.npz"),
    X_q2
)

# ------------------------------------
# Save Vectorizer
# ------------------------------------

dump(
    vectorizer,
    os.path.join(MODEL_PATH, "vectorizer.joblib")
)

print("TF-IDF features generated successfully.")