"""
Generate Sentence Transformer embeddings and semantic similarity features.
"""

import os
import numpy as np
import pandas as pd

from sentence_transformers import SentenceTransformer
from sklearn.metrics.pairwise import cosine_similarity
from scipy.spatial.distance import euclidean, cityblock

# ----------------------------------------------------
# Paths
# ----------------------------------------------------

DATA_PATH = "data/processed/train.csv"

FEATURE_PATH = "data/processed/sentence_transformer"

MODEL_PATH = "saved_models/sentence_transformer"

os.makedirs(FEATURE_PATH, exist_ok=True)
os.makedirs(MODEL_PATH, exist_ok=True)

# ----------------------------------------------------
# Load Dataset
# ----------------------------------------------------

df = pd.read_csv(DATA_PATH)

q1 = df["question1"].fillna("").astype(str).tolist()

q2 = df["question2"].fillna("").astype(str).tolist()

# ----------------------------------------------------
# Load Model
# ----------------------------------------------------

MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"

model = SentenceTransformer(MODEL_NAME)

# ----------------------------------------------------
# Generate Sentence Embeddings
# ----------------------------------------------------

q1_embeddings = model.encode(
    q1,
    batch_size=64,
    show_progress_bar=True,
    convert_to_numpy=True,
    normalize_embeddings=False
)

q2_embeddings = model.encode(
    q2,
    batch_size=64,
    show_progress_bar=True,
    convert_to_numpy=True,
    normalize_embeddings=False
)

# ----------------------------------------------------
# Save Embeddings
# ----------------------------------------------------

np.save(
    os.path.join(FEATURE_PATH, "q1_features.npy"),
    q1_embeddings
)

np.save(
    os.path.join(FEATURE_PATH, "q2_features.npy"),
    q2_embeddings
)

# ----------------------------------------------------
# Generate Similarity Features
# ----------------------------------------------------

similarity_features = []

for emb1, emb2 in zip(q1_embeddings, q2_embeddings):

    cosine = cosine_similarity(
        emb1.reshape(1, -1),
        emb2.reshape(1, -1)
    )[0][0]

    dot = np.dot(emb1, emb2)

    euclidean_distance = euclidean(emb1, emb2)

    manhattan_distance = cityblock(emb1, emb2)

    similarity_features.append([
        cosine,
        dot,
        euclidean_distance,
        manhattan_distance
    ])

similarity_features = pd.DataFrame(
    similarity_features,
    columns=[
        "cosine_similarity",
        "dot_product",
        "euclidean_distance",
        "manhattan_distance"
    ]
)

# ----------------------------------------------------
# Save Similarity Features
# ----------------------------------------------------

similarity_features.to_pickle(
    os.path.join(
        FEATURE_PATH,
        "similarity_features.pkl"
    )
)

# ----------------------------------------------------
# Save Model Information
# ----------------------------------------------------

with open(
    os.path.join(MODEL_PATH, "model_name.txt"),
    "w",
    encoding="utf-8"
) as f:
    f.write(MODEL_NAME)

print("Sentence Transformer features generated successfully.")