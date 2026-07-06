"""
Generate Word2Vec embeddings for Question 1 and Question 2.
"""

import os
import numpy as np
import pandas as pd
from gensim.models import Word2Vec

# ------------------------------------
# Paths
# ------------------------------------

DATA_PATH = "data/processed/train.csv"

FEATURE_PATH = "data/processed/word2vec"

MODEL_PATH = "saved_models/word2vec"

os.makedirs(FEATURE_PATH, exist_ok=True)
os.makedirs(MODEL_PATH, exist_ok=True)

# ------------------------------------
# Load Dataset
# ------------------------------------

df = pd.read_csv(DATA_PATH)

q1 = df["question1"].fillna("").astype(str)

q2 = df["question2"].fillna("").astype(str)

# ------------------------------------
# Tokenization
# ------------------------------------

q1_tokens = [sentence.split() for sentence in q1]

q2_tokens = [sentence.split() for sentence in q2]

corpus = q1_tokens + q2_tokens

# ------------------------------------
# Train Word2Vec
# ------------------------------------

word2vec = Word2Vec(
    sentences=corpus,
    vector_size=300,
    window=5,
    min_count=2,
    workers=4,
    sg=1
)

# ------------------------------------
# Save Model
# ------------------------------------

word2vec.save(
    os.path.join(
        MODEL_PATH,
        "word2vec.model"
    )
)

# ------------------------------------
# Function to create sentence embedding
# ------------------------------------

def sentence_embedding(tokens):

    vectors = []

    for word in tokens:

        if word in word2vec.wv:

            vectors.append(word2vec.wv[word])

    if len(vectors) == 0:

        return np.zeros(300)

    return np.mean(vectors, axis=0)

# ------------------------------------
# Generate Features
# ------------------------------------

q1_vectors = np.array(
    [sentence_embedding(tokens) for tokens in q1_tokens]
)

q2_vectors = np.array(
    [sentence_embedding(tokens) for tokens in q2_tokens]
)

# ------------------------------------
# Save Features
# ------------------------------------

np.save(
    os.path.join(
        FEATURE_PATH,
        "q1_features.npy"
    ),
    q1_vectors
)

np.save(
    os.path.join(
        FEATURE_PATH,
        "q2_features.npy"
    ),
    q2_vectors
)

print("Word2Vec embeddings generated successfully.")