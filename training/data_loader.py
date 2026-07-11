import pandas as pd
from scipy.sparse import load_npz
import numpy as np

def load_labels():
    return pd.read_pickle("data/processed/labels.pkl").values

def load_classical_features():
    return pd.read_pickle("data/processed/classical_features.pkl")

def load_bow_features():
    q1 = load_npz("data/processed/bow/q1_features.npz")
    q2 = load_npz("data/processed/bow/q2_features.npz")
    return q1, q2

def load_tfidf_features():
    q1 = load_npz("data/processed/tfidf/q1_features.npz")
    q2 = load_npz("data/processed/tfidf/q2_features.npz")
    return q1, q2

def load_word2vec_features():
    q1 = np.load("data/processed/word2vec/q1_features.npy")
    q2 = np.load("data/processed/word2vec/q2_features.npy")
    return q1, q2

def load_fasttext_features():
    q1 = np.load("data/processed/fasttext/q1_features.npy")
    q2 = np.load("data/processed/fasttext/q2_features.npy")
    return q1, q2

def load_sentence_transformer_features():
    q1 = np.load("data/processed/sentence_transformer/q1_features.npy")
    q2 = np.load("data/processed/sentence_transformer/q2_features.npy")
    return q1, q2

def load_similarity_features():
    return pd.read_pickle(
        "data/processed/sentence_transformer/similarity_features.pkl"
    )

def load_split_indices():
    split = np.load("data/processed/split_indices.npz")
    return (split["train_idx"],split["test_idx"])

def load_cross_encoder_scores():
    return np.load("data/processed/cross_encoder/scores.npy")