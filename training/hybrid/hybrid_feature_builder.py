import numpy as np
from scipy.sparse import hstack, csr_matrix
from training.data_loader import (
    load_classical_features,
    load_sentence_transformer_features,
    load_similarity_features,
    load_cross_encoder_scores
)

def build_features():
    q1,q2=load_sentence_transformer_features()
    embedding_features = np.hstack([q1,q2])
    similarity = load_similarity_features()
    embedding_features = np.hstack([embedding_features,similarity.values])
    handcrafted = load_classical_features().values
    embedding_features=np.hstack([handcrafted, embedding_features])
    cross_encoder_scores=load_cross_encoder_scores().reshape(-1,1)
    embedding_features=np.hstack([cross_encoder_scores,embedding_features])
    return embedding_features

