import numpy as np
from scipy.sparse import hstack, csr_matrix

from training.data_loader import (
    load_classical_features,
    load_bow_features,
    load_tfidf_features,
    load_word2vec_features,
    load_fasttext_features,
    load_sentence_transformer_features,
    load_similarity_features
)


def build_features(embedding_name, use_classical_features=True,use_similarity_features=False):

    if embedding_name == "bow":
        q1, q2 = load_bow_features()
        embedding_features = hstack([q1, q2])

    elif embedding_name == "tfidf":
        q1, q2 = load_tfidf_features()
        embedding_features = hstack([q1, q2])

    elif embedding_name == "word2vec":
        q1, q2 = load_word2vec_features()
        embedding_features = np.hstack([q1, q2])

    elif embedding_name == "fasttext":
        q1, q2 = load_fasttext_features()
        embedding_features = np.hstack([q1, q2])

    elif embedding_name == "sentence_transformer":
        q1,q2=load_sentence_transformer_features()
        embedding_features = np.hstack([q1,q2])
        if use_similarity_features:
            similarity = load_similarity_features()

            embedding_features = np.hstack([
                embedding_features,
                similarity.values
            ])

    else:
        raise ValueError("Invalid embedding selected.")

    if not use_classical_features:
        return embedding_features
    handcrafted = load_classical_features()

    if embedding_name in ["bow", "tfidf"]:
        handcrafted = csr_matrix(handcrafted.values)
        return hstack(
            [handcrafted, embedding_features]
        )
    handcrafted = handcrafted.values
    return np.hstack(
        [handcrafted, embedding_features]
    )