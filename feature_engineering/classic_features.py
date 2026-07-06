"""
feature_engineering.py

Feature extraction utilities for the Quora Question Pair
Similarity project.
"""

import numpy as np
import distance
from joblib import load
from fuzzywuzzy import fuzz
from nltk.corpus import stopwords

from preprocessing.cleaning import preprocess
from embeddings.bow import get_bow_embedding

# ------------------------------------------------------------------
# Load CountVectorizer only once
# ------------------------------------------------------------------



STOP_WORDS = set(stopwords.words("english"))
SAFE_DIV = 1e-4


# ------------------------------------------------------------------
# Basic Features
# ------------------------------------------------------------------

def common_words(q1: str, q2: str) -> int:
    """
    Returns the number of common unique words.
    """

    w1 = set(q1.split())
    w2 = set(q2.split())

    return len(w1 & w2)


def total_words(q1: str, q2: str) -> int:
    """
    Returns total unique words.
    """

    w1 = set(q1.split())
    w2 = set(q2.split())

    return len(w1) + len(w2)


# ------------------------------------------------------------------
# Token Features
# ------------------------------------------------------------------

def fetch_token_features(q1: str, q2: str):

    token_features = [0.0] * 8

    q1_tokens = q1.split()
    q2_tokens = q2.split()

    if len(q1_tokens) == 0 or len(q2_tokens) == 0:
        return token_features

    q1_words = {
        word for word in q1_tokens
        if word not in STOP_WORDS
    }

    q2_words = {
        word for word in q2_tokens
        if word not in STOP_WORDS
    }

    q1_stops = {
        word for word in q1_tokens
        if word in STOP_WORDS
    }

    q2_stops = {
        word for word in q2_tokens
        if word in STOP_WORDS
    }

    common_word_count = len(q1_words & q2_words)
    common_stop_count = len(q1_stops & q2_stops)
    common_token_count = len(set(q1_tokens) & set(q2_tokens))

    token_features[0] = common_word_count / (
        min(len(q1_words), len(q2_words)) + SAFE_DIV
    )

    token_features[1] = common_word_count / (
        max(len(q1_words), len(q2_words)) + SAFE_DIV
    )

    token_features[2] = common_stop_count / (
        min(len(q1_stops), len(q2_stops)) + SAFE_DIV
    )

    token_features[3] = common_stop_count / (
        max(len(q1_stops), len(q2_stops)) + SAFE_DIV
    )

    token_features[4] = common_token_count / (
        min(len(q1_tokens), len(q2_tokens)) + SAFE_DIV
    )

    token_features[5] = common_token_count / (
        max(len(q1_tokens), len(q2_tokens)) + SAFE_DIV
    )

    token_features[6] = int(
        q1_tokens[-1] == q2_tokens[-1]
    )

    token_features[7] = int(
        q1_tokens[0] == q2_tokens[0]
    )

    return token_features


# ------------------------------------------------------------------
# Length Features
# ------------------------------------------------------------------

def fetch_length_features(q1: str, q2: str):

    length_features = [0.0] * 3

    q1_tokens = q1.split()
    q2_tokens = q2.split()

    if len(q1_tokens) == 0 or len(q2_tokens) == 0:
        return length_features

    length_features[0] = abs(
        len(q1_tokens) - len(q2_tokens)
    )

    length_features[1] = (
        len(q1_tokens) + len(q2_tokens)
    ) / 2

    longest = list(distance.lcsubstrings(q1, q2))

    longest = list(distance.lcsubstrings(q1, q2))

    if longest:
        length_features[2] = len(longest[0]) / (
        min(len(q1), len(q2)) + 1
        )
    else:
        length_features[2] = 0

    return length_features


# ------------------------------------------------------------------
# Fuzzy Features
# ------------------------------------------------------------------

def fetch_fuzzy_features(q1: str, q2: str):

    return [
        fuzz.QRatio(q1, q2),
        fuzz.partial_ratio(q1, q2),
        fuzz.token_sort_ratio(q1, q2),
        fuzz.token_set_ratio(q1, q2),
    ]


# ------------------------------------------------------------------
# Feature Vector Creator
# ------------------------------------------------------------------

def create_query_vector(question1: str, question2: str):

    q1 = preprocess(question1)
    q2 = preprocess(question2)

    features = []

    # Length Features

    features.append(len(q1))
    features.append(len(q2))

    features.append(len(q1.split()))
    features.append(len(q2.split()))

    cw = common_words(q1, q2)
    tw = total_words(q1, q2)

    features.append(cw)
    features.append(tw)

    features.append(
        round(cw / tw, 2) if tw else 0
    )

    # Token Features

    features.extend(
        fetch_token_features(q1, q2)
    )

    # Length Features

    features.extend(
        fetch_length_features(q1, q2)
    )

    # Fuzzy Features

    features.extend(
        fetch_fuzzy_features(q1, q2)
    )

    # CountVectorizer Features

    q1_bow = get_bow_embedding(q1)
    q2_bow = get_bow_embedding(q2)

    final_vector = np.hstack(
        (
            np.array(features).reshape(1, 22),
            q1_bow,
            q2_bow,
        )
    )

    return final_vector