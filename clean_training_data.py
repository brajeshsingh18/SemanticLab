import pandas as pd
import numpy as np
from preprocessing.cleaning import preprocess

df=pd.read_csv('data/train.csv')
df.dropna(inplace=True)

from tqdm import tqdm
from feature_engineering.classic_features import common_words, total_words, fetch_token_features, fetch_length_features, fetch_fuzzy_features



tqdm.pandas()

def create_handcrafted_features(q1, q2):
    q1 = preprocess(q1)
    q2 = preprocess(q2)

    features = []

    features.append(len(q1))
    features.append(len(q2))

    features.append(len(q1.split()))
    features.append(len(q2.split()))

    cw = common_words(q1, q2)
    tw = total_words(q1, q2)

    features.append(cw)
    features.append(tw)

    features.append(round(cw / tw, 2) if tw else 0)

    features.extend(fetch_token_features(q1, q2))

    features.extend(fetch_length_features(q1, q2))

    features.extend(fetch_fuzzy_features(q1, q2))

    return features


handcrafted_features = np.array([
    create_handcrafted_features(q1, q2)
    for q1, q2 in tqdm(
        zip(df["question1"], df["question2"]),
        total=len(df)
    )
])

q1_processed = df["question1"].progress_apply(preprocess)

q2_processed = df["question2"].progress_apply(preprocess)

import os

# Replace original questions with preprocessed questions
df["question1"] = q1_processed
df["question2"] = q2_processed

# Names of the handcrafted feature columns
feature_columns = [
    "q1_len",
    "q2_len",
    "q1_num_words",
    "q2_num_words",
    "common_words",
    "total_words",
    "common_word_ratio",

    "cwc_min",
    "cwc_max",
    "csc_min",
    "csc_max",
    "ctc_min",
    "ctc_max",
    "last_word_eq",
    "first_word_eq",

    "abs_len_diff",
    "mean_len",

    "fuzz_ratio",
    "fuzz_partial_ratio",
    "token_sort_ratio",
    "token_set_ratio",
    "longest_substr_ratio"
]

# Convert handcrafted features to DataFrame
features_df = pd.DataFrame(
    handcrafted_features,
    columns=feature_columns,
    index=df.index
)

# Concatenate original dataframe and handcrafted features
processed_df = pd.concat(
    [df, features_df],
    axis=1
)

# Create output directory
os.makedirs("data/processed", exist_ok=True)

# Save processed dataframe
processed_df.to_csv(
    "data/processed/train.csv",
    index=False
)

print("=" * 60)
print("Processed dataset saved successfully!")
print(f"Shape : {processed_df.shape}")
print(f"Saved : data/processed/train.csv")
print("=" * 60)








