import os
import pickle
import numpy as np
import pandas as pd
from tensorflow.keras.preprocessing.text import Tokenizer
from tensorflow.keras.preprocessing.sequence import pad_sequences
import json

MAX_WORDS = 50000
MAX_LENGTH = 40
SAVE_DIR = "data/processed/sequence"

os.makedirs(SAVE_DIR, exist_ok=True)
df = pd.read_csv("data/processed/train.csv")
q1 = df["question1"].fillna("").astype(str)
q2 = df["question2"].fillna("").astype(str)

tokenizer = Tokenizer(num_words=MAX_WORDS,oov_token="<UNK>")
tokenizer.fit_on_texts(list(q1) + list(q2))
q1_seq = tokenizer.texts_to_sequences(q1)
q2_seq = tokenizer.texts_to_sequences(q2)


q1_seq = pad_sequences(q1_seq,maxlen=MAX_LENGTH,padding="post",truncating="post")
q2_seq = pad_sequences(q2_seq,maxlen=MAX_LENGTH,padding="post",truncating="post")

np.save(os.path.join(SAVE_DIR, "q1_sequences.npy"),q1_seq)
np.save(os.path.join(SAVE_DIR, "q2_sequences.npy"),q2_seq)

with open(os.path.join(SAVE_DIR, "tokenizer.pkl"),"wb") as file:
    pickle.dump(tokenizer, file)

config = {
    "max_words": MAX_WORDS,
    "max_length": MAX_LENGTH,
    "vocabulary_size": min(MAX_WORDS,len(tokenizer.word_index) + 1),
    "padding": "post",
    "truncating": "post",
    "oov_token": "<UNK>"
}
with open(os.path.join(SAVE_DIR, "config.json"),"w") as file:
    json.dump(config,file,indent=4)

print("=" * 50)
print("Sequence Preparation Completed")
print("=" * 50)

print(f"Vocabulary Size : {config['vocabulary_size']}")
print(f"Maximum Length  : {MAX_LENGTH}")
print(f"Q1 Shape        : {q1_seq.shape}")
print(f"Q2 Shape        : {q2_seq.shape}")

print("\nSaved Files")

print("✓ q1_sequences.npy")
print("✓ q2_sequences.npy")
print("✓ tokenizer.pkl")
print("✓ config.json")

print("Sequences saved successfully.")