import json
import pickle
import numpy as np
import pandas as pd

def load_sequences():
    q1=np.load("data/processed/sequence/q1_sequences.npy")
    q2=np.load("data/processed/sequence/q2_sequences.npy")
    return q1,q2

def load_labels():
    return pd.read_pickle("data/processed/labels.pkl").values

def load_split_indices():
    indices=np.load("data/processed/split_indices.npz")
    return (indices["train_idx"],indices["test_idx"])

def load_tokenizer():
    with open("data/processed/sequence/tokenizer.pkl","rb") as f:
        return pickle.load(f)

def load_config():
    with open("data/processed/sequence/config.json","r") as f:
        return json.load(f)

