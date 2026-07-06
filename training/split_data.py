import os
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

LABEL_PATH = "data/processed/labels.pkl"
SAVE_PATH = "data/processed"
os.makedirs(SAVE_PATH, exist_ok=True)

y = pd.read_pickle(LABEL_PATH).values
indices = np.arange(len(y))
train_idx, test_idx = train_test_split(indices,test_size=0.2,random_state=42,stratify=y)

np.savez_compressed(os.path.join(SAVE_PATH,"split_indices.npz"),
    train_idx=train_idx,test_idx=test_idx
)