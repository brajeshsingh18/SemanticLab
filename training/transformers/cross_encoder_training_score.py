import numpy as np
import pandas as pd
import os
import json
from sentence_transformers import CrossEncoder

MODEL_NAME="cross-encoder/quora-roberta-base"
BATCH_SIZE=64
SAVE_DIR="data/processed/cross_encoder"
os.makedirs(SAVE_DIR,exist_ok=True)
df=pd.read_csv("data/processed/train.csv")

q1=df["question1"].fillna("").tolist()
q2=df["question2"].fillna("").tolist()

pairs=[[a,b] for a,b in zip(q1,q2)]
print("Loading Cross Encoder...")
model=CrossEncoder(MODEL_NAME)
print("Predicting...")

scores=model.predict(pairs,batch_size=BATCH_SIZE,show_progress_bar=True)
scores=scores.astype(np.float32)
np.save(os.path.join(SAVE_DIR,"scores.npy"), scores)
config={
    "model_name":MODEL_NAME,
    "batch_size":BATCH_SIZE,
    "num_samples":len(scores)
}
with open(os.path.join(SAVE_DIR,"config.json"),"w") as f:
    json.dump(config,f,indent=4)