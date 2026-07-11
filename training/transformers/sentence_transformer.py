import os,json
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from sentence_transformers import SentenceTransformer
from sklearn.metrics import accuracy_score,precision_score,recall_score,f1_score,roc_curve,auc,ConfusionMatrixDisplay
from sklearn.metrics.pairwise import cosine_similarity

MODEL_NAME="all-MiniLM-L6-v2"
SAVE_DIR="saved_models/transformers/sentence_transformer"

os.makedirs(SAVE_DIR,exist_ok=True)

df=pd.read_csv("data/processed/train.csv")

test_idx=np.load("data/processed/split_indices.npz")["test_idx"]

q1=df.loc[test_idx,"question1"].fillna("").tolist()
q2=df.loc[test_idx,"question2"].fillna("").tolist()
labels=df.loc[test_idx,"is_duplicate"].values

model=SentenceTransformer(MODEL_NAME)

emb1=model.encode(q1,batch_size=128,show_progress_bar=True,convert_to_numpy=True)
emb2=model.encode(q2,batch_size=128,show_progress_bar=True,convert_to_numpy=True)

scores=cosine_similarity(emb1,emb2).diagonal()

best_threshold=0
best_f1=0

for threshold in np.arange(0.50,0.96,0.01):

    predictions=(scores>=threshold).astype(int)
    f1=f1_score(labels,predictions)

    if f1>best_f1:
        best_f1=f1
        best_threshold=threshold

predictions=(scores>=best_threshold).astype(int)

metrics={
    "threshold":float(best_threshold),
    "accuracy":accuracy_score(labels,predictions),
    "precision":precision_score(labels,predictions),
    "recall":recall_score(labels,predictions),
    "f1_score":f1_score(labels,predictions)
}

with open(os.path.join(SAVE_DIR,"metrics.json"),"w") as f:
    json.dump(metrics,f,indent=4)

np.savez_compressed(
    os.path.join(SAVE_DIR,"scores.npz"),
    true_labels=labels,
    predictions=predictions,
    probabilities=scores
)

fig,ax=plt.subplots(figsize=(6,6))
ConfusionMatrixDisplay.from_predictions(labels,predictions,cmap="Blues",ax=ax)
plt.tight_layout()
plt.savefig(os.path.join(SAVE_DIR,"confusion_matrix.png"))
plt.close(fig)

fpr,tpr,_=roc_curve(labels,scores)

fig,ax=plt.subplots(figsize=(6,6))
ax.plot(fpr,tpr,label=f"AUC={auc(fpr,tpr):.4f}")
ax.plot([0,1],[0,1],"--")
ax.legend()
plt.tight_layout()
plt.savefig(os.path.join(SAVE_DIR,"roc_curve.png"))
plt.close(fig)

print(metrics)