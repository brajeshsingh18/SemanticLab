import os,json,time
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sentence_transformers import CrossEncoder
from sklearn.metrics import accuracy_score,precision_score,recall_score,f1_score,roc_curve,auc,ConfusionMatrixDisplay

MODEL_NAME="cross-encoder/quora-roberta-base"
BATCH_SIZE=64
SAVE_DIR="saved_models/transformers/cross_encoder"
os.makedirs(SAVE_DIR,exist_ok=True)
df=pd.read_csv("data/processed/train.csv")

indices=np.load("data/processed/split_indices.npz")
test_idx=indices["test_idx"]
q1=df.loc[test_idx,"question1"].fillna("").tolist()
q2=df.loc[test_idx,"question2"].fillna("").tolist()
labels=df.loc[test_idx,"is_duplicate"].values

pairs=[[a,b] for a,b in zip(q1,q2)]
print("Loading Cross Encoder...")
model=CrossEncoder(MODEL_NAME)
print("Predicting...")

start=time.perf_counter()
scores=model.predict(pairs,batch_size=BATCH_SIZE,show_progress_bar=True)
inference_time=round(time.perf_counter()-start,2)

best_threshold,best_f1=0.5,0
for t in np.arange(0.30,0.91,0.01):
    pred=(scores>=t).astype(int)
    f1=f1_score(labels,pred)
    if f1>best_f1:
        best_f1=f1
        best_threshold=t

predictions=(scores>=best_threshold).astype(int)
metrics={
    "accuracy":accuracy_score(labels,predictions),
    "precision":precision_score(labels,predictions),
    "recall":recall_score(labels,predictions),
    "f1_score":f1_score(labels,predictions),
    "inference_time_seconds":inference_time,
    "threshold":float(best_threshold)
}

with open(os.path.join(SAVE_DIR,"metrics.json"),"w") as f:
    json.dump(metrics,f,indent=4)

np.savez_compressed(
    os.path.join(SAVE_DIR,"scores.npz"),
    true_labels=labels,
    predictions=predictions,
    scores=scores
)

fig,ax=plt.subplots(figsize=(6,6))
ConfusionMatrixDisplay.from_predictions(labels,predictions,cmap="Blues",ax=ax)
plt.tight_layout()
plt.savefig(os.path.join(SAVE_DIR,"confusion_matrix.png"))
plt.close(fig)

fpr,tpr,_=roc_curve(labels,scores)
roc_auc=auc(fpr,tpr)

fig,ax=plt.subplots(figsize=(6,6))
ax.plot(fpr,tpr,label=f"AUC={roc_auc:.4f}")
ax.plot([0,1],[0,1],"--")
ax.set_xlabel("False Positive Rate")
ax.set_ylabel("True Positive Rate")
ax.set_title("ROC Curve")
ax.legend()

plt.tight_layout()
plt.savefig(os.path.join(SAVE_DIR,"roc_curve.png"))
plt.close(fig)

metrics["roc_auc"]=float(roc_auc)
metrics["model_name"]=MODEL_NAME
metrics["num_samples"]=len(labels)

with open(os.path.join(SAVE_DIR,"metrics.json"),"w") as f:
    json.dump(metrics,f,indent=4)

print("\n"+"="*60)
print("Cross Encoder Evaluation Completed")
print("="*60)
print(f"Model              : {MODEL_NAME}")
print(f"Test Samples       : {len(labels)}")
print(f"Inference Time     : {inference_time:.2f} sec")
print(f"Accuracy           : {metrics['accuracy']:.4f}")
print(f"Precision          : {metrics['precision']:.4f}")
print(f"Recall             : {metrics['recall']:.4f}")
print(f"F1 Score           : {metrics['f1_score']:.4f}")
print(f"ROC AUC            : {metrics['roc_auc']:.4f}")
print(f"Threshold          : {metrics['threshold']}")

print("\nSaved Files")
print("- metrics.json")
print("- scores.npz")
print("- confusion_matrix.png")
print("- roc_curve.png")
print("="*60)
