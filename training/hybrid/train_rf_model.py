import pandas as pd
import numpy as np
from training.hybrid.hybrid_feature_builder import build_features
from training.data_loader import load_split_indices,load_labels
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score,precision_score,recall_score,f1_score
from training.preparing_training import save_model,save_metrics,save_confusion_matrix,save_roc_curve,save_scores,evaluate_model
import time
import os

X=build_features()
y=load_labels()

train_idx,test_idx=load_split_indices()
X_train=X[train_idx]
X_test=X[test_idx]
y_train=y[train_idx]
y_test=y[test_idx]
# print(X.dtype)
save_directory="saved_models/cross_encoder_hybrid_rf"
os.makedirs(save_directory,exist_ok=True)

model_path = os.path.join(save_directory,"rf.joblib")
metrics_path = os.path.join(save_directory,"metrics.json")
cm_path = os.path.join(save_directory,"confusion_matrix.png")
scores_path = os.path.join(save_directory,"scores.npz")
roc_path = os.path.join(save_directory,"roc_curve.png")

model=RandomForestClassifier(n_estimators=300,n_jobs=-1,random_state=42)
start_time=time.perf_counter()

model.fit(X_train,y_train)
training_time = round(time.perf_counter() - start_time,2)

metrics = evaluate_model(model,X_test,y_test)
metrics["training_time_seconds"] = training_time

save_model(model,model_path)
save_metrics(metrics,metrics_path)
save_confusion_matrix(model,X_test,y_test,cm_path)
save_roc_curve(model,X_test,y_test,roc_path)
save_scores(model,X_test,y_test,scores_path)

print("\nTraining Completed")
print(metrics)
print(f"Training Time : {training_time:.2f} sec")





