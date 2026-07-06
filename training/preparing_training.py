import os
import json
import time
from joblib import dump
import numpy as np
from sklearn.metrics import (accuracy_score,precision_score,recall_score,f1_score)
from sklearn.linear_model import LogisticRegression
from sklearn.svm import LinearSVC
from sklearn.naive_bayes import MultinomialNB
from sklearn.ensemble import RandomForestClassifier
from xgboost import XGBClassifier
from lightgbm import LGBMClassifier
from catboost import CatBoostClassifier
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from sklearn.metrics import (
    RocCurveDisplay,
    ConfusionMatrixDisplay
)

def get_models(use_naive_bayes=True):

    models = {

        "logistic_regression": LogisticRegression(
            max_iter=1000,
            random_state=42,
            n_jobs=-1
        ),

        "linear_svm": LinearSVC(
            random_state=42,
            max_iter=2000
        ),

        "random_forest": RandomForestClassifier(
            n_estimators=300,
            random_state=42,
            n_jobs=-1
        ),

        "xgboost": XGBClassifier(
            n_estimators=300,
            learning_rate=0.1,
            max_depth=6,
            random_state=42,
            eval_metric="logloss",
            tree_method="hist",
            n_jobs=-1
        ),

        "lightgbm": LGBMClassifier(
            n_estimators=300,
            learning_rate=0.1,
            random_state=42,
            n_jobs=-1
        ),

        "catboost": CatBoostClassifier(
            iterations=300,
            learning_rate=0.1,
            verbose=False,
            random_seed=42
        )
    }
    if use_naive_bayes:
        models["naive_bayes"] = MultinomialNB()
    return models

def evaluate_model(model, X_test, y_test):
    predictions = model.predict(X_test)
    return {
        "accuracy": accuracy_score(y_test,predictions),
        "precision": precision_score(y_test,predictions,zero_division=0),
        "recall": recall_score(y_test,predictions,zero_division=0),
        "f1_score": f1_score(y_test,predictions,zero_division=0)
    }

def save_model(model, path):

    os.makedirs(
        os.path.dirname(path),
        exist_ok=True
    )
    dump(model, path)

def save_metrics(metrics, path):
    with open(path, "w") as file:
        json.dump(metrics,file,indent=4)

def save_confusion_matrix(model,X_test,y_test,save_path):
    fig, ax = plt.subplots(figsize=(6,6))
    ConfusionMatrixDisplay.from_estimator(model,X_test,y_test,cmap="Blues",ax=ax)
    plt.tight_layout()
    plt.savefig(save_path)
    plt.close(fig)

def save_roc_curve(model,X_test,y_test,save_path):
    if not (hasattr(model, "predict_proba")or hasattr(model, "decision_function")):
        return
    fig, ax = plt.subplots(figsize=(6,6))
    RocCurveDisplay.from_estimator(model,X_test,y_test,ax=ax)
    plt.tight_layout()
    plt.savefig(save_path) 
    plt.close(fig)

def save_scores(model, X_test, y_test, save_path):
    scores = {}
    scores["predictions"] = model.predict(X_test)

    if hasattr(model, "predict_proba"):
        scores["probabilities"] = model.predict_proba(X_test)

    elif hasattr(model, "decision_function"):
        scores["decision_scores"] = model.decision_function(X_test)

    scores["true_labels"] = y_test
    np.savez_compressed(
        save_path,
        **scores
    )


def train_models(X_train,X_test,y_train,y_test,save_directory,use_naive_bayes=True,use_similarity_features=False):

    models = get_models(use_naive_bayes)
    results = {}

    for model_name, model in models.items():

        try:
            model_path = os.path.join(save_directory,f"{model_name}.joblib")
            metrics_path = os.path.join(save_directory,f"{model_name}_metrics.json")
            cm_path = os.path.join(save_directory,f"{model_name}_confusion_matrix.png")
            scores_path = os.path.join(save_directory,f"{model_name}_scores.npz")
            roc_path = os.path.join(save_directory,f"{model_name}_roc_curve.png")
            if not use_similarity_features:
                if os.path.exists(model_path) and os.path.exists(metrics_path) and os.path.exists(cm_path) and os.path.exists(scores_path) and os.path.exists(roc_path):
                    print(f"{model_name} already exists. Skipping...")
                    continue

            print(f"\nTraining {model_name}...")
            start_time = time.perf_counter()
            if model_name == "lightgbm":
                X_train_model = X_train.astype(np.float32)
                X_test_model = X_test.astype(np.float32)
            else:
                X_train_model = X_train
                X_test_model = X_test

            model.fit(X_train_model, y_train)
            training_time = round(time.perf_counter() - start_time,2)
            metrics = evaluate_model(model,X_test_model,y_test)
            metrics["training_time_seconds"] = training_time
            save_model(model,model_path)
            save_metrics(metrics,metrics_path)
            save_confusion_matrix(model,X_test_model,y_test,cm_path)
            save_roc_curve(model,X_test_model,y_test,roc_path)
            save_scores(model,X_test_model,y_test,scores_path)

            results[model_name] = metrics
            print(metrics)
        
        except Exception as e:
            print(f"\n{model_name} failed.")
            print(e)

    return results