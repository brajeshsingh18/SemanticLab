from sklearn.linear_model import LogisticRegression
from sklearn.svm import LinearSVC
from xgboost import XGBClassifier
from sklearn.naive_bayes import MultinomialNB
from sklearn.ensemble import RandomForestClassifier
from catboost import CatBoostClassifier
from lightgbm import LGBMClassifier

embeddings=["bow","tfidf","word2vec","fasttext","sentence transformer"]

from sklearn.model_selection import train_test_split

from training.data_loader import load_labels,load_split_indices
from training.feature_builder import build_features
from training.preparing_training import train_models

train_idx, test_idx = load_split_indices()

def train_pipeline(embedding_name,use_classical_features,use_similarity_features=False):
    X = build_features(
        embedding_name=embedding_name,
        use_classical_features=use_classical_features,
        use_similarity_features=use_similarity_features
    )   
    y = load_labels()
    x_train, x_test = X[train_idx], X[test_idx]
    y_train, y_test = y[train_idx], y[test_idx]
  
    feature_folder = ("with_features" if use_classical_features else "without_features")
    if not use_similarity_features:
        save_directory = (f"saved_models/"f"{embedding_name}/"f"{feature_folder}")

    else:
        save_directory = (f"saved_models/"f"{embedding_name}/"f"{feature_folder}/"f"with_similarity_features")
        
    train_models(x_train,x_test,y_train,y_test,save_directory,use_naive_bayes=embedding_name in ["bow", "tfidf"],use_similarity_features=use_similarity_features)

