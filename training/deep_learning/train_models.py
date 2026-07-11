import os,time,torch
import torch.nn as nn
from torch.utils.data import DataLoader

from dataset import QuoraDataset
from data_loader import load_sequences,load_labels,load_split_indices,load_config
from models import BiLSTM,GRU,CNN
from trainer import train_epoch,evaluate,save_model,save_metrics,save_scores,save_confusion_matrix,save_roc_curve

DEVICE=torch.device("cuda" if torch.cuda.is_available() else "cpu")

EPOCHS=10
BATCH_SIZE=64
LEARNING_RATE=1e-3

def get_model(model_name,vocab_size):

    models={
        "bilstm":BiLSTM(vocab_size),
        "gru":GRU(vocab_size),
        "cnn":CNN(vocab_size)
    }

    return models[model_name]

def train_model(model_name):

    q1,q2=load_sequences()
    labels=load_labels()
    train_idx,test_idx=load_split_indices()
    config=load_config()

    train_loader=DataLoader(
        QuoraDataset(q1[train_idx],q2[train_idx],labels[train_idx]),
        batch_size=BATCH_SIZE,
        shuffle=True
    )

    test_loader=DataLoader(
        QuoraDataset(q1[test_idx],q2[test_idx],labels[test_idx]),
        batch_size=BATCH_SIZE,
        shuffle=False
    )

    model=get_model(model_name,config["vocabulary_size"]).to(DEVICE)

    criterion=nn.BCELoss()
    optimizer=torch.optim.Adam(model.parameters(),lr=LEARNING_RATE)

    save_dir=os.path.join("saved_models","deep_learning",model_name)
    os.makedirs(save_dir,exist_ok=True)

    model_path=os.path.join(save_dir,f"{model_name}.pth")
    metrics_path=os.path.join(save_dir,f"{model_name}_metrics.json")

    if os.path.exists(model_path) and os.path.exists(metrics_path):
        print(f"{model_name} already exists. Skipping...")
        return

    start=time.perf_counter()

    for epoch in range(EPOCHS):

        train_loss,epoch_time=train_epoch(model,train_loader,criterion,optimizer,DEVICE)
        print(f"Epoch {epoch+1}/{EPOCHS}  Loss:{train_loss:.4f}  Time:{epoch_time}")

    training_time=round(time.perf_counter()-start,2)

    metrics,labels,predictions,probabilities=evaluate(model,test_loader,criterion,DEVICE)
    metrics["training_time_seconds"]=training_time

    save_model(model,model_path)
    save_metrics(metrics,metrics_path)
    save_scores(labels,predictions,probabilities,os.path.join(save_dir,f"{model_name}_scores.npz"))
    save_confusion_matrix(labels,predictions,os.path.join(save_dir,f"{model_name}_confusion_matrix.png"))
    save_roc_curve(labels,probabilities,os.path.join(save_dir,f"{model_name}_roc_curve.png"))

    print(metrics)

if __name__=="__main__":

    for model in ["bilstm","gru","cnn"]:
        train_model(model)