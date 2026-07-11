import os
import json
import torch
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, roc_curve, auc, ConfusionMatrixDisplay
import time

def train_epoch(model,loader,criterion,optimizer,device):
    start=time.perf_counter()
    model.train()
    loss=0
    for q1,q2,y in loader:
        q1,q2=q1.to(device),q2.to(device)
        y=y.float().unsqueeze(1).to(device)
        optimizer.zero_grad()
        output=model(q1,q2)
        batch_loss=criterion(output,y)
        batch_loss.backward()
        optimizer.step()
        loss+=batch_loss.item()
    epoch_time=round(time.perf_counter()-start,2)
    return loss/len(loader),epoch_time


def evaluate(model,loader,criterion,device):
    model.eval()
    loss=0
    labels=[]
    predictions=[]
    probabilities=[]
    with torch.no_grad():
        for q1,q2,y in loader:
            q1,q2=q1.to(device),q2.to(device)
            y=y.float().unsqueeze(1).to(device)
            output=model(q1,q2)
            loss+=criterion(output,y).item()
            prob=output.squeeze().cpu().numpy()
            pred=(prob>=0.5).astype(int)

            labels.extend(y.squeeze().cpu().numpy())
            predictions.extend(pred)
            probabilities.extend(prob)

    metrics={
        "loss":loss/len(loader),
        "accuracy":accuracy_score(labels,predictions),
        "precision":precision_score(labels,predictions,zero_division=0),
        "recall":recall_score(labels,predictions,zero_division=0),
        "f1_score":f1_score(labels,predictions,zero_division=0)
    }

    return metrics,np.array(labels),np.array(predictions),np.array(probabilities)


def save_model(model,path):

    os.makedirs(os.path.dirname(path),exist_ok=True)
    torch.save(model.state_dict(),path)


def save_metrics(metrics,path):

    with open(path,"w") as f:
        json.dump(metrics,f,indent=4)


def save_scores(labels,predictions,probabilities,path):

    np.savez_compressed(
        path,
        true_labels=labels,
        predictions=predictions,
        probabilities=probabilities
    )


def save_confusion_matrix(labels,predictions,path):

    fig,ax=plt.subplots(figsize=(6,6))
    ConfusionMatrixDisplay.from_predictions(labels,predictions,cmap="Blues",ax=ax)
    plt.tight_layout()
    plt.savefig(path)
    plt.close(fig)


def save_roc_curve(labels,probabilities,path):

    fpr,tpr,_=roc_curve(labels,probabilities)

    fig,ax=plt.subplots(figsize=(6,6))
    ax.plot(fpr,tpr,label=f"AUC = {auc(fpr,tpr):.4f}")
    ax.plot([0,1],[0,1],"--")
    ax.set_xlabel("False Positive Rate")
    ax.set_ylabel("True Positive Rate")
    ax.set_title("ROC Curve")
    ax.legend()

    plt.tight_layout()
    plt.savefig(path)
    plt.close(fig)