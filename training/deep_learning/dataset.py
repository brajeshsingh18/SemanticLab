import torch
from torch.utils.data import Dataset

class QuoraDataset(Dataset):

    def __init__(self,q1,q2,labels):
        self.q1=torch.LongTensor(q1)
        self.q2=torch.LongTensor(q2)
        self.labels=torch.FloatTensor(labels)

    def __len__(self):
        return len(self.labels)

    def __getitem__(self,idx):
        return (
            self.q1[idx],
            self.q2[idx],
            self.labels[idx]
        )