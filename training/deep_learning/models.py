import torch
import torch.nn as nn

class BiLSTM(nn.Module):

    def __init__(self,vocab_size,embed_dim=300,hidden_dim=128,dropout=0.3):
        super().__init__()

        self.embedding=nn.Embedding(vocab_size,embed_dim)

        self.encoder=nn.LSTM(
            embed_dim,
            hidden_dim,
            batch_first=True,
            bidirectional=True
        )

        self.classifier=nn.Sequential(
            nn.Linear(hidden_dim*8,256),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(256,64),
            nn.ReLU(),
            nn.Dropout(0.2),
            nn.Linear(64,1),
            nn.Sigmoid()
        )

    def encode(self,x):
        x=self.embedding(x)
        _,(h,_)=self.encoder(x)
        return torch.cat((h[0],h[1]),dim=1)

    def forward(self,q1,q2):

        h1=self.encode(q1)
        h2=self.encode(q2)

        diff=torch.abs(h1-h2)
        mul=h1*h2

        x=torch.cat([h1,h2,diff,mul],dim=1)

        return self.classifier(x)

#******************************************************************************#

class GRU(nn.Module):

    def __init__(self,vocab_size,embed_dim=300,hidden_dim=128,dropout=0.3):
        super().__init__()

        self.embedding=nn.Embedding(vocab_size,embed_dim)

        self.encoder=nn.GRU(
            embed_dim,
            hidden_dim,
            batch_first=True,
            bidirectional=True
        )

        self.classifier=nn.Sequential(
            nn.Linear(hidden_dim*8,256),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(256,64),
            nn.ReLU(),
            nn.Dropout(0.2),
            nn.Linear(64,1),
            nn.Sigmoid()
        )

    def encode(self,x):
        x=self.embedding(x)
        _,h=self.encoder(x)
        return torch.cat((h[0],h[1]),dim=1)

    def forward(self,q1,q2):

        h1=self.encode(q1)
        h2=self.encode(q2)

        diff=torch.abs(h1-h2)
        mul=h1*h2

        x=torch.cat([h1,h2,diff,mul],dim=1)

        return self.classifier(x)


#******************************************************************************#



class CNN(nn.Module):

    def __init__(self,vocab_size,embed_dim=300,dropout=0.3):
        super().__init__()

        self.embedding=nn.Embedding(vocab_size,embed_dim)

        self.encoder=nn.Sequential(
            nn.Conv1d(embed_dim,256,5,padding=2),
            nn.ReLU(),
            nn.AdaptiveMaxPool1d(1)
        )

        self.classifier=nn.Sequential(
            nn.Linear(256*4,256),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(256,64),
            nn.ReLU(),
            nn.Dropout(0.2),
            nn.Linear(64,1),
            nn.Sigmoid()
        )

    def encode(self,x):

        x=self.embedding(x)
        x=x.permute(0,2,1)
        x=self.encoder(x)

        return x.squeeze(-1)

    def forward(self,q1,q2):

        h1=self.encode(q1)
        h2=self.encode(q2)

        diff=torch.abs(h1-h2)
        mul=h1*h2

        x=torch.cat([h1,h2,diff,mul],dim=1)

        return self.classifier(x)