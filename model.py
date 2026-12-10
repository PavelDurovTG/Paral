import torch
import torch.nn as nn

class MLP(nn.Module):
    def __init__(self,in_dim, num_classes):
        super().__init__()

        self.sec = nn.Sequential(
            nn.Linear(in_dim, 64),
            nn.BatchNorm1d(64),
            nn.ReLU(),
            nn.Linear(64, 32),
            nn.BatchNorm1d(32),
            nn.ReLU(),
            nn.Dropout(0.15),
            nn.Linear(32,16),
            nn.ReLU(),
            nn.Linear(16,num_classes)
        )

    def forward(self, X):
        return self.sec(X)
