import torch
from torch.utils.data import Dataset


class MyDataset(Dataset):
    def __init__(self,X,y):
        self.X = torch.tensor(X.values, dtype = torch.float32)
        self.y = torch.tensor(y.values, dtype = torch.long)

    def __len__(self):
        return len(self.y)

    def __getitem__(self, indx):
        return self.X[indx], self.y[indx]
