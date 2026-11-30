import torch
    
class QuestDLDataset(torch.utils.data.Dataset):
    def __init__(self, X_dyn, X_stat, y):
        self.X_dyn = torch.tensor(X_dyn, dtype=torch.float32)
        self.y = torch.tensor(y, dtype=torch.float32)

        self.X_stat = (
            torch.tensor(X_stat, dtype=torch.float32)
            if X_stat is not None else None
        )

    def __len__(self):
        return len(self.X_dyn)

    def __getitem__(self, idx):
        if self.X_stat is not None:
            return (self.X_dyn[idx], self.X_stat[idx]), self.y[idx]
        return self.X_dyn[idx], self.y[idx]