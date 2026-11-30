"""
LSTMOnlyDyn model for CIMPL
---------------------------------
This is the simplest model in the library: it only consumes dynamic features
(no static attributes). It integrates tightly with BaseModel + the dataloader system.

Typical usage:

    from QuestDL.model_container.lstm_onlydyn import LSTMOnlyDyn
    from QuestDL.processing.dataloaders import create_loaders

    train_loader, val_loader, test_loader = create_loaders(X_dyn, None, y)

    model = LSTMOnlyDyn({
        "n_dyn": X_dyn.shape[2],
        "hidden_size": 50,
        "num_layers": 1,
        "loss": "MSE",
        "learning_rate": 1e-3,
    })

    history = model.fit(train_loader, val_loader, n_epochs=100)
    preds = model.predict(test_loader)
"""

from __future__ import annotations

import torch
from torch import nn
from typing import Dict, Any

from QuestDL.model_container.base_model import BaseModel, init_lstm_forget_bias

# Optional NSE, KGE loss wrappers -------------------------------------------------
def nse_loss(pred, target):
    num = torch.sum((pred - target) ** 2)
    den = torch.sum((target - torch.mean(target)) ** 2) + 1e-6
    return num / den


def kge_loss(pred, target):
    r = torch.corrcoef(torch.stack([pred[:, 0], target[:, 0]]))[0, 1]
    alpha = pred.std() / (target.std() + 1e-6)
    beta = pred.mean() / (target.mean() + 1e-6)
    kge = 1 - torch.sqrt((r - 1) ** 2 + (alpha - 1) ** 2 + (beta - 1) ** 2)
    return 1 - kge

LOSS_TABLE = {
    "MSE": nn.MSELoss(),
    "NSE": nse_loss,
    "KGE": kge_loss,
}

class LSTMOnlyDyn(BaseModel):
    """Vanilla LSTM model using only dynamic time-series inputs."""

    def __init__(self, config: Dict[str, Any]):
        super().__init__(config)
        self.n_dyn = config.get("n_dyn")
        self.hidden_size = config.get("hidden_size", 64)
        self.num_layers = config.get("num_layers", 2)
        self.loss_name = config.get("loss", "MSE")

    def build_model(self) -> nn.Module:
        return LSTMBlock(self.n_dyn, self.hidden_size, self.num_layers,dropout=self.config.get("dropout", 0.2))

    def loss_fn(self, preds, targets):
        if self.loss_name == "MSE":
            return LOSS_TABLE["MSE"](preds, targets)
        elif self.loss_name in ["NSE", "KGE"]:
            return LOSS_TABLE[self.loss_name](preds, targets)
        else:
            raise ValueError(f"Unknown loss: {self.loss_name}")

    # Override: Only X_dyn is expected in batch
    def _unpack_batch(self, batch):
        X, y = batch
        
        # If input comes as (x_dyn, x_stat), ignore x_stat
        if isinstance(X, (list, tuple)):
            X = X[0]
        
        return X, y
    
    def enable_dropout(self):
        """
        Enable dropout during inference for MC Dropout.
        """
        for m in self.model.modules():
    
            # Explicit dropout layers
            if isinstance(m, nn.Dropout):
                m.train()
    
            # LSTM internal dropout
            if isinstance(m, nn.LSTM):
                m.train()


class LSTMBlock(nn.Module):
    """Standard LSTM producing a single output from last hidden state with dropout."""

    def __init__(self, n_input, hidden, layers, dropout=0.2, n_output=1):
        super().__init__()

        self.lstm = nn.LSTM(
            n_input,
            hidden,
            layers,
            batch_first=True,
            dropout=dropout if layers > 1 else 0.0  # PyTorch only applies dropout if layers > 1
        )
        init_lstm_forget_bias(self.lstm)

        self.dropout = nn.Dropout(p=dropout)   # 🔹 KEY ADDITION
        self.fc = nn.Linear(hidden, n_output)

        self.hidden = hidden
        self.layers = layers

    def forward(self, x):
        if isinstance(x, list):
            x = x[0]

        B = x.size(0)

        h0 = torch.zeros(self.layers, B, self.hidden, device=x.device)
        c0 = torch.zeros(self.layers, B, self.hidden, device=x.device)

        _, (h, _) = self.lstm(x, (h0, c0))

        out = h[-1]

        out = self.dropout(out)   # 🔹 CRITICAL for MC Dropout
        out = self.fc(out)

        return out

