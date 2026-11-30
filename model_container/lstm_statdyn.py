"""
LSTMStatDyn model for CIMPL: handles dynamic features (time series)
and static features (catchment attributes).

This class subclasses BaseModel and provides:
  - build_model(): an LSTM that ingests combined dyn+stat features
  - automatic concatenation of (x_dyn, x_stat) in _unpack_batch()
  - customizable hidden size, layers, learning_rate, loss_fn

    
"""

from __future__ import annotations

import torch
from torch import nn
from typing import Dict, Any

from QuestDL.model_container.base_model import BaseModel, init_lstm_forget_bias
from QuestDL.processing.obj_funcs import NSE_obj,KGE_obj


LOSS_TABLE = {
    "MSE": nn.MSELoss(),
    "NSE": NSE_obj,
    "KGE": KGE_obj,
}


class LSTMStatDyn(BaseModel):
    """
    LSTM model for streamflow prediction using both dynamic and static inputs.

    This model concatenates dynamic time-series features with static
    catchment attributes before passing them through an LSTM network.
    Static features are repeated across the temporal dimension so that
    they align with sequence inputs.

    The architecture consists of:
        - An LSTM block processing combined inputs
        - A fully connected layer producing a single output

    Parameters
    ----------
    config : dict
        Configuration dictionary containing:
            - n_dyn : int
                Number of dynamic features.
            - n_stat : int, optional
                Number of static features (default=0).
            - hidden_size : int, optional
                Number of LSTM hidden units (default=64).
            - num_layers : int, optional
                Number of stacked LSTM layers (default=1).
            - loss : str, optional
                Loss function name ("MSE", "NSE", or "KGE").

    Expected Input Format
    ---------------------
    X : either
        - Tensor [B, T, n_dyn + n_stat], or
        - Tuple (x_dyn, x_stat)
            x_dyn  : [B, T, n_dyn]
            x_stat : [B, n_stat]

    Output
    ------
    Tensor of shape [B, 1] representing predicted streamflow.
    """


    def __init__(self, config: Dict[str, Any]):
        super().__init__(config)
        self.n_dyn = config.get("n_dyn")
        self.n_stat = config.get("n_stat", 0)
        self.hidden_size = config.get("hidden_size", 64)
        self.num_layers = config.get("num_layers", 1)
        self.loss_name = config.get("loss", "MSE")
        self.dropout = config.get("dropout", 0.2)

    def build_model(self) -> nn.Module:
        n_input = self.n_dyn + self.n_stat
        model = nn.Sequential(
            LSTMBlock(n_input, self.hidden_size, self.num_layers, self.dropout),
            nn.Linear(self.hidden_size, 1)
        )
        return model

    def loss_fn(self, preds, targets):
        if self.loss_name == "MSE":
            return LOSS_TABLE["MSE"](preds, targets)
        elif self.loss_name in ["NSE", "KGE"]:
            return LOSS_TABLE[self.loss_name](preds, targets)
        else:
            raise ValueError(f"Unknown loss: {self.loss_name}")

            
    
    def _unpack_batch(self, batch):
        X, y = batch
    
        if isinstance(X, (list, tuple)) and len(X) == 2:
            x_dyn, x_stat = X
    
            B, T, _ = x_dyn.shape
    
            # Step 1: ensure x_stat has time dimension
            if x_stat.dim() == 2:   # (B, F)
                x_stat = x_stat.unsqueeze(1)  # → (B, 1, F)
    
            # Step 2: repeat across time
            x_stat_rep = x_stat.repeat(1, T, 1)  # (B, T, F)
    
            # Step 3: concatenate
            X = torch.cat([x_dyn, x_stat_rep], dim=-1)
    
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

    def __init__(self, n_input, hidden, layers, dropout):
        super().__init__()

        self.lstm = nn.LSTM(
            input_size=n_input,
            hidden_size=hidden,
            num_layers=layers,
            batch_first=True,

            # LSTM dropout only works for layers > 1
            dropout=dropout if layers > 1 else 0.0
        )
        init_lstm_forget_bias(self.lstm)

        # EXPLICIT DROPOUT LAYER
        self.dropout_layer = nn.Dropout(dropout)

        self.hidden = hidden
        self.layers = layers

    def forward(self, x):

        B = x.size(0)

        h0 = torch.zeros(
            self.layers,
            B,
            self.hidden,
            device=x.device
        )

        c0 = torch.zeros(
            self.layers,
            B,
            self.hidden,
            device=x.device
        )

        _, (h, _) = self.lstm(x, (h0, c0))

        # Last hidden state
        x = h[-1]

        # APPLY DROPOUT
        x = self.dropout_layer(x)

        return x
    


        
    


