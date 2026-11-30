import torch
import torch.nn as nn
import numpy as np
from typing import Any, Dict, Optional

from QuestDL.model_container.base_model import BaseModel


# ------------------ Positional Encoding ------------------
class PositionalEncoding(nn.Module):
    """
    Sinusoidal positional encoding for Transformer models.

    Adds deterministic positional information to the input sequence,
    allowing the Transformer to model temporal order.

    Parameters
    ----------
    d_model : int
        Embedding dimension of the model.
    max_len : int, optional
        Maximum supported sequence length (default=5000).

    Input
    -----
    x : torch.Tensor
        Shape [B, T, d_model]

    Output
    ------
    torch.Tensor
        Positionally encoded tensor of shape [B, T, d_model]
    """

    def __init__(self, d_model, max_len=5000):
        super().__init__()
        pe = torch.zeros(max_len, d_model)
        position = torch.arange(0, max_len).unsqueeze(1).float()
        div = torch.exp(torch.arange(0, d_model, 2).float() * (-np.log(10000.0) / d_model))

        pe[:, 0::2] = torch.sin(position * div)
        pe[:, 1::2] = torch.cos(position * div)

        pe = pe.unsqueeze(0)     # [1, max_len, d_model]
        self.register_buffer("pe", pe)

    def forward(self, x):
        return x + self.pe[:, :x.size(1)]

# Core Transformer Module
class TransformerCell(nn.Module):
    """
    Transformer encoder model with static feature fusion.

    Architecture:
        1. Dynamic inputs are projected into model dimension (d_model).
        2. Sinusoidal positional encoding is added.
        3. Multi-head self-attention encoder layers process the sequence.
        4. Mean pooling aggregates temporal representations.
        5. Static attributes are embedded separately.
        6. Dynamic and static embeddings are concatenated.
        7. Final linear layer outputs streamflow prediction.

    Parameters
    ----------
    input_dim : int
        Number of dynamic input features.
    stat_dim : int
        Number of static input features.
    d_model : int, optional
        Transformer embedding dimension (default=64).
    nhead : int, optional
        Number of attention heads (default=4).
    num_layers : int, optional
        Number of stacked Transformer encoder layers (default=2).
    dim_feedforward : int, optional
        Hidden size of feedforward network (default=128).
    dropout : float, optional
        Dropout probability (default=0.1).

    Input Shapes
    ------------
    x_dyn : torch.Tensor
        Shape [B, T, input_dim]
    x_stat : torch.Tensor
        Shape [B, stat_dim] or [B, 1, stat_dim]

    Returns
    -------
    out : torch.Tensor
        Predicted streamflow, shape [B, 1]
    encoded : torch.Tensor
        Full encoded sequence representation, shape [B, T, d_model]
    """

    def __init__(
        self,
        input_dim: int,
        stat_dim: int,
        d_model: int = 64,
        nhead: int = 4,
        num_layers: int = 2,
        dim_feedforward: int = 128,
        dropout: float = 0.1
    ):
        super().__init__()

        self.input_fc = nn.Linear(input_dim, d_model)
        self.pos = PositionalEncoding(d_model)

        encoder_layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=nhead,
            dim_feedforward=dim_feedforward,
            dropout=dropout,
            batch_first=True,
            norm_first=True
        )
        self.encoder = nn.TransformerEncoder(
            encoder_layer,
            num_layers=num_layers,
            norm=nn.LayerNorm(d_model),
            enable_nested_tensor=False
        )

        self.fc_stat = nn.Linear(stat_dim, d_model)
        self.fc_out = nn.Linear(d_model * 2, 1)

    def forward(self, x_dyn, x_stat):
        """
        x_dyn:  [B, T, input_dim]
        x_stat: [B, stat_dim]
        """
        # Encode dynamic sequence
        x = self.input_fc(x_dyn)
        x = self.pos(x)
        encoded = self.encoder(x)    # [B, T, d_model]

        # Mean pooling
        pooled_dyn = encoded[:, -1, :]   # [B, d_model] (most recent time step)

        # Fix x_stat if needed
        if x_stat.dim() == 3:
            x_stat = x_stat[:, 0, :]

        stat_emb = self.fc_stat(x_stat)   # [B, d_model]

        fused = torch.cat([pooled_dyn, stat_emb], dim=1)
        out = self.fc_out(fused)

        return out, encoded


# Wrapper that integrates with BaseModel
def nse_loss(pred, target):
    num = torch.sum((pred - target)**2)
    den = torch.sum((target - target.mean())**2) + 1e-6
    return num / den

def pearson_r(a, b, eps=1e-6):
    a_mean, b_mean = a.mean(), b.mean()
    num = torch.sum((a - a_mean)*(b - b_mean))
    den = torch.sqrt(torch.sum((a - a_mean)**2) * torch.sum((b - b_mean)**2) + eps)
    return num / (den + eps)

def kge_loss(pred, target):
    r = pearson_r(pred.view(-1), target.view(-1))
    alpha = pred.std() / (target.std() + 1e-6)
    beta = pred.mean() / (target.mean() + 1e-6)
    kge = 1 - torch.sqrt((r-1)**2 + (alpha-1)**2 + (beta-1)**2)
    return 1 - kge

LOSS_TABLE = {
    "MSE": nn.MSELoss(),
    "NSE": nse_loss,
    "KGE": kge_loss,
}


class Transformer(BaseModel):
    """
    Transformer-based streamflow prediction model with
    dynamic–static feature fusion.

    This wrapper integrates TransformerCell with BaseModel's
    training and evaluation pipeline.

    Features
    --------
    - Multi-head self-attention for temporal dependency modeling
    - Sinusoidal positional encoding
    - Static catchment attribute embedding
    - Hydrology-specific loss functions (MSE, NSE, KGE)
    - Compatible with multiple DataLoader batch formats

    Required Config Keys
    --------------------
    n_dyn : int
        Number of dynamic input features.
    n_stat : int
        Number of static input features.

    Optional Config Keys
    --------------------
    d_model : int (default=64)
    nhead : int (default=4)
    num_layers : int (default=2)
    dim_feedforward : int (default=128)
    dropout : float (default=0.1)
    loss : str ("MSE", "NSE", "KGE")

    Expected Input Format
    ---------------------
    ((x_dyn, x_stat), y)  OR
    (x_dyn, x_stat, y)

    Output
    ------
    Prediction tensor of shape [B, 1]
    """

    def __init__(self, config: Dict[str, Any]):
        super().__init__(config)

        self.n_dyn = config["n_dyn"]
        self.n_stat = config["n_stat"]
        self.d_model = config.get("d_model", 64)
        self.nhead = config.get("nhead", 4)
        self.num_layers = config.get("num_layers", 2)
        self.dim_feedforward = config.get("dim_feedforward", 128)
        self.dropout = config.get("dropout", 0.3)
        self.loss_name = config.get("loss", "MSE")

    def build_model(self):
        return TransformerCell(
            input_dim=self.n_dyn,
            stat_dim=self.n_stat,
            d_model=self.d_model,
            nhead=self.nhead,
            num_layers=self.num_layers,
            dim_feedforward=self.dim_feedforward,
            dropout=self.dropout
        )

    def loss_fn(self, preds, targets):
        return LOSS_TABLE[self.loss_name](preds, targets)

    # Ensure BaseModel does NOT concatenate inputs
    def _unpack_batch(self, batch):
        # handle both ((x_dyn, x_stat), y) OR (x_dyn, x_stat, y)
        if len(batch) == 2:
            X, y = batch
            x_dyn, x_stat = X
        else:
            x_dyn, x_stat, y = batch

        if x_stat.dim() == 3:
            x_stat = x_stat[:, 0, :]

        return (x_dyn, x_stat), y

    # Override train/eval to call model(x_dyn, x_stat)
    def _train_epoch(self, loader, clip_grad_norm):
        self.ensure_built()
        self.model.train()
        total, n = 0.0, 0

        for batch in loader:
            (x_dyn, x_stat), y = self._unpack_batch(batch)
            (x_dyn, x_stat), y = self.to_device((x_dyn, x_stat), y)

            self.optimizer.zero_grad()
            preds, _ = self.model(x_dyn, x_stat)
            loss = self.loss_fn(preds, y)
            loss.backward()

            if clip_grad_norm:
                nn.utils.clip_grad_norm_(self.model.parameters(), clip_grad_norm)

            self.optimizer.step()

            b = y.size(0)
            total += loss.item() * b
            n += b

        return total / n

    def _eval_epoch(self, loader):
        self.ensure_built()
        self.model.eval()
        total, n = 0.0, 0

        with torch.no_grad():
            for batch in loader:
                (x_dyn, x_stat), y = self._unpack_batch(batch)
                (x_dyn, x_stat), y = self.to_device((x_dyn, x_stat), y)
                preds, _ = self.model(x_dyn, x_stat)
                loss = self.loss_fn(preds, y)

                b = y.size(0)
                total += loss.item() * b
                n += b

        return total / n

    # Predict
    def predict(self, loader_or_tensor):
        self.ensure_built()
        self.model.eval()

        def move(x):
            return x.to(self.device) if isinstance(x, torch.Tensor) else x

        # DataLoader
        if isinstance(loader_or_tensor, torch.utils.data.DataLoader):
            preds = []
            with torch.no_grad():
                for batch in loader_or_tensor:
                    (x_dyn, x_stat), _ = self._unpack_batch(batch)
                    x_dyn, x_stat = move(x_dyn), move(x_stat)
                    out, _ = self.model(x_dyn, x_stat)
                    preds.append(out.cpu())
            return torch.cat(preds, dim=0)

        # Single tuple input
        x_dyn, x_stat = loader_or_tensor
        x_dyn = move(torch.tensor(x_dyn, dtype=torch.float32))
        x_stat = move(torch.tensor(x_stat, dtype=torch.float32))

        if x_stat.dim() == 3:
            x_stat = x_stat[:, 0, :]

        with torch.no_grad():
            out, _ = self.model(x_dyn, x_stat)
        return out.cpu()
    
    def enable_dropout(self):
        """
        Enable dropout during inference for MC Dropout.
        """
        for m in self.model.modules():
    
            # Standard dropout layers
            if isinstance(m, nn.Dropout):
                m.train()
    
            # Transformer encoder layers
            if isinstance(m, nn.TransformerEncoderLayer):
                m.train()


