from __future__ import annotations
import torch
from torch import nn
from typing import Any, Dict, Optional

from QuestDL.model_container.base_model import BaseModel, init_lstm_forget_bias


# Loss functions (reuse patterns from EA-LSTM)
def nse_loss(pred, target):
    num = torch.sum((pred - target) ** 2)
    den = torch.sum((target - torch.mean(target)) ** 2) + 1e-6
    return num / den


def pearson_r(a: torch.Tensor, b: torch.Tensor, eps: float = 1e-6):
    a_mean = torch.mean(a)
    b_mean = torch.mean(b)
    num = torch.sum((a - a_mean) * (b - b_mean))
    den = torch.sqrt(torch.sum((a - a_mean) ** 2) * torch.sum((b - b_mean) ** 2) + eps)
    return num / (den + eps)


def kge_loss(pred, target):
    r = pearson_r(pred.view(-1), target.view(-1))
    alpha = (pred.std() + 1e-6) / (target.std() + 1e-6)
    beta = (pred.mean() + 1e-6) / (target.mean() + 1e-6)
    kge = 1 - torch.sqrt((r - 1) ** 2 + (alpha - 1) ** 2 + (beta - 1) ** 2)
    return 1 - kge


LOSS_TABLE = {
    "MSE": nn.MSELoss(),
    "NSE": nse_loss,
    "KGE": kge_loss,
}


# Attention module
class Attention(nn.Module):
    """
    Additive attention mechanism over LSTM outputs.

    Computes attention weights across the temporal dimension and
    returns a weighted context vector.

    Parameters
    ----------
    hidden_dim : int
        Size of the LSTM hidden representation.

    Input
    -----
    lstm_output : torch.Tensor
        Shape [B, T, hidden_dim]

    Returns
    -------
    context : torch.Tensor
        Weighted sum of LSTM outputs, shape [B, hidden_dim]
    weights : torch.Tensor
        Attention weights per timestep, shape [B, T]
    """

    def __init__(self, hidden_dim: int):
        super().__init__()
        # map hidden vector -> scalar score per time step
        self.attn = nn.Linear(hidden_dim, 1)

    def forward(self, lstm_output: torch.Tensor):
        # lstm_output: [B, T, hidden]
        scores = self.attn(lstm_output)                # [B, T, 1]
        weights = torch.softmax(scores, dim=1)        # [B, T, 1]
        context = torch.sum(weights * lstm_output, dim=1)  # [B, hidden]
        return context, weights.squeeze(-1)           # return weights [B, T]
    
    def enable_dropout(self):
        """
        Enable dropout layers during inference for MC Dropout.
        """
        for m in self.model.modules():
            if isinstance(m, nn.Dropout):
                m.train()


# Core model (LSTM + Attention + static fusion)
class LSTMAttentionCell(nn.Module):
    """
    LSTM with temporal attention and static feature fusion.

    Architecture:
        1. Dynamic inputs are processed through an LSTM.
        2. Attention weights are computed across time steps.
        3. A context vector (weighted sum of hidden states) is formed.
        4. Static features are concatenated with the context vector.
        5. A fully connected layer produces the final prediction.

    Parameters
    ----------
    input_dim : int
        Number of dynamic input features.
    stat_dim : int
        Number of static input features.
    hidden_dim : int, optional
        Number of LSTM hidden units (default=64).
    num_layers : int, optional
        Number of stacked LSTM layers (default=1).
    dropout : float, optional
        Dropout between LSTM layers (default=0.0).
    bidirectional : bool, optional
        Whether to use bidirectional LSTM (default=False).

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
    weights : torch.Tensor
        Attention weights over time, shape [B, T]
    """

    def __init__(
        self,
        input_dim: int,
        stat_dim: int,
        hidden_dim: int = 64,
        num_layers: int = 1,
        dropout: float = 0.0,
        bidirectional: bool = False,
    ):
        super().__init__()
        self.input_dim = input_dim
        self.stat_dim = stat_dim
        self.hidden_dim = hidden_dim
        self.num_layers = num_layers
        self.bidirectional = bidirectional
        self.num_directions = 2 if bidirectional else 1

        self.lstm = nn.LSTM(
            input_dim,
            hidden_dim,
            num_layers,
            batch_first=True,
            dropout=dropout if num_layers > 1 else 0.0,
            bidirectional=bidirectional,
        )
        init_lstm_forget_bias(self.lstm)

        # attention over (possibly bidirectional) hidden size
        self.attention = Attention(hidden_dim * self.num_directions)
        self.dropout_layer = nn.Dropout(dropout)

        # final FC: concat(context, static) -> output
        self.fc = nn.Linear(hidden_dim * self.num_directions + stat_dim, 1)

    def forward(self, x_dyn: torch.Tensor, x_stat: torch.Tensor):
        """
        x_dyn: [B, T, input_dim]
        x_stat: [B, stat_dim]  (or possibly [B, 1, stat_dim] -> we will handle squeeze upstream)
        returns: out [B, 1], attn_weights [B, T]
        """
        # run LSTM: out shape [B, T, hidden*num_directions]
        lstm_out, _ = self.lstm(x_dyn)

        # attention: context [B, hidden*num_directions], weights [B, T]
        context, weights = self.attention(lstm_out)

        # ensure x_stat is [B, stat_dim]
        if x_stat.dim() == 3:
            # shape [B, 1, stat_dim] or [B, T, stat_dim] -> take first time
            x_stat = x_stat[:, 0, :]
        elif x_stat.dim() == 1:
            x_stat = x_stat.unsqueeze(1)  # unlikely, but be defensive

        # concat context and static
        combined = torch.cat([context, x_stat], dim=1)  # [B, hidden + stat_dim]
        combined = self.dropout_layer(combined)
        
        out = self.fc(combined)                          # [B, 1]
        return out, weights


# Wrapper to integrate with BaseModel
class LSTMAttention(BaseModel):
    """
    Attention-based LSTM model for streamflow prediction with
    dynamic and static inputs.

    This wrapper integrates LSTMAttentionCell with BaseModel's
    training and evaluation framework.

    Key Features
    ------------
    - Supports dynamic time-series inputs and static catchment attributes
    - Learns temporal importance via attention weights
    - Supports hydrological loss functions (MSE, NSE, KGE)
    - Handles multiple DataLoader batch formats
    - Custom optimizer via config

    Required Config Keys
    --------------------
    n_dyn : int
        Number of dynamic input features.
    n_stat : int
        Number of static features.

    Optional Config Keys
    --------------------
    hidden_dim : int (default=64)
    num_layers : int (default=1)
    dropout : float (default=0.0)
    bidirectional : bool (default=False)
    loss : str ("MSE", "NSE", "KGE")
    learning_rate : float (default=1e-3)

    Expected Input Format
    ---------------------
    ((x_dyn, x_stat), y)  OR
    (x_dyn, x_stat, y)

    Output
    ------
    Prediction tensor of shape [B, 1]
    """

    """
    Wrapper that makes LSTMAttentionCell compatible with BaseModel's training loop.
    config keys expected:
      - input_dim
      - stat_dim
      - hidden_dim (optional)
      - num_layers (optional)
      - dropout (optional)
      - bidirectional (optional)
      - loss: "MSE" | "NSE" | "KGE" (optional, default "MSE")
      - learning_rate (optional)
    """

    def __init__(self, config: Dict[str, Any]):
        super().__init__(config)
        self.n_dyn = int(config.get("n_dyn"))
        self.n_stat = int(config.get("n_stat"))
        self.hidden_dim = int(config.get("hidden_dim", 64))
        self.num_layers = int(config.get("num_layers", 1))
        self.dropout = float(config.get("dropout", 0.0))
        self.bidirectional = bool(config.get("bidirectional", False))
        self.loss_name = config.get("loss", "MSE")

    def build_model(self) -> nn.Module:
        return LSTMAttentionCell(
            input_dim=self.n_dyn,
            stat_dim=self.n_stat,
            hidden_dim=self.hidden_dim,
            num_layers=self.num_layers,
            dropout=self.dropout,
            bidirectional=self.bidirectional,
        )

    def loss_fn(self, preds: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        if self.loss_name == "MSE":
            return LOSS_TABLE["MSE"](preds, targets)
        elif self.loss_name in ("NSE", "KGE"):
            return LOSS_TABLE[self.loss_name](preds, targets)
        else:
            raise ValueError(f"Unknown loss: {self.loss_name}")

    # ensure BaseModel does not concat dynamic & static inputs
    def _unpack_batch(self, batch: Any):
        """
        Expect batch format: ((x_dyn, x_stat), y) OR DataLoader from TensorDataset(x_dyn, x_stat, y)
        If DataLoader yields triple (x_dyn, x_stat, y) we convert to ((x_dyn, x_stat), y)
        """
        # support both ((x_dyn,x_stat), y) and (x_dyn, x_stat, y)
        if isinstance(batch, (list, tuple)) and len(batch) == 2:
            X, y = batch
            if isinstance(X, (list, tuple)) and len(X) == 2:
                x_dyn, x_stat = X
                # ensure static is 2D
                if x_stat.dim() == 3:
                    x_stat = x_stat[:, 0, :]
                return (x_dyn, x_stat), y
        elif isinstance(batch, (list, tuple)) and len(batch) == 3:
            # TensorDataset case: (x_dyn, x_stat, y)
            x_dyn, x_stat, y = batch
            if x_stat.dim() == 3:
                x_stat = x_stat[:, 0, :]
            return (x_dyn, x_stat), y

        raise ValueError("Unsupported batch format for LSTMAttention. Expect ((x_dyn,x_stat), y) or (x_dyn, x_stat, y)")

    # override training/eval loops to call the module with two arguments
    def _train_epoch(self, loader, clip_grad_norm: Optional[float]) -> float:
        self.ensure_built()
        self.model.train()
        total_loss = 0.0
        n = 0
        for batch in loader:
            (x_dyn, x_stat), y = self._unpack_batch(batch)
            (x_dyn, x_stat), y = self.to_device((x_dyn, x_stat), y)

            self.optimizer.zero_grad()
            preds, _ = self.model(x_dyn, x_stat)
            loss = self.loss_fn(preds, y)
            loss.backward()

            if clip_grad_norm is not None:
                nn.utils.clip_grad_norm_(self.model.parameters(), clip_grad_norm)

            self.optimizer.step()

            batch_n = self._num_samples_in_batch(y)
            total_loss += loss.item() * batch_n
            n += batch_n

        return total_loss / max(n, 1)

    def _eval_epoch(self, loader) -> float:
        self.ensure_built()
        self.model.eval()
        total_loss = 0.0
        n = 0
        with torch.no_grad():
            for batch in loader:
                (x_dyn, x_stat), y = self._unpack_batch(batch)
                (x_dyn, x_stat), y = self.to_device((x_dyn, x_stat), y)
                preds, _ = self.model(x_dyn, x_stat)
                loss = self.loss_fn(preds, y)
                batch_n = self._num_samples_in_batch(y)
                total_loss += loss.item() * batch_n
                n += batch_n
        return total_loss / max(n, 1)

    def predict(self, loader_or_tensor) -> torch.Tensor:
        self.ensure_built()
        self.model.eval()

        def move(x):
            if isinstance(x, torch.Tensor):
                return x.to(self.device)
            elif isinstance(x, (list, tuple)):
                return type(x)(move(t) for t in x)
            return x

        if isinstance(loader_or_tensor, torch.utils.data.DataLoader):
            preds_list = []
            with torch.no_grad():
                for batch in loader_or_tensor:
                    # support (x_dyn, x_stat, y) or ((x_dyn,x_stat), y)
                    (x_dyn, x_stat), _ = self._unpack_batch(batch)
                    x_dyn, x_stat = move(x_dyn), move(x_stat)
                    if x_stat.dim() == 3:
                        x_stat = x_stat[:, 0, :]
                    out, _ = self.model(x_dyn, x_stat)
                    preds_list.append(out.detach().cpu())
            return torch.cat(preds_list, dim=0)

        # single sample case: expect (x_dyn, x_stat)
        x_dyn, x_stat = loader_or_tensor
        if not isinstance(x_dyn, torch.Tensor):
            x_dyn = torch.tensor(x_dyn, dtype=torch.float32)
        if not isinstance(x_stat, torch.Tensor):
            x_stat = torch.tensor(x_stat, dtype=torch.float32)
        x_dyn = x_dyn.to(self.device)
        x_stat = x_stat.to(self.device)
        if x_stat.dim() == 3:
            x_stat = x_stat[:, 0, :]
        with torch.no_grad():
            out, _ = self.model(x_dyn, x_stat)
        return out.detach().cpu()

    # optional: custom optimizer using config
    def prepare_optimizer(self):
        lr = float(self.config.get("learning_rate", 1e-3))
        return torch.optim.Adam(self.model.parameters(), lr=lr)

    def enable_dropout(self):
        """
        Enable dropout layers during inference for MC Dropout.
        """
        for m in self.model.modules():
            if isinstance(m, nn.Dropout):
                m.train()
