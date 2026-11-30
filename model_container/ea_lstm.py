from __future__ import annotations
import torch
from torch import nn
from typing import Any, Dict

from QuestDL.model_container.base_model import BaseModel

# Loss functions
def nse_loss(pred, target):
    num = torch.sum((pred - target) ** 2)
    den = torch.sum((target - torch.mean(target)) ** 2) + 1e-6
    return num / den


def pearson_r(a, b, eps=1e-6):
    a_mean = a.mean()
    b_mean = b.mean()
    num = torch.sum((a - a_mean) * (b - b_mean))
    den = torch.sqrt(torch.sum((a - a_mean)**2) * torch.sum((b - b_mean)**2) + eps)
    return num / (den + eps)


def kge_loss(pred, target):
    r = pearson_r(pred.view(-1), target.view(-1))
    alpha = (pred.std() + 1e-6) / (target.std() + 1e-6)
    beta = (pred.mean() + 1e-6) / (target.mean() + 1e-6)
    kge = 1 - torch.sqrt((r - 1)**2 + (alpha - 1)**2 + (beta - 1)**2)
    return 1 - kge


LOSS_TABLE = {
    "MSE": nn.MSELoss(),
    "NSE": nse_loss,
    "KGE": kge_loss,
}


class EALSTM(BaseModel):
    """
    Entity-Aware LSTM (EA-LSTM) wrapper integrated with BaseModel.

    This model separates dynamic (time-varying) and static
    (catchment-specific) inputs. Static attributes control the
    input gate, while dynamic variables drive temporal evolution.

    The class:
        - Builds the EA-LSTM cell
        - Handles custom hydrological loss functions (MSE, NSE, KGE)
        - Overrides training and evaluation loops to properly
          unpack dynamic and static inputs
        - Supports DataLoader-based and single-sample prediction

    Expected Input Format
    ---------------------
    x_dyn : [batch, time, n_dyn]
    x_stat : [batch, n_stat]
    target : [batch, 1]
    """

    def __init__(self, config: Dict[str, Any]):
        super().__init__(config)

        self.n_dyn = config["n_dyn"]
        self.n_stat = config["n_stat"]
        self.hidden_size = config.get("hidden_size", 64)
        self.loss_name = config.get("loss", "MSE")
        self.initial_forget_bias = config.get("initial_forget_bias", 0.0)

    def build_model(self):
        return EALSTMCell(
            self.n_dyn,
            self.n_stat,
            self.hidden_size,
            self.initial_forget_bias
        )

    def loss_fn(self, preds, targets):
        return LOSS_TABLE[self.loss_name](preds, targets)

    def _unpack_batch(self, batch):
        """Ensures BaseModel does NOT concatenate x_dyn and x_stat."""
        X, y = batch
        x_dyn, x_stat = X

        # FIX: ensure static features are 2D (B, n_stat)
        if x_stat.dim() == 3:       # [B, T, n_stat] → [B, n_stat]
            x_stat = x_stat[:, 0, :]

        return (x_dyn, x_stat), y
    
    
    def _train_epoch(self, loader, clip_grad_norm):
        self.model.train()
        total_loss, n = 0.0, 0
    
        for batch in loader:
            (x_dyn, x_stat), y = self._unpack_batch(batch)
            (x_dyn, x_stat), y = self.to_device((x_dyn, x_stat), y)
    
            self.optimizer.zero_grad()
            preds = self.model(x_dyn, x_stat)     # <-- IMPORTANT FIX
            loss = self.loss_fn(preds, y)
            loss.backward()
    
            if clip_grad_norm:
                nn.utils.clip_grad_norm_(self.model.parameters(), clip_grad_norm)
    
            self.optimizer.step()
    
            batch_size = y.size(0)
            total_loss += loss.item() * batch_size
            n += batch_size
    
        return total_loss / n


    def _eval_epoch(self, loader):
        self.model.eval()
        total_loss, n = 0.0, 0
    
        with torch.no_grad():
            for batch in loader:
                (x_dyn, x_stat), y = self._unpack_batch(batch)
                (x_dyn, x_stat), y = self.to_device((x_dyn, x_stat), y)
    
                preds = self.model(x_dyn, x_stat)   # <-- IMPORTANT FIX
                loss = self.loss_fn(preds, y)
    
                batch_size = y.size(0)
                total_loss += loss.item() * batch_size
                n += batch_size
    
        return total_loss / n
    
    def enable_dropout(self):
        """
        Enable dropout during inference for MC Dropout.
        """
        for m in self.model.modules():
            if isinstance(m, nn.Dropout):
                m.train()


    def predict(self, loader_or_tensor):
        """EA-LSTM requires (x_dyn, x_stat) inputs."""
        self.ensure_built()
        self.model.eval()

        def move(x):
            return x.to(self.device) if isinstance(x, torch.Tensor) else x

        if isinstance(loader_or_tensor, torch.utils.data.DataLoader):
            preds = []
            with torch.no_grad():
                for (x_dyn, x_stat), _ in loader_or_tensor:
                    x_dyn, x_stat = move(x_dyn), move(x_stat)
                    if x_stat.dim() == 3:
                        x_stat = x_stat[:, 0, :]
                    out = self.model(x_dyn, x_stat)
                    preds.append(out.cpu())
            return torch.cat(preds, dim=0)

        # single sample tuple
        x_dyn, x_stat = loader_or_tensor
        x_dyn = torch.tensor(x_dyn, dtype=torch.float32).to(self.device)
        x_stat = torch.tensor(x_stat, dtype=torch.float32).to(self.device)
        if x_stat.dim() == 3:
            x_stat = x_stat[:, 0, :]
        with torch.no_grad():
            out = self.model(x_dyn, x_stat)
        return out.cpu()


class EALSTMCell(nn.Module):
    
    """
    Entity-Aware LSTM cell.

    This implementation follows the EA-LSTM formulation where:

        - Dynamic inputs influence forget, output, and candidate gates.
        - Static inputs influence only the input gate.
        - Static features remain constant across time steps.
        - Final output is produced from the last hidden state.

    Parameters
    ----------
    n_dyn : int
        Number of dynamic input features.
    n_stat : int
        Number of static input features.
    hidden_size : int
        Number of hidden units.
    initial_forget_bias : float, optional
        Initial bias added to the forget gate.

    Input Shapes
    ------------
    x_dyn : torch.Tensor
        Shape [B, T, n_dyn]
    x_stat : torch.Tensor
        Shape [B, n_stat]

    Output
    ------
    torch.Tensor
        Shape [B, 1] — predicted streamflow.
    """

    def __init__(self, n_dyn, n_stat, hidden_size, initial_forget_bias=0.0):
        super().__init__()
        self.n_dyn = n_dyn
        self.n_stat = n_stat
        self.hidden = hidden_size

        # dynamic weights
        self.weight_ih = nn.Parameter(torch.Tensor(n_dyn, 3 * hidden_size))
        self.weight_hh = nn.Parameter(torch.Tensor(hidden_size, 3 * hidden_size))
        self.bias = nn.Parameter(torch.Tensor(3 * hidden_size))

        # static weights (input gate)
        self.weight_sh = nn.Parameter(torch.Tensor(n_stat, hidden_size))
        self.bias_s = nn.Parameter(torch.Tensor(hidden_size))

        self.fc = nn.Linear(hidden_size, 1)
        self.dropout = nn.Dropout(p=0.2)
        self.initial_forget_bias = initial_forget_bias

        self.reset_parameters()

    def reset_parameters(self):
        nn.init.xavier_uniform_(self.weight_ih)
        nn.init.orthogonal_(self.weight_hh)
        nn.init.xavier_uniform_(self.weight_sh)

        nn.init.constant_(self.bias, 0.0)
        nn.init.constant_(self.bias_s, 0.0)

        if self.initial_forget_bias != 0.0:
            self.bias.data[:self.hidden] = self.initial_forget_bias

    def forward(self, x_dyn, x_stat):
        B, T, _ = x_dyn.shape

        h = x_dyn.new_zeros(B, self.hidden)
        c = x_dyn.new_zeros(B, self.hidden)

        bias_b = self.bias.unsqueeze(0).expand(B, -1)
        bias_s_b = self.bias_s.unsqueeze(0).expand(B, -1)

        # static gate (same for all time steps)
        i = torch.sigmoid(torch.addmm(bias_s_b, x_stat, self.weight_sh))

        hs = []
        for t in range(T):
            gates = torch.addmm(bias_b, h, self.weight_hh) + torch.mm(x_dyn[:, t, :], self.weight_ih)
            f, o, g = gates.chunk(3, dim=1)

            f = torch.sigmoid(f)
            o = torch.sigmoid(o)
            g = torch.tanh(g)

            c = f * c + i * g
            h = o * torch.tanh(c)

            hs.append(h)

    
        hs = torch.stack(hs, dim=1)

        # last hidden state
        last_h = hs[:, -1, :]
        
        # APPLY DROPOUT
        last_h = self.dropout(last_h)
        
        out = self.fc(last_h)
        
        return out
    

