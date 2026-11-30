"""
GRU counterparts of the LSTM models.

A GRU has two gates instead of three and no separate cell state, so it has ~25 % fewer
parameters than an LSTM of the same width and often trains faster.  Each class below reuses
the data handling / training code of its LSTM twin and only swaps the recurrent core.

    GRUOnlyDyn     <->  LSTMOnlyDyn      dynamic inputs only
    GRUStatDyn     <->  LSTMStatDyn      static attributes concatenated to every time step
    GRUAttention   <->  LSTMAttention    temporal attention + static fusion
    EAGRU          <->  EALSTM           entity-aware GRU (see EAGRUCell)
"""
from __future__ import annotations

import torch
from torch import nn

from QuestDL.model_container.lstm_onlydyn import LSTMOnlyDyn
from QuestDL.model_container.lstm_statdyn import LSTMStatDyn
from QuestDL.model_container.lstm_withAttention import LSTMAttention, LSTMAttentionCell
from QuestDL.model_container.ea_lstm import EALSTM


# building blocks
class GRUBlock(nn.Module):
    """Stacked GRU -> last hidden state -> dropout (-> linear head when n_output is given)."""

    def __init__(self, n_input, hidden, layers=1, dropout=0.2, n_output=None):
        super().__init__()
        self.gru = nn.GRU(n_input, hidden, layers, batch_first=True,
                          dropout=dropout if layers > 1 else 0.0)
        self.dropout = nn.Dropout(dropout)
        self.fc = nn.Linear(hidden, n_output) if n_output else None

    def forward(self, x):
        if isinstance(x, (list, tuple)):
            x = x[0]
        _, h = self.gru(x)                  # h: [layers, B, hidden]
        out = self.dropout(h[-1])
        return self.fc(out) if self.fc is not None else out


class GRUAttentionCell(LSTMAttentionCell):
    """LSTMAttentionCell with the LSTM replaced by a GRU (attention + static fusion unchanged)."""

    def __init__(self, input_dim, stat_dim, hidden_dim=64, num_layers=1, dropout=0.0, bidirectional=False):
        super().__init__(input_dim, stat_dim, hidden_dim, num_layers, dropout, bidirectional)
        self.lstm = nn.GRU(input_dim, hidden_dim, num_layers, batch_first=True,
                           dropout=dropout if num_layers > 1 else 0.0, bidirectional=bidirectional)


class EAGRUCell(nn.Module):
    """
    Entity-aware GRU.

    The EA-LSTM lets the static catchment attributes control the input gate.  The GRU analogue
    used here lets them control the *update gate* z (how fast the hidden state is replaced):

        z      = sigmoid(W_s x_static + b_z)                 constant in time, one value per unit
        r_t    = sigmoid(W_r x_t + U_r h_{t-1} + b_r)        reset gate (dynamic)
        n_t    = tanh(W_n x_t + r_t * (U_n h_{t-1}) + b_n)   candidate state (dynamic)
        h_t    = (1 - z) * h_{t-1} + z * n_t

    so every catchment gets its own learned set of memory time-scales (small z = long memory,
    e.g. groundwater-dominated catchments).  b_z starts at -initial_forget_bias, i.e. slow
    update / long memory, mirroring the forget-gate bias trick of the LSTM.
    """

    def __init__(self, n_dyn, n_stat, hidden_size, initial_forget_bias=3.0, dropout=0.2):
        super().__init__()
        self.hidden = hidden_size
        self.weight_ih = nn.Parameter(torch.empty(n_dyn, 2 * hidden_size))
        self.weight_hh = nn.Parameter(torch.empty(hidden_size, 2 * hidden_size))
        self.bias = nn.Parameter(torch.zeros(2 * hidden_size))
        self.weight_sz = nn.Parameter(torch.empty(n_stat, hidden_size))
        self.bias_z = nn.Parameter(torch.full((hidden_size,), -float(initial_forget_bias)))
        self.fc = nn.Linear(hidden_size, 1)
        self.dropout = nn.Dropout(dropout)
        nn.init.xavier_uniform_(self.weight_ih)
        nn.init.orthogonal_(self.weight_hh)
        nn.init.xavier_uniform_(self.weight_sz)

    def forward(self, x_dyn, x_stat):
        if x_stat.dim() == 3:
            x_stat = x_stat[:, 0, :]
        B, T, _ = x_dyn.shape
        H = self.hidden
        z = torch.sigmoid(torch.addmm(self.bias_z.expand(B, -1), x_stat, self.weight_sz))
        gi = x_dyn @ self.weight_ih + self.bias            # all time steps at once [B, T, 2H]
        h = x_dyn.new_zeros(B, H)
        for t in range(T):
            gh = h @ self.weight_hh
            r = torch.sigmoid(gi[:, t, :H] + gh[:, :H])
            n = torch.tanh(gi[:, t, H:] + r * gh[:, H:])
            h = (1 - z) * h + z * n
        return self.fc(self.dropout(h))


# models (same interface as their LSTM twins)
class GRUOnlyDyn(LSTMOnlyDyn):
    """GRU on dynamic inputs only."""

    def build_model(self) -> nn.Module:
        return GRUBlock(self.n_dyn, self.hidden_size, self.num_layers,
                        dropout=self.config.get("dropout", 0.2), n_output=1)


class GRUStatDyn(LSTMStatDyn):
    """GRU on dynamic inputs with the static attributes appended to every time step."""

    def build_model(self) -> nn.Module:
        return nn.Sequential(
            GRUBlock(self.n_dyn + self.n_stat, self.hidden_size, self.num_layers, self.dropout),
            nn.Linear(self.hidden_size, 1))


class GRUAttention(LSTMAttention):
    """GRU with temporal attention and static-feature fusion."""

    def build_model(self) -> nn.Module:
        return GRUAttentionCell(self.n_dyn, self.n_stat, self.hidden_dim, self.num_layers,
                                self.dropout, self.bidirectional)


class EAGRU(EALSTM):
    """Entity-aware GRU (static attributes drive the update gate)."""

    def build_model(self) -> nn.Module:
        return EAGRUCell(self.n_dyn, self.n_stat, self.hidden_size, self.initial_forget_bias,
                         dropout=self.config.get("dropout", 0.2))
