"""
Temporal Convolutional Network (TCN) for streamflow.

Stacked residual blocks of dilated *causal* 1-D convolutions.  With kernel size k and L blocks
(two convolutions each, dilation 1, 2, 4, ... 2^(L-1)) the receptive field is

        1 + 2 * (k - 1) * (2^L - 1)   days      (k=3, L=7 -> 509 days; L=6 -> 253 days)

so the default (L=7) covers a 365-day look-back.  Convolutions run in parallel over time, so a TCN
trains much faster than a recurrent network.  Static catchment attributes are appended to every
time step (like LSTMStatDyn); the prediction is read from the last time step.

Config keys (all optional):  hidden_size, dropout, tcn_kernel (3), tcn_levels (7)
"""
from __future__ import annotations

import torch
import torch.nn.functional as F
from torch import nn

from QuestDL.model_container.lstm_statdyn import LSTMStatDyn


class _TCNBlock(nn.Module):
    def __init__(self, c_in, c_out, kernel, dilation, dropout):
        super().__init__()
        self.pad = (kernel - 1) * dilation               # left padding only -> causal
        self.conv1 = nn.Conv1d(c_in, c_out, kernel, dilation=dilation)
        self.conv2 = nn.Conv1d(c_out, c_out, kernel, dilation=dilation)
        self.drop = nn.Dropout(dropout)
        self.act = nn.GELU()
        self.skip = nn.Conv1d(c_in, c_out, 1) if c_in != c_out else nn.Identity()

    def forward(self, x):                                # x: [B, C, T]
        y = self.drop(self.act(self.conv1(F.pad(x, (self.pad, 0)))))
        y = self.drop(self.act(self.conv2(F.pad(y, (self.pad, 0)))))
        return self.act(y + self.skip(x))


class TCNNet(nn.Module):
    def __init__(self, n_input, hidden, levels=7, kernel=3, dropout=0.2):
        super().__init__()
        self.blocks = nn.Sequential(*[
            _TCNBlock(n_input if i == 0 else hidden, hidden, kernel, 2 ** i, dropout)
            for i in range(levels)])
        self.dropout = nn.Dropout(dropout)
        self.fc = nn.Linear(hidden, 1)

    def forward(self, x):                                # x: [B, T, n_input]
        if isinstance(x, (list, tuple)):
            x = x[0]
        h = self.blocks(x.transpose(1, 2))               # [B, hidden, T]
        return self.fc(self.dropout(h[:, :, -1]))        # last time step -> [B, 1]


class TCN(LSTMStatDyn):
    """TCN on dynamic inputs with static attributes appended to every time step.

    Reuses the data handling / training code of LSTMStatDyn; only the network differs."""

    def build_model(self) -> nn.Module:
        return TCNNet(self.n_dyn + self.n_stat, self.hidden_size,
                      levels=int(self.config.get("tcn_levels", 7)),
                      kernel=int(self.config.get("tcn_kernel", 3)),
                      dropout=self.dropout)
