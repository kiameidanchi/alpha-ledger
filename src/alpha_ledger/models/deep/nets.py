"""Sequence models in PyTorch: LSTM, TCN and a small transformer.

All three read a window of the last ``seq_len`` days of features for one stock
and output two things at once (multi-task):

* a logit for "tomorrow's close is higher than today's";
* the log of tomorrow's variance proxy.

Sharing one network for both targets is a mild regulariser: the volatility
target is far more predictable and keeps the trunk learning useful structure.
"""

from __future__ import annotations

import math

import torch
from torch import nn


class Heads(nn.Module):
    def __init__(self, hidden: int):
        super().__init__()
        self.dir = nn.Linear(hidden, 1)
        self.var = nn.Linear(hidden, 1)

    def forward(self, h: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        return self.dir(h).squeeze(-1), self.var(h).squeeze(-1)


class LSTMNet(nn.Module):
    def __init__(self, n_features: int, hidden: int = 64, layers: int = 2, dropout: float = 0.1):
        super().__init__()
        self.rnn = nn.LSTM(
            n_features,
            hidden,
            num_layers=layers,
            batch_first=True,
            dropout=dropout if layers > 1 else 0.0,
        )
        self.norm = nn.LayerNorm(hidden)
        self.heads = Heads(hidden)

    def forward(self, x: torch.Tensor):
        out, _ = self.rnn(x)
        return self.heads(self.norm(out[:, -1]))


class CausalConv(nn.Module):
    """1-D convolution padded on the left only, so step t never sees t+1."""

    def __init__(self, c_in: int, c_out: int, k: int, dilation: int):
        super().__init__()
        self.pad = (k - 1) * dilation
        self.conv = nn.Conv1d(c_in, c_out, k, dilation=dilation)

    def forward(self, x):
        return self.conv(nn.functional.pad(x, (self.pad, 0)))


class TCNBlock(nn.Module):
    def __init__(self, c: int, k: int, dilation: int, dropout: float):
        super().__init__()
        self.net = nn.Sequential(
            CausalConv(c, c, k, dilation),
            nn.GELU(),
            nn.Dropout(dropout),
            CausalConv(c, c, k, dilation),
            nn.GELU(),
            nn.Dropout(dropout),
        )

    def forward(self, x):
        return x + self.net(x)


class TCNNet(nn.Module):
    def __init__(
        self,
        n_features: int,
        hidden: int = 64,
        layers: int = 4,
        dropout: float = 0.1,
        kernel: int = 3,
    ):
        super().__init__()
        self.inp = nn.Conv1d(n_features, hidden, 1)
        self.blocks = nn.Sequential(
            *[TCNBlock(hidden, kernel, 2**i, dropout) for i in range(layers)]
        )
        self.norm = nn.LayerNorm(hidden)
        self.heads = Heads(hidden)

    def forward(self, x):
        h = self.blocks(self.inp(x.transpose(1, 2)))  # (B, C, T)
        return self.heads(self.norm(h[:, :, -1]))


class TransformerNet(nn.Module):
    def __init__(
        self,
        n_features: int,
        hidden: int = 64,
        layers: int = 2,
        dropout: float = 0.1,
        heads: int = 4,
        max_len: int = 512,
    ):
        super().__init__()
        self.inp = nn.Linear(n_features, hidden)
        pe = torch.zeros(max_len, hidden)
        pos = torch.arange(max_len).unsqueeze(1)
        div = torch.exp(torch.arange(0, hidden, 2) * (-math.log(10000.0) / hidden))
        pe[:, 0::2] = torch.sin(pos * div)
        pe[:, 1::2] = torch.cos(pos * div)
        self.register_buffer("pe", pe)
        layer = nn.TransformerEncoderLayer(
            hidden, heads, 2 * hidden, dropout, batch_first=True, norm_first=True
        )
        self.enc = nn.TransformerEncoder(layer, layers)
        self.norm = nn.LayerNorm(hidden)
        self.out_heads = Heads(hidden)

    def forward(self, x):
        t = x.shape[1]
        h = self.inp(x) + self.pe[:t]
        # Causal mask: position i attends to positions <= i only.
        mask = torch.triu(torch.full((t, t), float("-inf"), device=x.device), diagonal=1)
        h = self.enc(h, mask=mask)
        return self.out_heads(self.norm(h[:, -1]))


ARCHS = {"lstm": LSTMNet, "tcn": TCNNet, "transformer": TransformerNet}
