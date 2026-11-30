"""Small global DL models. All predict 13 log ratios to the dong's recent 13-week mean.

Every model adds its output to a fixed base: 0.5 × prior-year anchor (when available) + 0.5 × 0,
i.e. the log of a 1:1 geometric blend of "same week last year" and "recent 13-week mean".
The network therefore learns a residual on top of the untrained baseline the team already uses.
"""

import torch
from torch import nn


def base_of(fut):
    anchor, mask = fut[..., 0], fut[..., 1]
    return 0.5 * anchor * mask


class Linear(nn.Module):
    def __init__(self, L, c_h, c_f, n_units, emb=0, c_s=2, **_):
        super().__init__()
        self.head = nn.Linear(L * c_h + 13 * c_f + c_s, 13)
        nn.init.zeros_(self.head.weight); nn.init.zeros_(self.head.bias)

    def forward(self, hist, fut, static, unit):
        x = torch.cat([hist.flatten(1), fut.flatten(1), static], 1)
        return base_of(fut) + self.head(x)


class MLP(nn.Module):
    def __init__(self, L, c_h, c_f, n_units, emb=8, hidden=256, dropout=0.2, c_s=2, **_):
        super().__init__()
        self.emb = nn.Embedding(n_units, emb) if emb else None
        width = L * c_h + 13 * c_f + c_s + emb
        self.net = nn.Sequential(nn.Linear(width, hidden), nn.ReLU(), nn.Dropout(dropout),
                                 nn.Linear(hidden, hidden), nn.ReLU(), nn.Dropout(dropout),
                                 nn.Linear(hidden, 13))
        nn.init.zeros_(self.net[-1].weight); nn.init.zeros_(self.net[-1].bias)

    def forward(self, hist, fut, static, unit):
        parts = [hist.flatten(1), fut.flatten(1), static]
        if self.emb is not None:
            parts.append(self.emb(unit))
        return base_of(fut) + self.net(torch.cat(parts, 1))


class GRU(nn.Module):
    """GRU encoder over the history weeks + MLP decoder over the 13 target-week features."""

    def __init__(self, L, c_h, c_f, n_units, emb=8, hidden=64, dropout=0.2, c_s=2, **_):
        super().__init__()
        self.emb = nn.Embedding(n_units, emb) if emb else None
        self.rnn = nn.GRU(c_h, hidden, batch_first=True)
        width = hidden + 13 * c_f + c_s + emb
        self.dec = nn.Sequential(nn.Linear(width, 128), nn.ReLU(), nn.Dropout(dropout), nn.Linear(128, 13))
        nn.init.zeros_(self.dec[-1].weight); nn.init.zeros_(self.dec[-1].bias)

    def forward(self, hist, fut, static, unit):
        _, h = self.rnn(hist)
        parts = [h[-1], fut.flatten(1), static]
        if self.emb is not None:
            parts.append(self.emb(unit))
        return base_of(fut) + self.dec(torch.cat(parts, 1))


class LSTM(GRU):
    """Same as GRU with an LSTM encoder (README §3.4: pooled LSTM)."""

    def __init__(self, L, c_h, c_f, n_units, emb=8, hidden=64, dropout=0.2, c_s=2, **_):
        super().__init__(L, c_h, c_f, n_units, emb, hidden, dropout, c_s)
        self.rnn = nn.LSTM(c_h, hidden, batch_first=True)

    def forward(self, hist, fut, static, unit):
        _, (h, _) = self.rnn(hist)
        parts = [h[-1], fut.flatten(1), static]
        if self.emb is not None:
            parts.append(self.emb(unit))
        return base_of(fut) + self.dec(torch.cat(parts, 1))


MODELS = {"linear": Linear, "mlp": MLP, "gru": GRU, "lstm": LSTM}
