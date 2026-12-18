"""History-conditioned recurrent model (GRU cell) for sparse, irregular longitudinal data.

    e  = MLP(x)                                    subject embedding from the covariates
    h0 = tanh(W_h e)                               initial state (the cold-start "prior")
    h  = GRU([t_j, y_j, dt_j] for visits t_j <= c) final state after the observed history
    X(t) = MLP([h, e, t, t - t_last])              prediction at any query time t

The comparison still calls this model "lstm" (results in lstm/), but the recurrent cell is a
GRU: h = (1 - z) h + z h~, with update gate z and reset gate r.

With an empty history h = h0, so the same network gives the cold-start curve
(a function of x only) and the warm-start update. Nothing about the random-effect
structure is assumed: the update from history is learned from data, unlike the
BLUP used by lmm / lmmnn / ours.
"""
from __future__ import annotations

import torch
from torch import nn
from torch.nn.utils.rnn import pack_padded_sequence

STEP_FEATURES = 3    # per visit: t, standardized y, time since previous visit
QUERY_FEATURES = 2   # per query: t, time since last observed visit (t itself if none)


def mlp(in_dim: int, hidden: tuple[int, ...], out_dim: int, dropout: float) -> nn.Sequential:
    layers, d = [], in_dim
    for h in hidden:
        layers += [nn.Linear(d, h), nn.ReLU(), nn.Dropout(dropout)]
        d = h
    layers.append(nn.Linear(d, out_dim))
    return nn.Sequential(*layers)


class RecurrentTrajectoryModel(nn.Module):
    def __init__(self, p: int, x_hidden=(32,), embed_dim=16, lstm_hidden=16,
                 decoder_hidden=(32,), dropout=0.25, x_dropout=0.0):
        super().__init__()
        # x_dropout: input dropout on the covariates. With p=100 continuous covariates each
        # training subject's x is effectively an ID, so the net can memorize that subject's
        # curve from x instead of learning to read the history.
        self.x_encoder = nn.Sequential(nn.Dropout(x_dropout), mlp(p, tuple(x_hidden), embed_dim, dropout))
        self.init_h = nn.Linear(embed_dim, lstm_hidden)
        self.gru = nn.GRU(STEP_FEATURES, lstm_hidden, batch_first=True)
        self.decoder = mlp(lstm_hidden + embed_dim + QUERY_FEATURES, tuple(decoder_hidden), 1, dropout)

    def encode(self, x, steps, lengths):
        """x (B,p); steps (B,L,3) zero-padded; lengths (B,) may contain 0.
        Returns embedding e (B,E) and history state h (B,H)."""
        e = self.x_encoder(x)
        h0 = torch.tanh(self.init_h(e))
        if steps.shape[1] == 0 or int(lengths.max()) == 0:
            return e, h0
        # pack_padded_sequence rejects length 0: run those rows for one (padded) step
        # and swap their state back to h0 afterwards.
        packed = pack_padded_sequence(steps, lengths.clamp(min=1).cpu(), batch_first=True,
                                      enforce_sorted=False)
        _, hn = self.gru(packed, h0.unsqueeze(0).contiguous())
        h = torch.where((lengths > 0).unsqueeze(-1), hn.squeeze(0), h0)
        return e, h

    def forward(self, x, steps, lengths, t_last, queries):
        """queries (B,Q) query times; t_last (B,) last observed time (0 if none).
        Returns predictions (B,Q) on the standardized y scale."""
        e, h = self.encode(x, steps, lengths)
        Q = queries.shape[1]
        gap = queries - t_last.unsqueeze(-1)
        z = torch.cat([h.unsqueeze(1).expand(-1, Q, -1), e.unsqueeze(1).expand(-1, Q, -1),
                       queries.unsqueeze(-1), gap.unsqueeze(-1)], dim=-1)
        return self.decoder(z).squeeze(-1)


LSTMTrajectoryModel = RecurrentTrajectoryModel  # old name, kept for existing imports
