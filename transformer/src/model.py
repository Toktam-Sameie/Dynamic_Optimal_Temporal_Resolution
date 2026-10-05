"""
V1 baseline model: a plain Transformer encoder over sparse spike-event tokens
for a single session/region.

Token design (see conversation record / discription.txt):
  - One token per (neuron, ms) cell with a spike (counts of 2 are clipped to
    1 -- they make up 12 out of ~7.3M cells in the pilot session, negligible).
  - token = neuron_identity_embedding[session][neuron_idx] + time_embedding(t)
  - neuron_identity_embedding is a PER-SESSION lookup table. It is stored in
    a dict keyed by session_id (SessionNeuronEmbedding), never a single
    embedding shared across sessions -- neuron index i in session A and index
    i in session B are different, unrelated neurons, so they must never share
    a row. When multiple sessions are pooled later, each gets its own table
    here; only time_embedding and the Transformer body are shared.
  - time_embedding is continuous-time sinusoidal, shared across all sessions
    (time-since-onset is a session-independent concept).
  - A learned [CLS]-style classification token is appended to every sequence;
    its final-layer representation feeds one flat 81-way linear readout head
    -- see scripts/preprocess.py: the label is the absolute Gabor grid
    position (row, col), each 0..8, flattened to one class = row*9 + col
    (src/data.py: SessionData.combined_labels()). An earlier version
    factored this into two independent 9-way heads (row, col); flattened to
    one 81-way head instead so a single top-1 prediction directly gives the
    exact grid cell with an unambiguous chance level (1/81), rather than
    needing a separate "joint accuracy" computed by combining two heads
    trained independently of each other. Its attention row over input
    tokens, plus the encoder's token-token self-attention matrices (each
    token carries an exact time t, so query/key lag is well defined), are
    what the attention-vs-lag analysis (src/attention.py, not yet written)
    will operate on.

This is intentionally NOT the Perceiver-style latent-bottleneck architecture
described for the multi-session case: at single-session scale, trials have
~100 spike tokens on average (measured on session 763673393/VISp), so full
self-attention is trivial and gives the cleanest token-to-token attention
matrices for the primary scientific analysis. The Perceiver-style latent
cross-attention (learned latents attend to input tokens, self-attend among
themselves, one classification query reads out) is the natural upgrade once
we pool sessions and token counts grow -- swap in `PerceiverEncoder` (TODO)
behind the same SpikeTokenizer/embedding front end without touching data.py.
"""
import math
from typing import Dict, List, Sequence

import torch
import torch.nn as nn


class SessionNeuronEmbedding(nn.Module):
    """
    Per-session neuron-identity embedding tables.

    Deliberately a dict of independent nn.Embedding modules rather than one
    embedding shared across sessions, so neuron index i means a different,
    unrelated thing in each session and can never accidentally alias across
    sessions when data from multiple sessions is pooled.
    """

    def __init__(self, d_model: int):
        super().__init__()
        self.d_model = d_model
        self.tables = nn.ModuleDict()

    def add_session(self, session_id: str, n_neurons: int):
        if session_id in self.tables:
            return
        self.tables[session_id] = nn.Embedding(n_neurons, self.d_model)

    def forward(self, session_id: str, neuron_idx: torch.Tensor) -> torch.Tensor:
        return self.tables[session_id](neuron_idx)


class ContinuousTimeEmbedding(nn.Module):
    """Sinusoidal embedding of a continuous time value (ms since stimulus onset).

    Shared across all sessions/neurons: "time since onset" is a
    session-independent axis, unlike neuron identity.
    """

    def __init__(self, d_model: int, max_period: float = 250.0):
        super().__init__()
        assert d_model % 2 == 0
        self.d_model = d_model
        freqs = torch.exp(
            torch.arange(0, d_model, 2).float() * (-math.log(max_period * 2) / d_model)
        )
        self.register_buffer("freqs", freqs)

    def forward(self, t_ms: torch.Tensor) -> torch.Tensor:
        # t_ms: (...,) float tensor of times in ms
        args = t_ms.unsqueeze(-1) * self.freqs  # (..., d_model/2)
        return torch.cat([torch.sin(args), torch.cos(args)], dim=-1)  # (..., d_model)


def spikes_to_tokens(spikes: torch.Tensor, t0_ms: float = 0.0) -> List[Dict[str, torch.Tensor]]:
    """
    Convert a batch of dense spike-count arrays into per-trial variable-length
    spike-event token lists.

    spikes: (batch, n_neurons, n_time) int/float tensor of spike counts.
    t0_ms: time (ms since Gabor stimulus onset) that spikes[..., 0] represents
      -- 0.0 for the standard trial-only array; pass SessionData.t0_ms
      (negative) when spikes carries a pre/post buffer from
      scripts/preprocess.py's --buffer-ms (see conversation record's
      edge-effect fix and src/data.py's SessionData.t0_ms docstring).
      ContinuousTimeEmbedding is a plain sin/cos of t_ms with no assumption
      it's non-negative, so a negative t0_ms needs no other change here.

    Returns a list (len=batch) of dicts with:
      neuron_idx: (n_events,) long
      time_ms:    (n_events,) float, onset-relative (i.e. already shifted by t0_ms)
    Counts > 1 within a single ms bin are clipped to a single event (see
    module docstring: negligible in the data we've inspected so far).
    """
    batch = []
    for b in range(spikes.shape[0]):
        neuron_idx, time_ms = torch.nonzero(spikes[b] > 0, as_tuple=True)
        batch.append({"neuron_idx": neuron_idx, "time_ms": time_ms.float() + t0_ms})
    return batch


def collate_tokens(
    token_list: Sequence[Dict[str, torch.Tensor]], cls_index: int = -1
) -> Dict[str, torch.Tensor]:
    """
    Pad a batch of variable-length token dicts (from spikes_to_tokens) into
    fixed-size tensors plus a padding mask, with room for one CLS slot
    prepended per trial.

    Returns:
      neuron_idx: (batch, max_len+1) long, CLS rows are 0 (ignored: masked out
                  of the neuron embedding lookup and overwritten by the CLS
                  vector in the model forward pass)
      time_ms:    (batch, max_len+1) float, CLS rows are 0
      is_cls:     (batch, max_len+1) bool, True at position 0 of every row
      pad_mask:   (batch, max_len+1) bool, True where padded (to feed as
                  key_padding_mask, so CLS/real tokens are never masked)
    """
    batch = len(token_list)
    lengths = [len(t["neuron_idx"]) for t in token_list]
    max_len = max(lengths) if lengths else 0
    seq_len = max_len + 1  # +1 for CLS

    neuron_idx = torch.zeros(batch, seq_len, dtype=torch.long)
    time_ms = torch.zeros(batch, seq_len, dtype=torch.float)
    is_cls = torch.zeros(batch, seq_len, dtype=torch.bool)
    pad_mask = torch.ones(batch, seq_len, dtype=torch.bool)

    is_cls[:, 0] = True
    pad_mask[:, 0] = False  # CLS is never padding

    for b, t in enumerate(token_list):
        n = lengths[b]
        if n > 0:
            neuron_idx[b, 1 : 1 + n] = t["neuron_idx"]
            time_ms[b, 1 : 1 + n] = t["time_ms"]
        pad_mask[b, 1 : 1 + n] = False

    return {"neuron_idx": neuron_idx, "time_ms": time_ms, "is_cls": is_cls, "pad_mask": pad_mask}


class SpikeTransformer(nn.Module):
    """
    Plain Transformer encoder over spike-event tokens for one session.

    forward() returns both the class logits and the raw attention weights
    per layer/head (needed for the attention-vs-lag analysis), so no
    hook-based extraction is required later.
    """

    def __init__(
        self,
        d_model: int = 64,
        n_heads: int = 4,
        n_layers: int = 2,
        dim_feedforward: int = 128,
        n_classes: int = 81,
        dropout: float = 0.1,
        trial_duration_ms: float = 250.0,
    ):
        super().__init__()
        self.d_model = d_model
        self.neuron_embed = SessionNeuronEmbedding(d_model)
        self.time_embed = ContinuousTimeEmbedding(d_model, max_period=trial_duration_ms)
        self.cls_token = nn.Parameter(torch.randn(d_model) * 0.02)

        self.layers = nn.ModuleList(
            [
                nn.MultiheadAttention(d_model, n_heads, dropout=dropout, batch_first=True)
                for _ in range(n_layers)
            ]
        )
        self.norms1 = nn.ModuleList([nn.LayerNorm(d_model) for _ in range(n_layers)])
        self.norms2 = nn.ModuleList([nn.LayerNorm(d_model) for _ in range(n_layers)])
        self.ffns = nn.ModuleList(
            [
                nn.Sequential(
                    nn.Linear(d_model, dim_feedforward),
                    nn.GELU(),
                    nn.Dropout(dropout),
                    nn.Linear(dim_feedforward, d_model),
                )
                for _ in range(n_layers)
            ]
        )
        self.dropout = nn.Dropout(dropout)
        self.head = nn.Linear(d_model, n_classes)

    def add_session(self, session_id: str, n_neurons: int):
        self.neuron_embed.add_session(session_id, n_neurons)

    def forward(self, session_id: str, tokens: Dict[str, torch.Tensor]):
        neuron_idx = tokens["neuron_idx"]
        time_ms = tokens["time_ms"]
        is_cls = tokens["is_cls"]
        pad_mask = tokens["pad_mask"]
        batch, seq_len = neuron_idx.shape

        neuron_part = self.neuron_embed(session_id, neuron_idx)  # (B, L, D)
        time_part = self.time_embed(time_ms)  # (B, L, D)
        x = neuron_part + time_part
        cls = self.cls_token.expand(batch, 1, self.d_model)
        x = torch.where(is_cls.unsqueeze(-1), cls.expand(-1, seq_len, -1), x)
        x = self.dropout(x)

        attn_maps = []
        for attn, norm1, norm2, ffn in zip(self.layers, self.norms1, self.norms2, self.ffns):
            attn_out, attn_weights = attn(
                x, x, x, key_padding_mask=pad_mask, need_weights=True, average_attn_weights=False
            )
            x = norm1(x + attn_out)
            x = norm2(x + ffn(x))
            attn_maps.append(attn_weights)  # (B, n_heads, L, L)

        cls_repr = x[:, 0, :]  # position 0 is always CLS (see collate_tokens)
        logits = self.head(cls_repr)  # (B, n_classes) -- flat class = row*9 + col, see data.py
        return logits, attn_maps
