"""
QK-norm, no-softmax attention variant of SpikeTransformer -- see conversation
record: the goal is to compare attention values across different queries
directly, which plain softmax attention doesn't allow for two separate
reasons -- (1) softmax forces every query's weights onto a sum-to-1 simplex,
so one key's weight is never independent of what else was in that query's
row, and (2) even the raw pre-softmax score depends on each query's own
learned embedding norm, which has nothing to do with relevance. This module
removes both: Q and K are L2-normalized to unit vectors before the dot
product (a bounded cosine similarity, independent of either vector's
magnitude), scaled by a learned per-head temperature, and used AS the
attention weight directly -- no softmax at all.

Reuses SpikeTransformer's embedding front end unchanged (SessionNeuronEmbedding,
ContinuousTimeEmbedding, cls token) from src/model.py -- only the attention
sub-layer differs, so token-level input is identical to the softmax
baseline and existing extraction code (src/attention.py's
extract_attention_batch(), AttentionAccumulator, etc.) works completely
unmodified: forward() returns (logits, attn_maps) in the exact same shape
convention, attn_maps here just ARE the raw signed cosine weights (never
softmaxed) rather than a separate post-hoc extraction being needed.

Architecture note (see conversation record): default here is 4 layers x 1
head each, vs. the softmax baseline's 2 layers x 4 heads -- same total head
count, redistributed across depth instead of width, per request. Trained on
the plain 250ms (buffer_ms=0) cache to save time -- see
scripts/train_qknorm_attention.py -- so unlike the buf250 softmax runs, the
windowed-width edge-effect correction (src/attention.py's windowed
functions) won't have the buffered margin they're designed for; that's an
accepted trade-off for this pilot, not an oversight.

No key_padding -inf-then-softmax trick -- there's no softmax to hand -inf
to, so padded key positions are zeroed out of the weight directly, after
the cosine score is computed.

Attention-output scale note: softmax's weights always sum to 1, so its
weighted sum of values is bounded regardless of sequence length. Without
that, summing L bounded-but-nonzero cosine weights over L real key tokens
would let the output scale grow with L, which varies trial to trial with
how many spikes occurred -- confounding trials with more spikes against
trials with fewer for reasons unrelated to attention structure. Dividing by
the number of real (non-padded) key tokens keeps the output on a comparable
scale across trials.
"""
import math
import os
import sys

import torch
import torch.nn as nn
import torch.nn.functional as F

sys.path.insert(0, os.path.dirname(__file__))
from model import SessionNeuronEmbedding, ContinuousTimeEmbedding  # noqa: E402


class QKNormAttention(nn.Module):
    """One cosine-similarity, no-softmax attention sub-layer -- see module docstring."""

    def __init__(self, d_model: int, n_heads: int, dropout: float = 0.0, eps: float = 1e-6, init_scale: float = 10.0):
        super().__init__()
        assert d_model % n_heads == 0, "d_model must be divisible by n_heads"
        self.d_model = d_model
        self.n_heads = n_heads
        self.head_dim = d_model // n_heads
        self.eps = eps
        self.in_proj = nn.Linear(d_model, 3 * d_model)
        self.out_proj = nn.Linear(d_model, d_model)
        self.dropout = nn.Dropout(dropout)
        # One learned temperature per head, log-parameterized (always positive,
        # easy to clamp) -- same spirit as CLIP's learned logit_scale. Initialized
        # to init_scale rather than 1.0 so cosine similarities (naturally in
        # [-1, 1]) aren't squashed to a near-flat weight at the start of training.
        self.log_scale = nn.Parameter(torch.full((n_heads,), math.log(init_scale)))

    def forward(self, x: torch.Tensor, pad_mask: torch.Tensor):
        batch, seq_len, _ = x.shape
        qkv = self.in_proj(x)
        q, k, v = qkv.chunk(3, dim=-1)
        q, k, v = (t.view(batch, seq_len, self.n_heads, self.head_dim).transpose(1, 2) for t in (q, k, v))

        q = F.normalize(q, dim=-1, eps=self.eps)
        k = F.normalize(k, dim=-1, eps=self.eps)
        scale = self.log_scale.exp().clamp(max=100.0).view(1, self.n_heads, 1, 1)
        weights = scale * torch.matmul(q, k.transpose(-2, -1))  # (B, H, L, L), signed, bounded by +/-scale

        weights = weights.masked_fill(pad_mask[:, None, None, :], 0.0)
        weights = self.dropout(weights)

        n_real = (~pad_mask).sum(dim=1).clamp(min=1).to(weights.dtype)  # (B,) real (non-pad) key count per trial
        attn_out = torch.matmul(weights, v) / n_real[:, None, None, None]  # (B, H, L, Dh)
        attn_out = attn_out.transpose(1, 2).reshape(batch, seq_len, self.d_model)
        attn_out = self.out_proj(attn_out)
        return attn_out, weights


class SpikeTransformerQKNorm(nn.Module):
    """QK-norm, no-softmax version of src/model.py's SpikeTransformer -- see module docstring."""

    def __init__(
        self,
        d_model: int = 32,
        n_heads: int = 1,
        n_layers: int = 4,
        dim_feedforward: int = 64,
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
            [QKNormAttention(d_model, n_heads, dropout=dropout) for _ in range(n_layers)]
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

    def forward(self, session_id: str, tokens):
        neuron_idx = tokens["neuron_idx"]
        time_ms = tokens["time_ms"]
        is_cls = tokens["is_cls"]
        pad_mask = tokens["pad_mask"]
        batch, seq_len = neuron_idx.shape

        neuron_part = self.neuron_embed(session_id, neuron_idx)
        time_part = self.time_embed(time_ms)
        x = neuron_part + time_part
        cls = self.cls_token.expand(batch, 1, self.d_model)
        x = torch.where(is_cls.unsqueeze(-1), cls.expand(-1, seq_len, -1), x)
        x = self.dropout(x)

        attn_maps = []
        for attn, norm1, norm2, ffn in zip(self.layers, self.norms1, self.norms2, self.ffns):
            attn_out, weights = attn(x, pad_mask)
            x = norm1(x + attn_out)
            x = norm2(x + ffn(x))
            attn_maps.append(weights)  # (B, n_heads, L, L), signed, never softmaxed

        cls_repr = x[:, 0, :]
        logits = self.head(cls_repr)
        return logits, attn_maps
