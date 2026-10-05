"""
Per-head attention ablation: manually reimplements nn.MultiheadAttention's
self-attention forward pass (using its own learned weights, unmodified) so
that ONE specific head's attention weights can be overridden with uniform
attention (over non-padded keys) while every other head, and the value/
output projections, are left exactly as trained. This isolates "does this
head's LEARNED TEMPORAL PATTERN matter" from "does this head's value-content
contribution matter" -- ablating via uniform attention keeps the head
contributing value content, just with no informative weighting, unlike
zeroing the head out entirely.

nn.MultiheadAttention gives no hook to intercept one head's attention
weights inside its own forward(), hence the manual reimplementation here
(fused in_proj_weight/in_proj_bias split into q/k/v, per-head scaled-dot-
product attention, concatenate, out_proj) -- verified bit-close to
nn.MultiheadAttention's own output when no head is ablated, see
scripts/ablate_head_accuracy.py's self-test at the top of main().
"""
import torch
import torch.nn.functional as F


def multihead_attention_ablated(attn: torch.nn.MultiheadAttention, x: torch.Tensor, key_padding_mask: torch.Tensor,
                                  n_heads: int, ablate_head: int = None):
    """
    x: (B, L, D). key_padding_mask: (B, L) bool, True = ignore (padded).
    ablate_head: if not None, that head's attention weights are replaced by
      uniform attention over non-padded keys before the value-weighted sum.
    Returns attn_out: (B, L, D) -- drop-in replacement for
      attn(x, x, x, key_padding_mask=..., need_weights=True, average_attn_weights=False)[0].
    """
    B, L, D = x.shape
    d_head = D // n_heads
    W = attn.in_proj_weight  # (3D, D)
    b = attn.in_proj_bias  # (3D,)
    qkv = F.linear(x, W, b)  # (B, L, 3D)
    q, k, v = qkv.split(D, dim=-1)

    def split_heads(t):
        return t.view(B, L, n_heads, d_head).transpose(1, 2)  # (B, n_heads, L, d_head)

    q, k, v = split_heads(q), split_heads(k), split_heads(v)
    scores = torch.matmul(q, k.transpose(-2, -1)) / (d_head ** 0.5)  # (B, n_heads, L, L)
    mask = key_padding_mask[:, None, None, :]  # (B, 1, 1, L) -- broadcast over heads and query positions
    scores = scores.masked_fill(mask, float("-inf"))
    weights = torch.softmax(scores, dim=-1)  # (B, n_heads, L, L)
    weights = torch.nan_to_num(weights, nan=0.0)  # rows that are all -inf (shouldn't happen: CLS/self never padded)

    if ablate_head is not None:
        valid = (~key_padding_mask).float()  # (B, L)
        uniform = valid / valid.sum(dim=-1, keepdim=True).clamp_min(1e-8)  # (B, L)
        weights = weights.clone()
        weights[:, ablate_head, :, :] = uniform[:, None, :].expand(-1, L, -1)

    out = torch.matmul(weights, v)  # (B, n_heads, L, d_head)
    out = out.transpose(1, 2).reshape(B, L, D)  # concat heads
    out = F.linear(out, attn.out_proj.weight, attn.out_proj.bias)
    return out, weights


def forward_with_ablation(model, session_id: str, tokens: dict, ablate: dict = None):
    """
    Re-runs SpikeTransformer.forward() (src/model.py) using
    multihead_attention_ablated() in place of each layer's nn.MultiheadAttention
    call, so one (layer, head) can be ablated. Mirrors model.forward() exactly
    otherwise -- keep in sync if model.py's forward() changes.

    ablate: {layer_idx: head_idx} or None for a clean (unablated) pass -- used
      as the baseline / correctness self-test, since with ablate=None this
      must reproduce model.forward() exactly.
    """
    ablate = ablate or {}
    neuron_idx = tokens["neuron_idx"]
    time_ms = tokens["time_ms"]
    is_cls = tokens["is_cls"]
    pad_mask = tokens["pad_mask"]
    batch, seq_len = neuron_idx.shape

    neuron_part = model.neuron_embed(session_id, neuron_idx)
    time_part = model.time_embed(time_ms)
    x = neuron_part + time_part
    cls = model.cls_token.expand(batch, 1, model.d_model)
    x = torch.where(is_cls.unsqueeze(-1), cls.expand(-1, seq_len, -1), x)
    x = model.dropout(x)

    for layer_idx, (attn, norm1, norm2, ffn) in enumerate(zip(model.layers, model.norms1, model.norms2, model.ffns)):
        n_heads = attn.num_heads
        ablate_head = ablate.get(layer_idx)
        attn_out, _ = multihead_attention_ablated(attn, x, pad_mask, n_heads, ablate_head=ablate_head)
        x = norm1(x + attn_out)
        x = norm2(x + ffn(x))

    cls_repr = x[:, 0, :]
    logits = model.head(cls_repr)
    return logits
