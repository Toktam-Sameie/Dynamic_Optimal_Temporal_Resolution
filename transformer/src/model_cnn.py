"""
CNN baseline for the attention-vs-lag comparison (see conversation record:
"how do we extract a temporal scale from a CNN/RNN the way attention gives
one for free from the Transformer").

Unlike src/model.py's SpikeTransformer, this operates directly on the dense
(n_trials, n_neurons, n_time) spike-count array SessionData.spikes already
is -- no tokenization needed, a CNN just wants a regular time axis with
neurons as input channels.

Architecture: a stack of 1D residual conv blocks over the time axis
(neurons as channels), symmetric ("same") padding so every timestep can see
both past and future context -- deliberately NON-causal, matching
SpikeTransformer's unmasked full self-attention (see model.py), so the CNN
and Transformer are looking at a fair, equally-unrestricted amount of
context. Contrast with src/model_rnn.py's SpikeLSTM, which is deliberately
causal -- see that module's docstring for why.

Two predictions come out of the same shared linear head, applied at two
different feature vectors:
  - step_logits: the head applied at every single timestep's features --
    this is what enables a genuine query-time-resolved lag profile when
    poking (src/poking.py), the CNN analog of attention's per-query
    attention row.
  - main_logits: the head applied to the time-mean-pooled features -- the
    trial-level decision used for train/val/test accuracy, comparable to
    SpikeTransformer's CLS-token readout (a learned pooling there; a fixed
    mean-pool here, simplicity over sophistication since pooling strategy
    isn't the object of study).
Both are supervised with the same per-trial label (see scripts/train_cnn.py:
loss = CE(main_logits) + aux_weight * mean_t CE(step_logits[:, t])) since no
per-timestep ground truth exists -- the aux loss just pushes every timestep's
readout toward being informative on its own, which is what poking then
measures the temporal structure of.
"""
import torch
import torch.nn as nn


class SpikeCNN(nn.Module):
    def __init__(
        self,
        n_neurons: int,
        d_model: int = 64,
        n_layers: int = 4,
        kernel_size: int = 9,
        n_classes: int = 81,
        dropout: float = 0.1,
    ):
        super().__init__()
        assert kernel_size % 2 == 1, "kernel_size must be odd for symmetric 'same' padding"
        self.d_model = d_model
        self.input_proj = nn.Conv1d(n_neurons, d_model, kernel_size=1)
        self.blocks = nn.ModuleList(
            [
                nn.Sequential(
                    nn.Conv1d(d_model, d_model, kernel_size, padding=kernel_size // 2),
                    nn.GELU(),
                    nn.Dropout(dropout),
                )
                for _ in range(n_layers)
            ]
        )
        self.norms = nn.ModuleList([nn.GroupNorm(1, d_model) for _ in range(n_layers)])
        self.dropout = nn.Dropout(dropout)
        self.head = nn.Linear(d_model, n_classes)

    def forward(self, spikes: torch.Tensor):
        """
        spikes: (B, n_neurons, n_time) float tensor of spike counts.
        Returns (main_logits, step_logits):
          main_logits: (B, n_classes)
          step_logits: (B, n_time, n_classes)
        """
        h = self.input_proj(spikes)  # (B, d_model, T)
        for block, norm in zip(self.blocks, self.norms):
            h = norm(h + block(h))
        h = self.dropout(h)  # (B, d_model, T)

        step_logits = self.head(h.transpose(1, 2))  # (B, T, n_classes)
        pooled = h.mean(dim=-1)  # (B, d_model) -- global average pool over time
        main_logits = self.head(pooled)  # (B, n_classes)
        return main_logits, step_logits
