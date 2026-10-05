"""
RNN (LSTM) baseline for the attention-vs-lag comparison -- see
src/model_cnn.py's docstring for the shared design rationale (dense spikes
input, shared per-timestep readout head for poking, aux per-timestep loss).

Hand-rolled LSTM cell (NOT nn.LSTM/nn.LSTMCell), stepped manually in a
Python loop, so the forget-gate activations are a first-class, directly
returned quantity instead of being fused/opaque inside a cuDNN kernel --
needed for the forget-gate memory-timescale metric
(scripts/extract_forget_gate.py, see conversation record: "the forget gate
is a model-internal, input-conditioned signal, closer in spirit to
attention than a poking-style external probe"). nn.LSTMCell's fused gates
could be recovered by manually slicing its weight_ih/weight_hh into the
[i, f, g, o] blocks it uses internally, but computing them explicitly here
is more transparent and avoids depending on that internal-layout
convention.

Deliberately CAUSAL (unidirectional, only ever sees the past) -- unlike
SpikeTransformer's unmasked full self-attention and SpikeCNN's symmetric
"same" padding, both non-causal. This is a disclosed asymmetry, not an
oversight: it's what makes the forget-gate timescale interpretable as "how
long is genuinely-past information remembered" (see conversation record),
and it matches the convention in the RNN-timescale-diversity literature
this comparison is meant to sit next to. The trade-off is that SpikeLSTM
sees strictly less context than the other two architectures at any given
timestep -- worth stating explicitly in the paper, not hidden.

Cost note: the Python-level loop over T timesteps (up to 750 for
buffer-ms=250 caches) is much slower per epoch than the vectorized
Transformer/CNN training, especially on CPU (this project trains on CPU
only -- see transformer-project-sandbox-memory-limit /
train.sbatch's GPU-incompatibility note). Expect buf250 RNN runs to need
either fewer epochs, a longer sbatch time limit, or training on the
un-buffered (T=250) cache first to validate the approach cheaply.
"""
import torch
import torch.nn as nn


class SpikeLSTM(nn.Module):
    def __init__(
        self,
        n_neurons: int,
        d_model: int = 64,
        n_classes: int = 81,
        dropout: float = 0.1,
    ):
        super().__init__()
        self.d_model = d_model
        self.input_proj = nn.Linear(n_neurons, d_model)
        # One combined Linear producing all 4 gates' pre-activations at
        # once (input, forget, candidate, output -- the same [i, f, g, o]
        # convention nn.LSTMCell uses internally), so forward() can return
        # the forget gate separately instead of only the fused (h, c).
        self.gates = nn.Linear(d_model + d_model, 4 * d_model)
        # Forget-gate bias init to +1 (Jozefowicz et al. 2015): at
        # initialization sigmoid(1)~0.73 instead of sigmoid(0)=0.5, i.e. the
        # untrained cell defaults to REMEMBERING rather than a coin-flip --
        # standard fix for training LSTMs on long sequences (T=750 here).
        # Without this, a first real run test-accuracy stayed at chance and
        # the forget gate barely moved off ~0.5 even after training (see
        # conversation record) -- consistent with vanishing gradient into
        # the gates over a 750-step unrolled recurrence.
        with torch.no_grad():
            self.gates.bias[d_model:2 * d_model].fill_(1.0)
        self.dropout = nn.Dropout(dropout)
        self.head = nn.Linear(d_model, n_classes)

    def forward(self, spikes: torch.Tensor, return_gates: bool = False):
        """
        spikes: (B, n_neurons, n_time) float tensor of spike counts.
        Returns (main_logits, step_logits[, forget_gates]):
          main_logits:  (B, n_classes) -- the LAST timestep's readout. Valid
                        as "the" trial-level decision only because the model
                        is causal: by construction h_{T-1} has already
                        integrated the entire trial, unlike SpikeCNN where
                        no single timestep sees the whole (bidirectional)
                        context so a pooled readout is used instead.
          step_logits:  (B, n_time, n_classes)
          forget_gates: (B, n_time, d_model), only if return_gates=True --
                        per-unit, per-timestep forget-gate activation in
                        (0, 1); see scripts/extract_forget_gate.py for how
                        this becomes a memory-timescale number.
        """
        B, n_neurons, T = spikes.shape
        x = self.input_proj(spikes.transpose(1, 2))  # (B, T, d_model)

        h = x.new_zeros(B, self.d_model)
        c = x.new_zeros(B, self.d_model)
        step_logits = []
        forget_gates = [] if return_gates else None

        for t in range(T):
            z = self.gates(torch.cat([x[:, t, :], h], dim=-1))
            i, f, g, o = z.chunk(4, dim=-1)
            i, f, o = torch.sigmoid(i), torch.sigmoid(f), torch.sigmoid(o)
            g = torch.tanh(g)
            c = f * c + i * g
            h = o * torch.tanh(c)
            h = self.dropout(h)
            step_logits.append(self.head(h))
            if return_gates:
                forget_gates.append(f)

        step_logits = torch.stack(step_logits, dim=1)  # (B, T, n_classes)
        main_logits = step_logits[:, -1, :]
        if return_gates:
            return main_logits, step_logits, torch.stack(forget_gates, dim=1)
        return main_logits, step_logits
