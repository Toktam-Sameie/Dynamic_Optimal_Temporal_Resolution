"""
Thin dataset wrapper around one cached (spikes, row_labels, col_labels) .npz
file produced by scripts/preprocess.py. Kept independent of any DL framework
for now so it can be unit-tested without importing torch.

Labels are the absolute Gabor grid (row, col) position, each 0..8 -- see
scripts/preprocess.py module docstring for how these are recovered from the
9 raw "location group" folders and pooled.
"""
from dataclasses import dataclass

import numpy as np


@dataclass
class SessionData:
    spikes: np.ndarray       # (n_trials, n_neurons, n_time) int8
    row_labels: np.ndarray   # (n_trials,) int64, Gabor grid row 0..8
    col_labels: np.ndarray   # (n_trials,) int64, Gabor grid col 0..8
    session_id: str
    region: str
    n_neurons: int
    n_row_classes: int = 9
    n_col_classes: int = 9
    t0_ms: float = 0.0
    # ^ time (ms since Gabor stimulus onset) that spikes[..., 0] represents.
    # 0.0 for the standard 250ms trial-only cache (scripts/preprocess.py's
    # default CURRENT_SLICE). Negative when scripts/preprocess.py was run
    # with --buffer-ms > 0 -- e.g. t0_ms=-50.0 for a 50ms pre/post buffer
    # pulled from the raw previous_stim/next_stim segments (see conversation
    # record and preprocess.py's module docstring on the edge-effect fix).
    # spike_index i corresponds to actual time (i + t0_ms); see
    # src/model.py's spikes_to_tokens(t0_ms=...) for where this gets applied.

    @classmethod
    def load(cls, cache_path: str) -> "SessionData":
        d = np.load(cache_path, allow_pickle=True)
        return cls(
            spikes=d["spikes"],
            row_labels=d["row_labels"],
            col_labels=d["col_labels"],
            session_id=str(d["session_id"]),
            region=str(d["region"]),
            n_neurons=int(d["n_neurons"]),
            t0_ms=float(d["t0_ms"]) if "t0_ms" in d.files else 0.0,  # old caches predate this field
        )

    def combined_labels(self) -> np.ndarray:
        """Flat class = row*n_col_classes + col, 0..80. See src/model.py:
        SpikeTransformer uses one 81-way head over this, not two 9-way heads.
        Recover (row, col) from a predicted class c via divmod(c, n_col_classes).
        """
        return self.row_labels * self.n_col_classes + self.col_labels

    def subset(self, indices: np.ndarray) -> "SessionData":
        return SessionData(
            spikes=self.spikes[indices],
            row_labels=self.row_labels[indices],
            col_labels=self.col_labels[indices],
            session_id=self.session_id,
            region=self.region,
            n_neurons=self.n_neurons,
            n_row_classes=self.n_row_classes,
            n_col_classes=self.n_col_classes,
            t0_ms=self.t0_ms,
        )
