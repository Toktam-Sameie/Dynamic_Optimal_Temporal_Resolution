"""
Tracks classification error values produced during the split-merge search.

Records are kept separate per search phase:
    - "step_1"  : random merging
    - "step2"   : progressive merging (step_2_right and step_2_left share this bucket)
    - "step_3"  : splitting

Only the error from an *accepted* bin change (a merge/split that replaced
error_prev_step) is recorded -- not every candidate that was tried.
"""

import os
import pickle


class ErrorTracker:

    STEP_NAMES = ("step_0", "step_1", "step2", "step_3")

    def __init__(self):
        self.records = {name: [] for name in self.STEP_NAMES}

    def log(self, step_name, error):
        if step_name not in self.records:
            raise ValueError(f"Unknown step name: {step_name}")
        self.records[step_name].append(error)

    def save(self, save_path):
        os.makedirs(os.path.dirname(save_path), exist_ok=True)
        with open(save_path, "wb") as f:
            pickle.dump(self.records, f)

