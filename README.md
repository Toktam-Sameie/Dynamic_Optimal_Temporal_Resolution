# Integration-Split

Code for **Integration-Split** (formerly *Split-Merge*): an optimization framework that learns a
time-varying partition of population spike trains from held-out decoding performance, plus the
analyses (decodability, entropy, signal/noise autocorrelation, linear vs. nonlinear models) and
the attention-based Transformer model used in the paper.

## Layout

```
integration_split/          shared library
  core.py                   the Integration-Split algorithm (split/merge steps, pipeline)
  data_generation_utils.py  helpers shared by the data-generation scripts
  *_utils.py                helpers shared by each analysis family
data_generation/<dataset>/  build trial tensors (Data.npz) from Allen Neuropixels / 2-photon / IBL
experiments/<dataset>/      run Integration-Split on one region/session/class group
  gabors/ natural_scenes/ drifting_gratings/   fixed-neuron runs (+ *_track_error variants)
  two_photon/ ibl/ gpu/                        additional datasets / GPU implementation
analysis/
  decodability/<dataset>/             time-resolved stimulus decodability
  entropy/<dataset>/                  response entropy
  signal_noise_correlation/<dataset>/ signal & noise multivariate autocorrelation
  linear_nonlinear/<dataset>/         linear vs. nonlinear models of population dynamics
transformer/                spike-token Transformer (src/ = models & attention analysis, scripts/ = train/plot)
```

`<dataset>` is one of `gabors`, `natural_scenes`, `drifting_gratings`, `two_photon`, `ibl`.

## Running

Each script has a matching `.sh` (submits a sweep) and `.sbatch` (one SLURM job). Run them from the
script's own folder, e.g.

```bash
cd experiments/gabors
bash integration_split_fixed_neurons.sh
```

* **Data location:** scripts read and write under `$BIGDATA` (default `~/bigdata`).
  Set `export BIGDATA=/path/to/data` to change it.
* **SLURM:** set your e-mail in the `#SBATCH --mail-user` lines and point
  `source $HOME/my_env/bin/activate` to your environment. Logs go to `./logs/`.
* Experiment scripts pass their run settings (classifier, hyperparameters, labels) to the shared
  algorithm with `integration_split.core.configure(...)` before starting the run.
* Transformer: `transformer/cache`, `transformer/checkpoints` and `transformer/results` are expected
  as (symlinked) data folders.

## Requirements

`pip install -r requirements.txt`
