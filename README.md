# controllability-pain-reanalysis

[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.25431894.svg)](https://doi.org/10.5281/zenodo.25431894)

Code, fit summaries and figures for the paper:

> Hakimjavadi, A., & Baselizadeh, A. (2026). *Controllability, precision and block structure in pain ratings: a reanalysis of Habermann and Büchel (2025) with the authors' code and data* [Manuscript submitted for publication].

The paper reanalyses Habermann, M., & Büchel, C. (2025). Controllability changes pain perception by increasing the precision of expectations. *Nature Communications, 16*, 10113. https://doi.org/10.1038/s41467-025-66038-7

We thank Marie Habermann and Christian Büchel for making their data and code public. This repository contains only our own code; the original data and code are downloaded from the authors' repositories.

## What the reanalysis does

1. Refits the published precision-change and mean-shift models and a family of variants that separate the two differences between them (C/P means, and the number of rating SDs).
2. Compares the variants by trial-level PSIS-LOO and by leave-one-session-out cross-validation, with and without per-session offsets.
3. Simulates both cross-validation schemes in a design with two blocks per condition, for differences in means and in SDs.
4. Estimates the group-level P − C difference in within-block rating SD, with model-free checks.
5. Computes how much a difference in SD can shift mean ratings through the 0 to 100 bounds of the scale.

## Installation

Python 3.12 was used. PyStan 3 needs a C++ toolchain (Linux or macOS; on Windows use WSL).

```bash
git clone https://github.com/AliBaselizadeh/controllability-pain-reanalysis.git
cd controllability-pain-reanalysis
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
python get_data.py          # downloads the two behavioural files into data/
```

For the validation fit of the authors' own models, download their code archive (https://doi.org/10.12751/g-node.1qbf71, MIT licence) into `original_code/` and run `python convert_syntax.py` to write current-syntax copies to `models_conv/`.

## Files

| File | Purpose |
|---|---|
| `models_flex/flex.stan` | Generalised model: `shared_cp`, `sigma_mode` (1, 2 or 3 SDs), `lik` (0 normal, 1 censored, 2 truncated) |
| `models_flex/flex_cv.stan` | Same, with a training mask for held-out trials |
| `models_flex/flex_cv2.stan` | Same, with an optional per-participant, per-session offset |
| `models_flex/flex_cv2_tau25.stan` | Session-offset model with a half-normal(0, 25) prior on the offset SD (sensitivity) |
| `convert_syntax.py`, `fit_orig.py` | Convert the authors' Stan files to current syntax and fit them (validation) |
| `chains.py` | Chain splitting for PyStan 3 output; split R-hat and bulk and tail ESS over all parameters |
| `fit_real.py` | Full-data fits and PSIS-LOO for variants W, M, PU, MU and F |
| `cv_session.py` | First leave-one-session-out run |
| `cv2.py`, `cv2_compare.py` | Leave-one-session-out with and without session offsets; per-trial and per-block scores; participant-level standard errors |
| `fit_block.py` | Full-data fits of W1B and MU1B; group-level summaries |
| `sim/block_drift_mechanism.py` | Simulation of trial-level against block-level cross-validation for mean differences |
| `sim_sd/sd_sim2.py` | Same for SD differences (Supplementary Table S2, Fig. S1); seed 20261216 |
| `robust/withinblock_sd.py`, `robust/floor_check.py` | Model-free within-block SDs with bootstrap; floor-effect check |
| `robust/bound_mean_shift.py` | Mean C − P difference produced by an SD difference through the scale bounds |
| `make_figs.py` | Figures 1 to 4 (written to `figures/`) |
| `audit/verify_numbers.py` | Independent recomputation of the reported numbers from the data and stored fits |
| `fits_v21/*.jsonl` | Summaries, with convergence diagnostics, of every fit reported in the paper |

## Order of runs

Run from the repository root.

```bash
python fit_orig.py 2 prec_change_dyn mean_shift_dyn
python fit_real.py 2 W0 M0 PU0 MU0 F0 W1 M1 PU1 MU1 F1
python fit_real.py 1 W0 M0 PU0 MU0 F0 W1 M1 PU1 MU1 F1
python cv2.py 2 PU1B W1B MU1B PU1 W1 MU1
python cv2.py 1 PU1B W1B MU1B PU1 W1 MU1
python fit_block.py 2 W1B MU1B ; python fit_block.py 1 W1B MU1B
STANFILE=models_flex/flex_cv2_tau25.stan TAG=_tau25 python fit_block.py 2 W1B
python sim/block_drift_mechanism.py
cd sim_sd && python sd_sim2.py 4000 && cd ..
python robust/withinblock_sd.py ; python robust/bound_mean_shift.py ; python robust/floor_check.py
python make_figs.py
python audit/verify_numbers.py
```

Each leave-one-session-out model takes 20 to 60 minutes per study on two CPU cores. httpstan caches about 1 GB per fit under `~/.cache/httpstan`; clear it between runs if disk space is short.

## Software versions

PyStan 3.14.0 (httpstan 4.17.0, Stan 2.39.0), ArviZ, NumPy, pandas, SciPy, matplotlib.

## Licence

MIT for the code in this repository. The original data (Habermann, M. (2025). *Controllability changes pain perception by increasing the precision of expectations (Data)*. G-Node. https://doi.org/10.12751/g-node.fpwjn2) are licensed CC BY-NC-SA 4.0 and are not redistributed here. Fit summaries, tables and figures in `fits_v21/`, `models_flex/`, `robust/`, `sim/`, `sim_sd/` and `figures/` that are derived from these data are shared under the same licence (CC BY-NC-SA 4.0). The original code (https://doi.org/10.12751/g-node.1qbf71) is MIT-licensed.
