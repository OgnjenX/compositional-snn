# Compositional structure in locally learning SNNs

This repository asks which biologically local learning principles let a recurrent spiking network discover multiple reusable factors from raw sensory experience—without labels, reward, task loss or probe feedback.

Brian2 implements all LIF dynamics, E/I recurrence, sensory synapses, STDP, inhibitory plasticity, intrinsic adaptation and spike monitoring. Objects are rendered as 16×16 RGB images and encoded directly into pixel-derived Poisson spikes. scikit-learn, scipy and networkx are used only after every learning mechanism is frozen.

## Experiment history

### Experiment 1 — established baseline

Ordinary pair-STDP plus threshold homeostasis strengthened color transfer but did not reliably learn reusable shape, improve withheld conjunctions, or create recurrent modules above graph nulls. It remains intact in:

- `configs/experiment1.json`
- `results/experiment1/`
- `REPORT_EXP1.md`

### Experiment 2 — 2×2 local-mechanism factorial

Experiment 2 compared baseline STDP against heterosynaptic afferent-resource competition, Vogels-style local I→E plasticity, and their combination using paired seeds.

**Result:** none produced more balanced reusable factors. Competition did not improve shape transfer and reduced shape-selective variance and additive held-out prediction. Inhibitory plasticity changed 97.5% of I→E weights but left the representation close to baseline. The combination inherited the competition result. See `REPORT_EXP2.md`.

The invalid pre-Brian2 custom loop exists only in Git history at `e0c9ab9`; its conclusion remains withdrawn.

## Reproduce

```bash
uv sync --extra test

# Experiment 1
uv run python -m compositional_snn.run

# Experiment 2: gates, sealed simulation, then post-hoc analysis
uv run python -m compositional_snn.experiment2_run --phase validate
uv run python -m compositional_snn.experiment2_run --phase simulate
uv run python -m compositional_snn.experiment2_run --phase analyze
```

The Experiment 2 simulator completes and health-checks all A/B/C/D × five-seed networks before analysis code is loaded. Exact dependencies are locked in `uv.lock`; `.python-version` pins Python and `.venv` is repo-local.

## Repository map

- `src/compositional_snn/model.py`, `run.py`, `validation.py` — Experiment 1
- `src/compositional_snn/experiment2_model.py` — factorial Brian2 mechanisms
- `src/compositional_snn/experiment2_run.py` — gated simulation, artifacts and paired statistics
- `src/compositional_snn/experiment2_analysis.py` — additive models, variance/subspaces, directed structural and functional graph nulls
- `src/compositional_snn/world.py` — shared raw-pixel compositional world
- `tests/` — neural mechanism and synthetic-analysis tests

Every experiment directory contains frozen responses, learned/checkpoint weights, activity and health statistics, seed metrics, summaries and figures.
