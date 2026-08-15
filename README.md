# Compositional structure in a locally learning SNN

This repository asks whether an initially generic recurrent spiking network can learn reusable color and shape structure from a compositional visual world using only local biologically plausible plasticity—without labels, task reward, or probe feedback.

The model uses Brian2 for LIF excitatory/inhibitory dynamics, pixel→E input, recurrent E→E/E→I/I→E connectivity, pair-based STDP, intrinsic firing-rate adaptation, and spike monitoring. Stimuli are rendered 16×16 RGB objects; the SNN receives raw pixel spike rates, not factor one-hot channels. scikit-learn is imported only after learning is frozen, for diagnostic probes.

The earlier custom-loop experiment is retained in Git history at commit `e0c9ab9`; it is not present in the current tree and its conclusion is withdrawn because reset handling disabled recurrence and LTD.

## Reproduce

```bash
uv sync --extra test
uv run python -m compositional_snn.run
```

The command runs mechanism gates first. The three-condition, five-seed experiment begins only after recurrence, inhibition, bidirectional STDP, activity/homeostasis, and weight non-saturation checks pass. Exact dependencies are locked in `uv.lock`, Python is pinned by `.python-version`, and execution uses the repo-local `.venv`.

## Protocol

- Four colors × four shapes rendered into raw RGB pixels; diagonal conjunctions are withheld during unsupervised exposure.
- Matched random, exposure-without-plasticity, and STDP+homeostasis conditions.
- All synaptic and intrinsic adaptation frozen before evaluation.
- Two-shape-vs-two-shape color transfer and two-color-vs-two-color shape transfer, with every class present and empirical permutation nulls.
- Separate held-out conjunction probes, full-space additive recombination tests, weighted community detection, variance-based community semantics, and conditional physical lesions with matched random lesions.
- Fixed seeds and configuration in `configs/experiment.json`; boundary collapse aborts the run as pathological. Baselines share initial weights and matched stimulus/noise streams within each seed.

Results, learned weights, responses, checkpoint weights, firing-rate distributions, figures, and the interpretation report are stored under `results/` and `REPORT.md`.
