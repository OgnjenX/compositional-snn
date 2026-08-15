# Compositional SNN: a falsifiable first experiment

This repository tests a narrow hypothesis: can an initially unstructured recurrent excitatory/inhibitory spiking network, trained only with local plasticity, form reusable color and shape representations that transfer to novel color×shape combinations?

The answer for the fixed first protocol is **no**. The network maintained its intended firing rate, but frozen population responses carried no useful factor information: held-out color and shape accuracy were at chance, and cross-condition accuracy was near zero. This is a negative result, not a scaffold or a tuned positive demonstration.

## Fixed protocol

The world has four colors × four shapes. Four diagonal combinations `(0,0)…(3,3)` are never presented while learning. Every training sample is an eight-dimensional sensory vector with one active color input and one active shape input. The learner has 160 LIF excitatory cells and 40 inhibitory cells; sensory→E and E→E weights follow trace-based STDP, while each E-cell adjusts its own threshold toward a target spike rate. There are no labels, rewards, errors, or test samples during learning.

After 900 presentations, plasticity is disabled. The code records twenty presentations of each familiar and held-out combination. Labels are then used only to fit/read out linear decoders. The protocol includes five prespecified random seeds, cross-condition decoding (train on nuisance-factor contexts and test on another), decoding of never-seen pairs, a learned-input-weight selectivity summary, response geometry, and a small lesion removing the most color-biased tenth of cells.

## Run

```bash
python3 -m pip install -e .
python3 -m compositional_snn.experiment
```

Outputs are written to `results/metrics.json`, `results/raw_results.json`, and `figures/summary.png`. The exact run and interpretation are in [REPORT.md](REPORT.md).

## Guardrails

Parameters and held-out combinations are frozen in `configs/first_experiment.json`. This repository does not sweep or select parameters after observing results. It is deliberately a small first test, not evidence that all local plasticity mechanisms cannot support compositionality.

## Layout

- `src/compositional_snn/experiment.py` — model, protocol, analyses, and figure generation
- `configs/first_experiment.json` — frozen experiment choices
- `results/` — machine-readable per-seed and raw response results
- `figures/` — generated figure
