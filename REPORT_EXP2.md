# Experiment 2 report: local competition and inhibitory plasticity

## Answer first

**None of the tested mechanisms caused the SNN to discover more balanced and reusable latent factors than ordinary pair-STDP.** Heterosynaptic competition, inhibitory plasticity, and their combination all passed their mechanistic gates and produced healthy networks, but none reliably improved cross-condition shape decoding. Competition actually reduced shape-related single-neuron variance and degraded additive held-out prediction. Inhibitory plasticity changed almost every I→E weight yet left the representation close to baseline. The combination largely inherited the competition-only outcome.

Competition produced a mean +0.083 increase in held-out shape recovery, but this isolated effect is not evidence of factorization: its exact paired sign-flip p was 0.0625 with five seeds, only two seeds clearly exceeded their own permutation thresholds, cross-shape transfer did not change, and additive geometry worsened.

This is a bounded negative factorial result. It does not rule out synaptic competition or inhibitory plasticity generally; it says that these frozen local implementations, in this sensory world and training regime, did not solve the multiple-factor problem.

## Relationship to Experiment 1

Experiment 1 is preserved unchanged in `REPORT_EXP1.md`, `configs/experiment1.json`, and `results/experiment1/`. Experiment 2 retained its 4×4 pixel world, diagonal withholding, neuron count, excitatory plasticity, duration, seeds and evaluation structure.

During outcome-blind calibration, the Experiment 1 E→I weight did not generate inhibitory spikes in the full-size Experiment 2 network, so a Vogels rule could not operate. E→I strength was increased from 0.75 to 2.40 mV for **all four Experiment 2 arms**. This was chosen only from E/I firing and inhibitory-weight engagement, before any factor metric was computed. Condition A is therefore the paired Experiment 2 baseline, not a byte-identical rerun of Experiment 1; Experiment 1 is not reinterpreted by the revised additive test or Experiment 2 baseline.

## Frozen factorial protocol

All arms used 128 excitatory and 32 inhibitory Brian2 LIF neurons, raw 16×16 RGB Poisson input, plastic pixel→E and E→E pair-STDP, intrinsic threshold homeostasis, 240 familiar-object presentations, 12 frozen evaluation repeats, and seeds `11, 23, 37, 53, 71`.

| Arm | Afferent competition | I→E plasticity |
| --- | --- | --- |
| A baseline | no | no |
| B competition | yes | no |
| C inhibitory | no | yes |
| D combined | yes | yes |

Initial excitatory weights/connectivity, object order, image noise and Poisson streams were paired within seed. The simulator completed and health-checked all 20 networks before importing diagnostic analysis code.

Competition was a soft postsynaptic resource rule applied after each presentation. For each E neuron, the sum of incoming pixel weights was pulled 12% toward its initialization budget. This uses only weights converging on that neuron; no factor identity or population objective enters the rule.

I→E plasticity used decaying local inhibitory-pre and excitatory-post traces. Inhibitory presynaptic events weakened inhibition in the absence of recent E firing and strengthened it when paired with sufficient postsynaptic activity, with 0.1–5.0 mV bounds. No labels, reward or probe signal entered either mechanism.

## Mechanism and health gates

The configuration was frozen only after every gate passed:

| Check | Measurement |
| --- | ---: |
| Recurrent E postsynaptic effect | +1.751 mV |
| Inhibitory suppression | 7 control spikes → 0 inhibited spikes |
| Excitatory STDP causal / anti-causal | +0.00607 / −0.00637 |
| Resource error before / after competition | 0.0462 / 0.000278 |
| Weights increased / decreased by competition | 62.8% / 37.2% |
| iSTDP paired / pre-only Δw | +0.000733 / −0.000480 mV |

In the full runs, mean E rates were 5.57, 4.84, 5.57 and 4.84 Hz for A–D; mean I rates were 1.56, 1.22, 1.57 and 1.22 Hz. Plastic I→E weights changed in 97.5% of synapses in C and D, with mean changes +0.0238 and +0.0182 mV. All neurons were active, no rate exceeded the predefined 150 Hz ceiling, and no run was classified unhealthy.

At development end, the largest lower-bound fractions were 0.012 for input weights and 0.052 for E→E weights; upper-bound fractions were zero. Mean effective inputs per E neuron remained approximately 206 (pixel), 9.3 (E→E), and 11.4 (I→E). Complete statistics—lower/upper fractions, mean, variance, effective inputs and strong-input counts at 0/25/50/75/100%—are in `simulation_records.json` and every raw seed archive.

## Primary outcomes

The table gives means across the five paired seeds. Every seed value and its empirical permutation threshold is in `results/experiment2/summary.json` and `metrics.json`.

| Measure | A baseline | B competition | C inhibitory | D combined |
| --- | ---: | ---: | ---: | ---: |
| Color across unseen shapes | 0.724 | 0.733 | 0.740 | 0.729 |
| Shape across unseen colors | 0.264 | 0.264 | 0.264 | 0.261 |
| Held-out color | 0.754 | 0.738 | 0.767 | 0.725 |
| Held-out shape | 0.412 | 0.496 | 0.412 | 0.496 |
| Additive prediction correlation | 0.622 | 0.533 | 0.623 | 0.532 |
| Additive prediction R² | 0.652 | 0.585 | 0.649 | 0.582 |

Color transfer exceeded empirical nulls in every arm. Shape transfer did not: means were 0.261–0.264 while mean per-seed 95th permutation thresholds were 0.395–0.409.

### Paired changes versus A

Two-sided t intervals describe the five paired seed differences; exact sign-flip p values have minimum attainable two-sided resolution 0.0625.

| Effect | B − A | C − A | D − A |
| --- | ---: | ---: | ---: |
| Δ color cross | +0.010 [−0.054, +0.074] | +0.017 [−0.001, +0.035] | +0.006 [−0.049, +0.061] |
| Δ shape cross | 0.000 [−0.017, +0.017] | 0.000 [−0.006, +0.006] | −0.003 [−0.017, +0.012] |
| Δ held color | −0.017 [−0.038, +0.005] | +0.013 [−0.011, +0.036] | −0.029 [−0.059, 0.000] |
| Δ held shape | +0.083 [+0.012, +0.154] | 0.000 [−0.018, +0.018] | +0.083 [−0.012, +0.178] |
| Δ additive correlation | −0.089 [−0.106, −0.072] | +0.001 [−0.004, +0.005] | −0.090 [−0.109, −0.071] |
| Δ additive R² | −0.066 [−0.081, −0.052] | −0.003 [−0.006, 0.000] | −0.070 [−0.083, −0.057] |

The exact sign-flip p for B's held-shape change and all four consistent competition-related geometry degradations was 0.0625. No primary shape-transfer effect approached reliability. The B×C factorial interaction was near zero for shape cross, held shape and additive geometry; color cross interaction was −0.021 [−0.038, −0.004], exact p 0.0625.

## Improved additive factor model

For each frozen network, a multivariate model `r(c,s) = μ + α(c) + β(s)` was fitted only to the 12 familiar condition means and used to predict the four withheld means. Metrics used the full 128-dimensional population.

The model predicted held-out responses better than condition-shuffled fits in every arm. For A, actual correlation was 0.622 versus a null mean 0.160 and mean null 95th percentile 0.444; actual R² was 0.652 versus null mean −0.707 and null 95th percentile 0.204. This revised Experiment 2 baseline is not a reinterpretation of Experiment 1 because both the E→I calibration and geometry test differ.

The mechanistic question is relative improvement. Competition reduced correlation by about 0.09 and R² by 0.07 in both B and D. Inhibitory plasticity left them effectively unchanged. Thus neither mechanism improved recombination; competition damaged it.

## Neurons and population subspaces

Single-neuron variance was partitioned into color, shape and interaction components on the first half of frozen trials.

| Measure | A | B | C | D |
| --- | ---: | ---: | ---: | ---: |
| Mean color variance fraction | 0.580 | 0.579 | 0.580 | 0.578 |
| Mean shape variance fraction | 0.255 | 0.229 | 0.255 | 0.229 |
| Color-dominated neurons | 0.802 | 0.814 | 0.811 | 0.814 |
| Shape-dominated neurons | 0.170 | 0.134 | 0.161 | 0.131 |
| Color/shape subspace overlap | 0.316 | 0.320 | 0.317 | 0.321 |

Competition changed mean shape variance by −0.026 [−0.032, −0.019] and the combined arm by −0.026 [−0.030, −0.021]. It therefore moved the representation away from a balanced mixture. Inhibitory plasticity produced no meaningful shift. Subspace overlap was essentially unchanged, and cross-condition decoding showed that the remaining shape variance was not a reusable shape code.

## Structural and functional assemblies

Structural analysis retained the directed E→E graph while producing nulls: directed edge swaps preserved in/out degree, iterative row/column scaling approximately restored in/out strength, and only then was `(W + Wᵀ)/2` used for weighted modularity. Each network used 100 nulls. Observed mean modularity was 0.191–0.193 versus null means 0.207–0.210; no seed was significant (empirical p 0.90–1.00).

Functional graphs used the strongest 15% of positive correlations between condition-response profiles. Observed mean modularity was 0.281–0.288 versus null means 0.438–0.462; every empirical p was 1.00. Algorithmic partitions could be labelled descriptively, but neither structural nor functional evidence supports real factor-selective assemblies beyond matched nulls.

## Causal eligibility

Lesions were not justified. No added-mechanism arm produced reliable shape transfer or a structural/functional factor assembly above its null. Color-dominated neurons were already abundant in the paired baseline, so selecting them would not test whether either added principle created coexistence of multiple factors. The exclusion is recorded per seed in `metrics.json`.

## Interpretation

The direct answer is **none**:

- Heterosynaptic competition constrained resources and changed activity, but it did not improve reusable shape coding and reduced both shape-selective variance and additive prediction quality.
- Inhibitory plasticity engaged robustly at the synaptic level but was representationally almost inert at this learning rate and duration.
- Their combination showed no helpful interaction and largely reproduced the competition-only degradation.

The isolated held-shape increase under competition is best described as a narrow decoding change, not compositional factorization. It lacks aligned cross-transfer, geometry, selectivity, subspace, assembly and causal evidence.

With only five seeds, interval and exact-test resolution are coarse. This result should guide, not settle, mechanism theory. Under the predefined plan, no further hyperparameter search was performed and optional temporal-prediction Experiment 2b was not folded into this experiment.

## Seed-level primary values

| Arm | Seed | Color cross | Shape cross | Held color | Held shape | Additive corr. | Additive R² |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| A | 11 | 0.715 | 0.257 | 0.750 | 0.625 | 0.640 | 0.649 |
| A | 23 | 0.708 | 0.312 | 0.771 | 0.375 | 0.589 | 0.642 |
| A | 37 | 0.750 | 0.250 | 0.729 | 0.333 | 0.646 | 0.669 |
| A | 53 | 0.708 | 0.250 | 0.750 | 0.438 | 0.585 | 0.669 |
| A | 71 | 0.736 | 0.250 | 0.771 | 0.292 | 0.650 | 0.629 |
| B | 11 | 0.764 | 0.264 | 0.729 | 0.646 | 0.546 | 0.594 |
| B | 23 | 0.771 | 0.292 | 0.771 | 0.458 | 0.509 | 0.570 |
| B | 37 | 0.701 | 0.264 | 0.729 | 0.438 | 0.568 | 0.607 |
| B | 53 | 0.736 | 0.257 | 0.708 | 0.479 | 0.505 | 0.585 |
| B | 71 | 0.694 | 0.243 | 0.750 | 0.458 | 0.540 | 0.572 |
| C | 11 | 0.743 | 0.264 | 0.750 | 0.625 | 0.636 | 0.643 |
| C | 23 | 0.701 | 0.312 | 0.771 | 0.375 | 0.592 | 0.640 |
| C | 37 | 0.764 | 0.250 | 0.771 | 0.354 | 0.646 | 0.664 |
| C | 53 | 0.736 | 0.250 | 0.771 | 0.417 | 0.591 | 0.668 |
| C | 71 | 0.757 | 0.243 | 0.771 | 0.292 | 0.651 | 0.629 |
| D | 11 | 0.757 | 0.264 | 0.729 | 0.646 | 0.539 | 0.587 |
| D | 23 | 0.757 | 0.292 | 0.771 | 0.458 | 0.513 | 0.560 |
| D | 37 | 0.708 | 0.250 | 0.688 | 0.458 | 0.567 | 0.601 |
| D | 53 | 0.729 | 0.257 | 0.688 | 0.438 | 0.503 | 0.589 |
| D | 71 | 0.694 | 0.243 | 0.750 | 0.479 | 0.540 | 0.570 |
