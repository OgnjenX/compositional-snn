# Experiment report

## Answer first

The validated experiment does **not** support the full claim that this local-learning SNN discovered a reusable two-factor compositional representation. It produced a robust, reusable color signal, and plasticity increased color transfer across shapes. It did not produce reliable shape transfer, did not improve decoding of truly withheld conjunctions over the matched random network, did not place novel conjunctions at the predicted additive-recombination locations, and did not produce recurrent communities whose modularity exceeded a degree-preserving graph null.

This is a valid, bounded negative result for the frozen configuration—not evidence that biologically local learning in general cannot support compositionality. The network passed its mechanism checks, remained active and nondegenerate, and retained substantial sensory information.

## Frozen question and protocol

The question was whether an initially generic recurrent E/I spiking network, using only local plasticity and no label/reward signal, could learn color and shape structure that transfers to unseen color×shape combinations.

Four colors and four shapes were rendered as centered 16×16 RGB images. A noisy Poisson encoder operated directly on the 768 RGB pixel values. The learner was never given color channels, shape channels, labels, task loss, or probe feedback. The diagonal conjunctions `(0,0)`, `(1,1)`, `(2,2)`, and `(3,3)` were withheld during exposure.

Each network contained 128 excitatory and 32 inhibitory LIF neurons. Brian2 implemented pixel→E, E→E, E→I and I→E synapses, event-driven pre/post STDP on pixel→E and E→E weights, adaptive excitatory thresholds, and spike monitoring. Learning used 240 presentations of familiar conjunctions. The exact constants and five seeds (`11, 23, 37, 53, 71`) are in `configs/experiment1.json`.

Three matched conditions were run for every seed:

1. `random`: the initialized recurrent SNN was immediately frozen and evaluated.
2. `static`: it received the complete exposure stream with synaptic plasticity and intrinsic adaptation disabled, then was evaluated.
3. `plastic`: it received the identical exposure stream with STDP and threshold homeostasis active, then both mechanisms were frozen before evaluation.

Initial weights and stimulus/noise streams were matched within seed. Every condition was evaluated with 12 noisy repeats of every familiar and withheld object. scikit-learn was used only afterward.

The initial Brian2 parameterization was silent and failed the activity gate. Input drive was calibrated before the five-seed study began. No parameter was changed after scientific results were observed.

## Mechanism gates

All gates passed before the study. The quantitative record is `results/experiment1/mechanism_gates.json`.

| Gate | Measurement | Outcome |
| --- | ---: | --- |
| Recurrent excitation | postsynaptic peak increased by 1.751 mV over identical control | pass |
| Inhibition | 7 control E spikes versus 0 inhibited E spikes | pass |
| Causal STDP | Δw = +0.00607 | pass |
| Anti-causal STDP | Δw = −0.00637 | pass |
| Ordinary-run activity | quarter means 7.77, 9.59, 8.29, 4.01 Hz | pass |
| Input-weight boundary fraction | 0.0145 | pass |
| Recurrent-weight boundary fraction | 0.0556 | pass |

In the five full plastic runs, mean quarter-wise E rates were 6.90, 5.57, 6.71 and 7.26 Hz. At training end, only 0.0091 of pixel weights and 0.0640 of recurrent weights lay within 1% of either boundary, far below the predefined 0.90 pathological threshold. No seed died, exploded or saturated.

## Representation results

Values are seed means with two-sided 95% Student-t confidence intervals over the five fixed seeds. Full seed distributions are in `results/experiment1/summary.json`.

| Measure | Random | Static exposure | STDP + homeostasis |
| --- | ---: | ---: | ---: |
| Color across unseen shapes | 0.604 [0.587, 0.621] | 0.576 [0.526, 0.627] | **0.711 [0.677, 0.745]** |
| Shape across unseen colors | 0.210 [0.162, 0.257] | 0.219 [0.183, 0.256] | 0.246 [0.171, 0.321] |
| Held-out conjunction: color | 0.812 [0.717, 0.908] | 0.792 [0.731, 0.852] | 0.763 [0.748, 0.777] |
| Held-out conjunction: shape | 0.417 [0.322, 0.512] | 0.421 [0.291, 0.551] | 0.408 [0.264, 0.553] |
| Additive-recombination cosine | 0.622 [0.579, 0.665] | 0.614 [0.563, 0.664] | 0.513 [0.453, 0.572] |

Empirical label permutations, rather than an asserted 0.25 chance line, supplied the decoding nulls. In the plastic condition, color transfer was 0.711 versus a mean permutation score of 0.208 and mean per-seed 95th null quantile of 0.420. Shape transfer was 0.246 versus a 0.209 null mean and 0.392 mean 95th quantile, so it did not clear the null.

Plasticity increased color transfer by +0.107 over the paired random networks (95% CI +0.084 to +0.129) and by +0.135 over static exposure (+0.106 to +0.164). The paired shape change over random was +0.036 (−0.010 to +0.083). Held-out color was already strong in random networks and did not improve with learning; its paired change was −0.050 (−0.137 to +0.037). Held-out shape likewise showed no improvement.

## Geometry, modules and causality

For every withheld `(color, shape)` response, an additive prediction was constructed from three familiar population means, analogous to `r(B,C) + r(R,S) − r(R,C)`. Conclusions used the full 128-dimensional response, not PCA. Plasticity reduced recombination cosine by −0.109 versus paired random networks (95% CI −0.143 to −0.076). The plastic mean of 0.513 also failed the pooled permutation 95th quantile (0.958). Thus the novel responses did not support the specified additive component-recombination geometry.

Weighted greedy modularity detected 6–7 partitions per learned graph with mean modularity 0.194. Degree-preserving rewiring plus weight shuffling produced mean modularity 0.195 and mean 95th-null value 0.202; no plastic seed was significant (empirical p values 0.381, 0.524, 1.000, 0.619 and 0.429). Although activity variance within the algorithmic partitions was color-dominated, the partitions cannot be claimed as emergent neural communities because their graph structure did not exceed the null.

Consequently, no causal community-lesion result is interpreted or reported. The predefined rule requires both a graph-significant community and independently measured factor selectivity; the first condition was not met. `results/experiment1/metrics.json` records this exclusion explicitly.

## Interpretation and limitations

The SNN was healthy and learned something specific: local plasticity strengthened a color representation that transferred across shapes. But color was already easy to recover from a random projection of RGB pixels, whereas shape was not. Learning amplified this sensory asymmetry rather than discovering both reusable latent factors. On the predefined standard, factorized/compositional representation did not emerge.

This conclusion is limited to one frozen architecture, one pixel world, one STDP rule, 240 exposures and five seeds. Centered colored shapes make hue statistically simpler than form; the experiment therefore tests whether the network can overcome that asymmetry, not whether color and shape have equal sensory difficulty. Future work should be a separately specified experiment—possibly with controlled augmentation, retinotopy, inhibitory plasticity or temporal views—while retaining these baselines and gates. It should not retroactively tune this result into a positive one.

The earlier custom NumPy implementation is preserved only in Git history at commit `e0c9ab9`; its conclusion was withdrawn because reset handling disabled recurrence and LTD.
