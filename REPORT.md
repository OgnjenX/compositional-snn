# Results report: locally learning compositional SNN

## Question and prediction

We tested whether recurrent LIF neurons using only STDP and firing-rate homeostasis discover reusable color and shape structure from a synthetic compositional world. The pre-analysis prediction was that, after freezing learning, a linear decoder trained on familiar combinations would recover each factor on other contexts and on held-out combinations above the four-way chance level of 0.25. A useful factor code should also be weakened by lesioning units selected from their learned factor-biased sensory weights.

## Methods

There were 16 color×shape combinations, represented by two simultaneously active channels in an eight-channel Poisson input. `(0,0)`, `(1,1)`, `(2,2)`, and `(3,3)` were withheld throughout learning. Each of five seeded networks had 160 excitatory and 40 inhibitory LIF units. E cells received plastic sensory input and sparse plastic recurrent excitation, alongside fixed inhibition. Synapses were updated with a decaying pre/post trace rule; each E threshold was incremented locally when its spike rate exceeded the 0.09 target. Training used 900 familiar presentations, cycling familiar combinations. No supervision or reward signal enters the representation learner.

Plasticity was then frozen and every condition was sampled 20 times. Logistic regression was used solely as a post-hoc probe. Cross-condition decoding holds out one nuisance-factor slice; owing to the diagonal withholding, that slice has three target classes, while the probe retains four classes. Held-out decoding trains on all familiar samples and tests only unseen pairs. The figure's PCA is descriptive rather than a statistical test.

## Exact outcomes

Values below are mean ± sample standard deviation over the five prespecified seeds.

| Measure | Result |
| --- | ---: |
| Mean E-cell firing rate | 0.089 ± 0.004 |
| Color cross-condition accuracy | 0.032 ± 0.035 |
| Shape cross-condition accuracy | 0.028 ± 0.024 |
| Held-out color accuracy | 0.252 ± 0.042 |
| Held-out shape accuracy | 0.242 ± 0.026 |
| Held-out color after color-biased lesion | 0.255 ± 0.042 |
| Mean strongest-factor selectivity estimate | 0.293 ± 0.056 |
| Marginal factor variance estimate | 0.458 ± 0.105 |

The homeostatic component achieved its immediate dynamical target: average activity was close to 0.09. It did **not** yield a useful representation. Held-out factor decoding is indistinguishable from the four-way chance reference; lesioning does not impair it. Cross-condition scores are far below chance because the probe commonly predicts classes absent from the held nuisance-factor slice, a strong indication that responses do not share a stable factor code across contexts.

![Summary figure](figures/summary.png)

## Interpretation

For this fixed implementation and regime, the evidence rejects the intended positive claim: local trace-STDP plus threshold homeostasis was insufficient to create linearly accessible, compositional color/shape structure. The result is informative but limited. It does not establish a general impossibility for local learning, SNNs, alternative STDP variants, different sensory statistics, longer development, or structural/feedback mechanisms.

The most defensible follow-up is a separately specified comparison experiment—e.g., add inhibitory plasticity or temporally structured sensory views—while retaining the same evaluation and a matched no-plasticity control. It should not retroactively change this first protocol or relabel this negative result as factorization.
