# Revisiting "balanced learning": does treatment-aware resampling debias CATE estimation?

> **Status: closed (December 2026).** The idea is dropped. Balancing by treatment counts alone
> cannot remove confounding. Balancing by propensity does, where it helps at all, but for neural nets
> trained with minibatches, propensity-*sampled* batches never beat a propensity-*weighted* loss
> with the same weights. That held across both architectures, every confounding level, IHDP and all
> four stopping rules, and the weighted loss is cheaper. Making the batches adaptive does not change
> this: with per-example losses, any adaptive sampling rule has a weighted-loss twin with the same
> expected gradient. The only setting where batch construction can't be replaced by weighting is
> objectives computed over the whole batch (e.g. CFR's distance penalty between arms, matched-pair
> losses). That area already has close prior work (Perfect Match, Schwab et al. 2018) and was not
> pursued. Lessons kept: (i) balancing helps two-headed models such as TARNet under strong
> confounding, and (ii) only when paired with causal model selection (R-loss), not factual early
> stopping. Both are known results.

## TL;DR

1. **The original idea (`OLearner`) cannot work as a debiasing method, for a structural reason.**
   It draws equal numbers of treated and control units, *uniformly within each arm*. That changes
   P(T) but leaves p(x | t) untouched, and confounding bias comes from p(x | t=1) ≠ p(x | t=0).
   Empirically, a count-balanced T-learner is indistinguishable from the plain T-learner (or worse,
   because it throws away controls). The only real effect is on S-learners, where changing arm
   proportions reweights the shared fit and *partially* reduces bias.
2. **A small change makes it work: sample using the propensity score e(x), not T alone.** Keep a
   treated unit with probability ∝ 1 − e(x) and a control with probability ∝ e(x) ("overlap"
   rejection sampling), or resample with probability ∝ inverse propensity weights. Each resample
   is then a pseudo-RCT in which X is independent of T. On synthetic data with strong confounding this cuts
   out-of-sample √PEHE by **up to 5× (linear T-learner) and 2× (LightGBM T-learner)**.
3. **But it is not a free lunch, and on IHDP-100 it barely helps.** Rejection sampling discards
   ~70% of the units per resample (mostly controls), so with small n, mild confounding and a heavy-tailed outcome
   the extra variance outweighs the bias reduction. On IHDP the best gains came from plain bagging
   or from a weighted fit, not from balanced resampling.
4. **Novelty is limited.** The working version amounts to *costing* (cost-proportionate rejection
   sampling plus bagging; Zadrozny, Langford & Abe, 2003) applied to IPW/overlap weights (Li, Morgan &
   Zaslavsky, 2018). One finding may be worth following up: for LightGBM, bagged overlap
   *resampling* clearly beat the equivalent *weighted fit* (√PEHE 0.73 vs 1.39 at κ=3).
5. **For neural nets with minibatches (the original motivation), sampling buys nothing over
   weighting the loss.** Count-balanced batches do nothing, matching uniform batches within a few percent.
   Propensity-sampled batches help TARNet under strong confounding (~15% lower √PEHE when early-stopped,
   ~35% with the best stopping step in hindsight) but hurt an S-net and hurt on IHDP. In every case they
   perform about the same as simply weighting the loss with the same weights, which any neural network can do.
   The balancing gain is real but shows up *early* in training, and early stopping on factual
   validation loss mostly misses it.
6. **Causal model selection recovers most of that gain, but only where balancing helps.** Choosing the
   stopping step by **R-loss** on the validation split makes overlap-balanced TARNet **34% better than
   uniform** at κ=3 (√PEHE 0.70 vs 1.03, wins 95% of reps). With factual early stopping the margin is 14%.
   That recovers ~2/3 of the gap to the oracle. DR-risk selection is less reliable under strong
   confounding. Neither criterion rescues the S-net or IHDP: there, even the oracle says balancing hurts.

## Why count balancing can't remove confounding

Let the original sample come from p(x, t) = p(x | t) P(t). Uniform subsampling within arms gives

    p̃(x, t) = p(x | t) · P̃(t),   with P̃(T=1) = 0.5

so **p̃(x | t) = p(x | t)**: the covariate imbalance between arms is exactly what it was.

* **T-learner:** each arm's model is fitted to the same distribution as before, just with fewer
  control points. Bias is unchanged and variance goes up.
* **S-learner:** the shared model now sees the arms in equal proportion. That is a constant, not
  covariate-dependent, reweighting. For a linear S-learner this moves the OLS treatment coefficient
  closer to the ATE: OLS implicitly weights ATT and ATU by the *opposite* group's share
  (Słoczyński, 2022), and equalising the shares undoes that. It still doesn't correct for covariate
  shift, so the bias shrinks but doesn't vanish.

Propensity-aware sampling fixes the right thing:

* **Overlap rejection sampling.** Accept a treated unit with probability (1 − e(x)) and a control
  with probability e(x). Then p̃(x | t=1) ∝ p(x)e(x)(1−e(x)) ∝ p̃(x | t=0), so the arms are
  balanced on x, and acceptance probabilities are bounded with no extreme weights.
* **IPW resampling.** Draw with probability ∝ 1/e(x) (treated) or 1/(1−e(x)) (control),
  normalised per arm. Then p̃(x | t) = p(x) in both arms.

Under unconfoundedness τ(x) does not depend on which covariate distribution you fit on, so both
pseudo-populations target the same CATE. They differ in where a misspecified or regularised model
spends its capacity, and in which average a constant-effect model recovers: IPW gives the ATE,
overlap gives the overlap-weighted ATE (ATO).

**Mechanism check** (`results/balance_check.txt`): mean |SMD| (standardised mean difference)
between arms, averaged over 200 resamples:

| data | none | count | IPW | overlap |
|---|---|---|---|---|
| synthetic κ=2 | 0.195 | 0.202 | 0.049 | 0.046 |
| IHDP rep 1 | 0.184 | 0.196 | 0.101 | 0.086 |

## Setup

* **Learners:** S- and T-learners with RidgeCV (misspecified here) and LightGBM (100 trees,
  15 leaves, fixed hyperparameters with no tuning, to isolate the sampling effect).
* **Samplers:** `none`, `bootstrap` (plain bagging control), `count` (the original OLearner),
  `ipw`, `overlap`, plus single weighted fits `ipw-weight` and `overlap-weight`.
  50 resamples for ridge and 30 for LightGBM; predictions are averaged.
* **Propensity:** `LogisticRegressionCV` with log-loss scoring, clipped to [0.01, 0.99].
* **Synthetic data:** n=2000 train / 5000 test, d=10, X ~ N(0, I),
  logit e(x) = κ(x₁+x₂)/√2 − 1 (~27–36% treated), μ₀ nonlinear in the confounders,
  τ(x) = 1 + x₁ + 0.5·max(x₂, 0), κ ∈ {0, 0.5, 1, 1.5, 2, 3}, 20 reps each.
* **IHDP-100:** the standard Shalit et al. (2017) train/test splits, n=672 train, ~18% treated.

## Results

### Synthetic: out-of-sample √PEHE vs confounding strength

![synthetic PEHE](results/synthetic_pehe.png)

At κ = 3:

| learner | none | bagging | **count (original)** | IPW resample | overlap resample | IPW weight | overlap weight |
|---|---|---|---|---|---|---|---|
| T / ridge | 3.25 | 3.25 | **3.25** | 1.55 | 0.63 | 1.43 | 0.59 |
| T / LightGBM | 1.44 | 1.38 | **1.46** | 1.34 | **0.73** | 1.46 | 1.39 |
| S / LightGBM | 0.94 | 0.93 | **0.94** | 0.58 | 0.62 | 0.60 | 0.61 |
| S / ridge | 1.46 | 1.46 | **1.12** | 1.11 | 1.06 | 1.10 | 1.06 |

The S/ridge PEHE floor (~1.05) is the heterogeneity a linear S-learner cannot represent. Its ATE
error is the more telling number: none 1.02, count 0.39, IPW 0.12, overlap 0.15.

![synthetic ATE](results/synthetic_ate.png)

Observations:
* Count balancing tracks "no resampling" for every T-learner and for S/LightGBM. It helps only
  the linear S-learner, as the theory above predicts.
* The gain from propensity resampling grows with confounding strength. At κ=0 every method is
  equivalent, apart from bagging gains for LightGBM.
* For ridge, resampling ≈ the weighted fit, as it should be in expectation. For the LightGBM
  T-learner, **bagged overlap resampling is far better than the overlap-weighted fit** (0.73 vs
  1.39). Bagging alone doesn't explain this (bootstrap gives 1.38), so it seems to be the
  combination. Rejected points never reach the tree learner, whereas a weighted fit still lets
  low-weight points shape the splits. This deserves a closer look.
* For S/LightGBM, every resampling scheme slightly *increases* ATE error (0.07–0.10 → 0.13–0.19),
  even though PEHE improves. Duplicated points and fewer unique points shrink the effect of the T split.

### IHDP-100: paired comparison against no resampling

Between-replication variance on IHDP is huge (√PEHE ranges over an order of magnitude), so the
figure shows the **geometric-mean ratio of √PEHE to "no resampling"** over the 100 replications,
with 95% bootstrap CIs. Values below 1 are better.

![IHDP paired](results/ihdp_pehe.png)

| learner | count (original) | IPW resample | overlap resample | bootstrap bagging | best |
|---|---|---|---|---|---|
| T / ridge | 0.96 (wins 69%) | 1.25 | 0.96 (62%) | 1.09 | count ≈ overlap, tiny |
| T / LightGBM | 1.15 | 0.95 (64%) | 1.16 | **0.87 (78%)** | plain bagging |
| S / LightGBM | 1.13 | 0.94 (64%) | 1.17 | 0.97 | IPW weighted fit 0.91 |
| S / ridge | 1.01 | 0.99 | 1.03 | 1.00 | nothing matters |

Full table: `results/ihdp_paired.txt`. Raw per-replication scores: `results/ihdp.csv`.

On IHDP, overlap rejection sampling keeps ~196 of 672 units per resample (~98 of ~123 treated, but
only ~98 of ~549 controls). For flexible learners that is too little data, and the variance cost dominates. IPW resampling keeps
more points and gives small but consistent gains for LightGBM. The headline synthetic results
don't transfer, because IHDP's confounding is milder and its error is dominated by the
heavy-tailed exp() response surface rather than by covariate shift.

## Neural networks: treatment-aware minibatch sampling

The idea was originally aimed at learners without `sample_weight` support, especially neural
networks trained on minibatches. Here the resampling *is* the batch sampler
(`models/estimators/batch_sampling.py`), so no data is permanently discarded. Sampling unit i with
probability ∝ wᵢ gives the same **expected** gradient as weighting its loss by wᵢ, so
any difference between "sampled" and "weighted" comes purely from optimisation and implicit bias.
In deep learning, importance *weighting* is known to lose its effect in large networks trained for
a long time, while *resampling* does not (Byrd & Lipton, 2019). That is the hypothesis tested here.

**Setup** (`run_neural.py`):
* **Models:** TARNet (shared 2×64 ELU representation, two 2×64 outcome heads) and an S-net
  (4×64 ELU MLP on [x, t]).
* **Training:** Adam with lr 1e‑3, weight decay 1e‑4, batch 64, 4000 steps, sampled with replacement.
* **Methods:** uniform batches, count-balanced batches (half treated and half control per batch, i.e.
  the original idea), IPW- or overlap-sampled batches, and uniform batches with an IPW- or
  overlap-weighted loss.
* **Early stopping:** 30% of the training set is held out, and each method is early-stopped on its
  *own* objective (the weighted factual MSE). PEHE is logged every 100 steps.
* **Data:** the same synthetic DGP as above (20 reps per κ) and IHDP-100.

![neural synthetic](results/neural_synthetic.png)

Synthetic, out-of-sample √PEHE, early-stopped (oracle-best step in brackets):

| | κ | uniform | count batches | IPW batches | IPW loss | overlap batches | overlap loss |
|---|---|---|---|---|---|---|---|
| TARNet | 2 | 0.89 (0.72) | 0.88 (0.74) | 0.83 (0.70) | 0.81 (0.69) | 0.78 (0.53) | 0.74 (0.53) |
| TARNet | 3 | 1.07 (0.91) | 1.08 (0.89) | 1.03 (0.81) | 1.00 (0.79) | 0.92 (0.59) | 0.89 (0.58) |
| S-net | 2 | 0.33 (0.30) | 0.33 (0.30) | 0.38 (0.34) | 0.38 (0.33) | 0.42 (0.39) | 0.42 (0.38) |
| S-net | 3 | 0.42 (0.36) | 0.43 (0.37) | 0.45 (0.39) | 0.46 (0.38) | 0.47 (0.43) | 0.48 (0.42) |

The full per-κ paired ratios and win rates can be recomputed from `results/neural_synthetic.csv`.

![neural IHDP](results/neural_ihdp.png)

IHDP-100, early-stopped, geometric-mean √PEHE ratio vs uniform batches (win rate in brackets):

| | count batches | IPW batches | IPW loss | overlap batches | overlap loss |
|---|---|---|---|---|---|
| TARNet | 1.10 (22%) | 1.09 (27%) | 1.03 (35%) | 1.10 (27%) | 1.06 (31%) |
| S-net | 1.06 (35%) | 1.08 (35%) | 1.07 (30%) | 1.07 (36%) | 1.06 (38%) |

Observations:
* **Count-balanced batches do nothing, as predicted.** They matched uniform batches on the synthetic
  data (ratios 0.98–1.08) and were worse on IHDP.
* **Sampling vs weighting: no advantage for sampling.** Sampled and weighted versions track each
  other throughout training, and the weighted loss is, if anything, slightly better. With weight
  decay, early stopping and clipped propensities, the Byrd & Lipton effect doesn't show up here.
  The LightGBM result, where sampling clearly beat weighting, does not carry over to neural nets.
* **Propensity balancing helps TARNet under confounding.** The overlap version is ~15% better
  at κ = 2–3 (wins 65–85% of reps). TARNet's separate heads extrapolate across the covariate gap,
  which is exactly what balancing addresses.
* **It hurts the S-net**, which is also the best neural model by far here (0.42 vs 0.89 for the best
  TARNet at κ=3). A shared function with a small, smooth τ does not suffer much from covariate
  shift, so balancing only costs effective sample size.
* **On IHDP, every non-uniform scheme hurts by 3–10%.** Count batches hurt as much as propensity
  batches, which suggests the damage comes from oversampling the ~120 treated units (overfitting
  them) rather than from covariate rebalancing.
* **The gain is front-loaded, and validation doesn't capture it.** At κ=3, TARNet with overlap
  batches reaches √PEHE ≈ 0.70 within 100–300 steps, while the averaged uniform-batch curve stays above ≈1.0 (per-rep best step: 0.91).
  Early stopping on factual validation loss picks a much later step (median ~1100) and gives
  0.92 instead of the oracle 0.59. Factual loss is a poor proxy for PEHE, which is a known problem
  in causal model selection.

## Causal model selection for balanced training

Factual validation loss can't see counterfactual error, so I compared it with two standard causal
criteria, each computed on the validation split at every checkpoint (`run_neural.py`,
`analyze_selection.py`):

* **DR risk:** mean (τ̂(x) − φ)², where φ = μ̂₁ − μ̂₀ + t(y − μ̂₁)/ê − (1−t)(y − μ̂₀)/(1−ê) is the doubly robust pseudo-outcome.
* **R-loss:** mean ((y − m̂(x)) − (t − ê(x))·τ̂(x))², with m̂ = ê·μ̂₁ + (1−ê)·μ̂₀.

The nuisances are 5-fold cross-fitted LightGBM outcome models per arm, so no validation unit's own
outcome is used to predict for it, and ê is the logistic propensity fit on the training split.
Count-balanced batches were dropped from this round.

![model selection](results/neural_selection.png)

TARNet, synthetic data, mean out-of-sample √PEHE by stopping rule:

| κ | method | factual loss | DR risk | R-loss | oracle |
|---|---|---|---|---|---|
| 2 | uniform batches | 0.89 | 0.89 | 0.87 | 0.72 |
| 2 | overlap-sampled batches | 0.78 | 0.68 | **0.64** | 0.53 |
| 2 | overlap-weighted loss | 0.74 | 0.68 | **0.63** | 0.53 |
| 3 | uniform batches | 1.07 | 1.11 | 1.03 | 0.91 |
| 3 | overlap-sampled batches | 0.92 | 0.94 | **0.70** | 0.59 |
| 3 | overlap-weighted loss | 0.89 | 0.93 | **0.71** | 0.58 |

Paired against uniform batches (same criterion), overlap-sampled TARNet:

| κ | factual loss | DR risk | R-loss | oracle |
|---|---|---|---|---|
| 2 | 0.88 (wins 65%) | 0.76 (95%) | **0.74 (90%)** | 0.74 (100%) |
| 3 | 0.86 (80%) | 0.84 (90%) | **0.66 (95%)** | 0.65 (100%) |

All numbers, including the IPW variants and the S-net, are in `results/neural_selection.txt`.

Observations:
* **R-loss closes most of the oracle gap for balanced TARNet.** For overlap-sampled batches it
  closes 57% (κ=2) to 67% (κ=3) of the gap between factual stopping and the oracle, and
  the improvement over uniform matches the oracle's (0.66 vs 0.65 at κ=3). It barely changes the
  uniform-batch result, which is expected: a model trained on the confounded distribution has
  no good checkpoint for the criterion to find.
* **DR risk is noisier.** It helps at κ=2 but not at κ=3, where inverse-propensity terms
  with ê near the clip dominate the pseudo-outcome.
* **Sampled and weighted variants remain indistinguishable** under every criterion.
* **No help where balancing doesn't help.** For the S-net at κ ≥ 1, balanced variants are 4–30% worse
  than uniform under *every* criterion, including the oracle (all equal at κ=0). On IHDP they are 3–11% worse under every
  criterion, oracle included. So the IHDP result is not a selection failure: balancing itself
  doesn't pay off there. Causal criteria were also slightly *worse* than factual loss for the
  uniform S-net and on IHDP, where the cross-fitted LightGBM nuisances are noisier than the
  networks being selected.
* **Choosing among methods is harder than choosing a stopping step.** When R-loss picks the
  (method, step) pair jointly within TARNet, it lands on 0.83 at κ=3. That beats any uniform-batch
  TARNet (≥1.03) but is well short of 0.70, because it picks an overlap model in only 35% of reps.
  Selecting jointly across *both* architectures, the oracle always picks the S-net. R-loss does so
  75–95% of the time (√PEHE 0.38–0.55). DR risk is systematically fooled into picking TARNet at
  κ ≥ 2 (95% of reps), giving 0.80–1.10. In this DGP, the best practical pipeline is still a
  uniform S-net with factual stopping (0.30–0.42).

## Verdict

* **As originally formulated:** not a good idea. It addresses the wrong imbalance, and that is
  almost certainly why it didn't work before.
* **With propensity-aware sampling:** a sound, learner-agnostic way to apply balancing weights. It
  helps a lot when confounding is strong and the outcome model is misspecified or regularised. It
  can hurt in small samples, so it should be treated as a bias–variance knob and not a default.
* **For neural nets with minibatches specifically:** count-balanced batches are not useful.
  Propensity-sampled batches help in the setting they target (a two-headed architecture
  under strong confounding) but are not better than a one-line weighted loss. So "networks can't
  take sample weights" is not a strong motivation: they can, trivially. Sampling remains useful
  for genuinely black-box learners, as in the LightGBM result.
* **Balanced training needs causal model selection.** With R-loss stopping, overlap-balanced
  TARNet goes from 14% to 34% better than uniform under strong confounding, about the oracle's margin.
  Balancing plus factual early stopping is the wrong combination: it gives up most of the benefit.
* **As a research contribution:** thin by itself (costing + IPW/overlap weights are known;
  balancing representations such as CFR/Shalit et al. 2017 and weighted variants
  such as Johansson et al. are close relatives). Angles that could make it interesting:
  1. Why bagged rejection sampling beats weighted fits for tree ensembles (the LightGBM T result),
     and whether that holds across DGPs and real benchmarks.
  2. **Balancing + R-loss selection as a package.** R-loss recovers ~2/3 of the oracle gain for
     balanced TARNet. Open questions: whether this holds for other two-headed or representation
     models (CFR, DragonNet) and real benchmarks, and how to make *joint* selection across methods
     and architectures reliable (it currently trails the oracle badly).
  3. Tempering between count/overlap/IPW (accept ∝ (1−e)^α) chosen by validation, to trade bias for variance.
  4. Combining resampling with doubly robust pseudo-outcomes (DR-learner) instead of S/T-learners.

## Caveats

* Model-selection nuisances are a single LightGBM configuration; better nuisances would likely
  help DR risk most.
* One synthetic data-generating process, fixed hyperparameters (one small architecture for the neural nets), and a logistic propensity model that is
  correctly specified in the synthetic case. JOBS/TWINS/NEWS were not run, because the data isn't in the repo.
* **Bug found along the way in the existing benchmark (now fixed in `main.py`):** `LogisticRegressionCV`
  with its default (accuracy) scoring picks C ≈ 1e‑4 on imbalanced data like IHDP, giving an essentially
  constant propensity (0.176–0.188). With `main.py`'s settings this happened in 9 of the first 10 IHDP replications
  (sd of control IPW weights ≈ 0.003, vs 0.16–0.19 after the fix). It affected every model whose propensity comes from
  `_get_classifier('lr')`: the `*-ipw` baselines with `--ipw lr`, and DML / DR-learner / X-learner with `--ebm lr`
  (both defaults). The fix is `scoring='neg_log_loss'`. On the first 10 IHDP replications, test ATE error went from 0.64 to 0.48 for `lr-ipw`
  and from 0.70 to 0.45 for `dr`. PEHE was essentially unchanged. Results produced with the old code for
  those models should be rerun. A second bug, also fixed: `--em lr-ipw` always crashed (`_get_regressor` did not recognise it).

## Reproduce

```bash
cd experiments/revisit
python run_synthetic.py                      # ~25 min on 4 cores
python run_ihdp.py --data_path <dir with ihdp_npci_1-100.{train,test}.npz>
python balance_check.py <same dir>
# first neural round (results/neural_*.csv) was run before count batches were dropped
# model-selection round (current run_neural.py: no count batches, logs DR risk / R-loss)
python run_neural.py --dataset synthetic --reps 20 -o results/neural_sel_synthetic.csv
python run_neural.py --dataset ihdp --data_path <dir> --reps 100 -o results/neural_sel_ihdp.csv
python analyze_selection.py > results/neural_selection.txt
python plots.py
```
Dependencies: numpy, pandas, scikit-learn, lightgbm, matplotlib, joblib, torch (CPU is fine; no econml needed).
