# Lab Plan: Reproducing "Dropout: A Simple Way to Prevent Neural Networks from Overfitting"

**Course:** CSC14005, Machine Learning, Course Project (Practical part)
**Paper:** Srivastava, Hinton, Krizhevsky, Sutskever, Salakhutdinov. *JMLR* 15(56):1929-1958, 2014
**Team size:** 2 | **Reproduction scope:** Core ("cốt lõi")
**Owners of this document:** Member A and Member B (both work on the lab part)

---

## 0. Summary of decisions

| Topic | Decision |
|---|---|
| Scope | **Core**: reproduce the paper's main comparison (same network with vs. without dropout) on MNIST and CIFAR-10. Replace the other experiments with self-designed supplementary analyses taken from the paper's own sweeps. |
| Why "core" (state this in the report) | The main comparison (same network with vs. without dropout) is cheap enough to repeat with several seeds, while the skipped experiments (ImageNet, TIMIT, SVHN extra split) need data or compute the team does not have. The skipped experiments are replaced by self-designed analyses (Section 2.4), as the spec allows. |
| Methods compared | Baseline without dropout vs. the paper's full dropout recipe, **plus** ablation arms (L2, max-norm, dropout+L2, dropout+max-norm) so the effect of dropout is not confounded with max-norm, momentum, and learning rate. |
| Datasets | **Must:** MNIST (MLP), CIFAR-10 (ConvNet). **Optional third:** CIFAR-100 (2 required + 1 optional = your intended 2-3 datasets, all from the authors' page). **Not scheduled:** SVHN (standard 73K training split only), kept as a post-deadline extension. **Dropped:** ImageNet, TIMIT (paid LDC licence, Kaldi preprocessing), Reuters, Alternative Splicing, SVHN "extra" split. |
| Implementation | Re-implement the core in PyTorch (rated higher by the rubric). Time-box (max 2 hours, as in M0) an attempt to run the authors' original code (Deepnet / cudamat). If it runs, compare its outputs with yours and list the differences (spec 1.2.1); if not, document why. |
| Compute | Free-tier GPU (Colab/Kaggle T4 class) is enough once training length is scaled down. Checkpoint and resume everything. |
| Time limit | **Under 2 weeks**: 12 working days of planned work (Days 1-12), Day 13 as buffer and freeze, Day 14 left as untouched submission reserve. Training length, tuning budget and overlap of GPU jobs with coding are set to fit this (Sections 3 and 4). Two members work in parallel tracks (Section 4.3). |
| Work split | Both members work on the lab. **Member A:** core module + MNIST + supplementary analyses. **Member B:** setup/infrastructure + data pipelines + CIFAR. Each reviews the other's milestones (Section 4.3). Milestone days and gates are the same as for a single worker. |
| Fairness rule | Each arm gets its own validation-based hyperparameter tuning with an **equal trial budget**. The test set is touched once per final run. |

### Why the compute concern is smaller than it looks

Most of the paper's datasets are small: MNIST has 60K training images, CIFAR-10/100 have 50K each. The expensive parts are ImageNet (1.2M images), TIMIT, and the SVHN "extra" split. All three are skipped. The real compute cost in the paper is training length (e.g. 1 million weight updates for MNIST), which is scaled down and documented as a deviation.

---

## 1. Paper reference numbers (the ground truth to compare against)

All numbers are test error in %, from the JMLR paper.

| Experiment | Setting | Paper's result |
|---|---|---|
| MNIST, Table 9 | 784-1024-1024-2048-10, ReLU | L2: 1.62; L2+L1 (end of training): 1.60; L2+KL-sparsity: 1.55; max-norm: 1.35; dropout+L2: 1.25; dropout+max-norm: 1.05 |
| MNIST, Table 10 | 2 hidden layers x 1024, Bernoulli dropout, p=0.5 hidden, p=0.8 input, 10 seeds | 1.08 +/- 0.04 |
| MNIST, Table 2 | assorted architectures | standard NN 1.60; dropout NN (ReLU, 3x1024) 1.25; + max-norm 1.06; 2x8192 + max-norm 0.95 |
| CIFAR-10, Table 4 | 3 conv + 2 FC, no augmentation | max-pool, no dropout 15.60; dropout in FC only 14.32; dropout in all layers 12.61 |
| CIFAR-100, Table 4 | same architecture | no dropout 43.48; dropout in FC only 41.26; dropout in all layers 37.20 |
| SVHN, Table 3 (reference only, not scheduled) | 3 conv + 2 FC | no dropout 3.95; FC only 3.02; all layers 2.55 |

**Qualitative claims worth testing (Section 7 of the paper):**
- Test error vs. retention probability p is flat for roughly 0.4 <= p <= 0.8 (Fig. 9a).
- Dropout helps most at a "sweet spot" dataset size; no gain at ~100-500 samples (Fig. 10).
- Monte-Carlo averaging of ~50 sampled nets matches weight scaling (Fig. 11).
- Dropout nets take roughly 2-3x longer to train (Conclusion).
- Dropout on linear regression is equivalent in expectation to a ridge-like penalty with Gamma = diag(X^T X)^(1/2) (Section 9.1).

---

## 2. Experiment design

### 2.1 Arms and seeds

| Dataset | Model | Arms | Seeds |
|---|---|---|---|
| MNIST | MLP 784-1024-1024-2048-10, ReLU | (a) none, (b) L2, (c) max-norm, (d) dropout+L2, (e) dropout+max-norm | 5 each |
| MNIST (headline pair) | MLP 784-1024-1024-10 | none vs. dropout+max-norm (paper's Table 10 setting) | 10 each |
| CIFAR-10 | 3 conv + 2 FC | (a) none, (b) dropout in FC layers only, (c) dropout in all layers | 3 each |
| CIFAR-100 (optional) | same | none vs. all-layer dropout | 2 each |
| SVHN (not scheduled) | same | none vs. all-layer dropout | 1-2 each, only after the deadline |

Report **mean +/- std over seeds**, not a single run.

### 2.2 Recipe details taken from the paper (Appendix B)

**MNIST**
- 60K train / 10K test; hold out 10K of train for validation.
- Tune on validation, then retrain on train+validation and evaluate on test.
- p = 0.5 for hidden units, p = 0.8 for input units.
- Final momentum 0.95, max-norm c = 2, ReLU units.
- Paper trained for 1M weight updates and found early stopping unnecessary with dropout.

**CIFAR-10 / CIFAR-100**
- 50K train / 10K test; 5K of train held out for validation, then merged for final training.
- Preprocessing: global contrast normalization per colour channel (subtract channel mean), then ZCA whitening.
- No data augmentation.
- Architecture: 3 conv layers (96, 128, 256 filters, 5x5 kernels, stride 1), each followed by 3x3 max-pooling at stride 2, then 2 FC layers of 2048 units, all ReLU.
- Retention probabilities p = (0.9, 0.75, 0.75, 0.5, 0.5, 0.5) from input to top.
- Max-norm c = 4, momentum 0.95.

**SVHN (not scheduled; reference only)**
- Same architecture and dropout rates.
- Inputs normalized to zero mean, unit variance.
- Use only the standard training split to stay within compute.

### 2.3 Details the paper does NOT specify (log each guess in `DEVIATIONS.md`)

- Learning-rate values and schedule (paper says only "high, decaying"; for dropout nets it advises 10-100x the baseline's rate)
- Batch size
- Weight initialization
- Convolution padding
- ZCA epsilon
- Exact position of dropout relative to pooling layers
- How the six p-values map onto layers (my reading: each p applies to the input of one of the six weight layers; this is an interpretation, flag it as such)
- Number of epochs corresponding to "1M updates" at your batch size

### 2.4 Supplementary analyses (replace the non-core experiments)

1. **Retention-probability sweep on MNIST** (paper Fig. 9a): train and test error vs. p. This is the bias-variance link for the report.
2. **Dataset-size sweep on MNIST** (paper Fig. 10): sizes 100, 500, 1K, 5K, 10K, 50K, with and without dropout.
3. **Monte-Carlo averaging vs. weight scaling** (paper Fig. 11): evaluation only, nearly free.
4. **Optional:** autoencoder feature and sparsity histograms (paper Figs. 7-8); good visuals for the video part.

---

## 3. Compute budget

Rough estimates for a free-tier T4-class GPU. **Re-benchmark at M3 and M6 and revise.** Check current Colab/Kaggle limits.

| Item | Scaled setting | Rough cost |
|---|---|---|
| MNIST MLP, per run | ~60-100 epochs, whole dataset preloaded on GPU | a few minutes |
| MNIST total (25 runs + 10-seed pair + tuning) | | a few GPU-hours |
| CIFAR-10 ConvNet, per run | ~60-80 epochs, mixed precision | ~20-40 min |
| CIFAR-10 total (9 runs + short-run tuning) | | ~6-10 GPU-hours |
| Supplementary sweeps | small MLPs | ~2-3 GPU-hours |

**Fitting the 2-week limit**
- Tuning uses **short proxy runs** (MNIST ~15-20 epochs, CIFAR ~25-30 epochs) with a small, equal number of trials per arm (suggested: 8 on MNIST, 6 on CIFAR). Final runs use the full scaled epoch budget.
- GPU jobs run in the background while the members write code and docs for the next stage (see the overlap plan in Section 4).
- Use two sessions in parallel, one per member's account (e.g. Colab for one, Kaggle for the other): **A's session runs MNIST and supplementary jobs, B's session runs all CIFAR jobs**, so CIFAR finals and MNIST/supplementary jobs never queue behind each other. Both accounts write to the same shared results folder.
- Epoch counts are reduced from the paper's 1M updates; record this in `DEVIATIONS.md` as the main scale-down.

**Survival rules for disconnecting sessions**
- Checkpoint and resume every run.
- Write each run's result to a JSON file on Drive.
- Make the launcher idempotent, keyed by a hash of the config, so a restart skips finished runs.
- Log with Weights & Biases (encouraged by the spec) or CSV.

---

## 4. Milestones with verification gates (14-day calendar, 12 planned working days)

Planned work: Days 1-12. Day 13 = buffer, clean-environment test and freeze. Day 14 = submission reserve, no planned work. Milestone names (M0-M9) are unchanged; only the dates, the overlap of GPU jobs with coding, and the split of work between the two members (Section 4.3) are new. Map Day 1 to a real calendar date in M0 and check that Day 14 falls on or before the Moodle deadline; if the deadline is earlier, shorten the buffer, not the gates.

### 4.1 Calendar overview

| Day | Member A (core + MNIST) | Member B (setup + data + CIFAR) | GPU running in background |
|---|---|---|---|
| 1 | M0: draft `EXPERIMENT_PLAN.md` and thresholds; start M1 (agree the `Dropout` / max-norm function signatures with B) | M0: repo, pinned `requirements.txt`, `ENVIRONMENT.md`, launcher skeleton, W&B; extract `.pbtxt` hyperparameters; 2-hour Deepnet time-box; both freeze the plan | - |
| 2 | Finish M1 (module + unit tests + regression check); M3 MNIST sanity | M2 MNIST loader (split, saved indices, checks) handed to A early in the day; review A's M1 tests; start CIFAR GCN + ZCA code | M3 sanity runs (A's session) |
| 3 | Launch M4 MNIST tuning; review B's CIFAR pipeline | M2 CIFAR pipeline (GCN + ZCA, 45K/5K split, checks); build the ConvNet from A's tested layers | MNIST tuning (short proxy runs, A's session) |
| 4 | Pick MNIST configs; launch M5 MNIST finals | CIFAR smoke test (5 epochs, parameter count logged) | MNIST finals (A's session) |
| 5 | Check MNIST gate; hand B the MNIST lessons (test-time scaling, max-norm axis) | Launch M4 CIFAR tuning | CIFAR tuning (short proxy runs, B's session) |
| 6 | Cross-check the CIFAR config choice (validation only); draft the M7 sweep scripts | Pick CIFAR configs; launch M6 CIFAR finals | CIFAR finals (B's session) |
| 7 | Finish M7 scripts and start sweeps; start M8 tables/mapping on MNIST results | Monitor CIFAR finals; start M8 mapping for data, ZCA and ConvNet code | CIFAR finals (B's session) + sweeps (A's session) |
| 8 | M7 sweeps finish; M8 code-to-paper mapping (layers, max-norm, training loop) | Monitor CIFAR finals; list the implementation details the paper omits | CIFAR finals continue; sweeps |
| 9 | Check CIFAR gate together with B; optional CIFAR-100 on A's session | Check CIFAR gate; rerun failed or diverged runs (reruns on Day 9 only) | reruns / CIFAR-100 |
| 10 | M8: MNIST and supplementary tables and deviation explanations | M8: CIFAR tables and deviation explanations | optional extras only |
| 11 | M8: ablation evidence, cross-review B's explanations; evidence list for limitations | M8: design rationale, cross-review A's explanations; figures and data for the video part; evidence list for strengths | - |
| 12 | M9: README with exact commands, `run_all` script | M9: folder layout, `CONTRIBUTIONS.md`, AI declaration, archive | - |
| 13 | Buffer: fix whatever the clean test finds; final freeze with B | Buffer: clean-environment reproduction test from the README alone; final freeze with A | - |
| 14 | Submission reserve (no planned work) | Submission reserve (no planned work) | - |

### 4.2 Decision checkpoints (protect the deadline)

| End of day | If this is not true... | Do this |
|---|---|---|
| 2 | M1 tests not passing | Drop the inverted-dropout variant and Monte-Carlo mode for now; keep the paper's weight-scaling dropout and max-norm; finish the rest later |
| 4 | MNIST finals not launched | Reduce MNIST seeds 5 -> 3 and skip the 10-seed headline pair until later |
| 6 | CIFAR finals not launched | Reduce CIFAR seeds 3 -> 2 and cut CIFAR-100/SVHN completely |
| 9 | CIFAR gate not passed | Stop launching new runs; spend Days 9-11 explaining the deviation (this is rubric-valid per Section 1.2.3 of the spec) rather than chasing the paper's number |
| 11 | Report tables incomplete | Drop optional analyses and bonus; finish the required comparison only |

Each checkpoint is checked by the member who owns that track at the end of the day and confirmed by the other member. The launch checkpoints (Days 4 and 6) take priority over writing tasks for both members.

### 4.3 Team roles and handoffs (team of 2, both on the lab)

Both members work on the practical part, in two parallel tracks that meet at M8-M9. Milestone names, days and gates are unchanged; this section only says who does what.

| Track | Member | Owns |
|---|---|---|
| Core + MNIST | **Member A** | M1 core module, tests and theory check; M3; M4 (MNIST); M5; M7; the MNIST and supplementary parts of M8; README commands and `run_all` (M9). GPU session A: MNIST and supplementary jobs. |
| Setup + data + CIFAR | **Member B** | M0 setup (repo, requirements, `ENVIRONMENT.md`, launcher, W&B, authors'-code time-box); M2; M4 (CIFAR); M6; CIFAR-100 if run; the CIFAR parts of M8; folder layout, `CONTRIBUTIONS.md`, AI declaration and archive (M9). GPU session B: all CIFAR jobs. |

**Lead and reviewer per milestone** (the reviewer reruns the gate checks independently)

| Milestone | Lead | Reviewer | What the reviewer checks |
|---|---|---|---|
| M0 | B (setup), A (plan draft) | both | Both sign the frozen plan, thresholds and test-set rule before any test-set run |
| M1 | A | B | Reads the tests and the `Dropout` / max-norm code; runs the test suite on B's own session |
| M2 | B | A | Reruns the overlap, class-balance and whitening checks |
| M3 | A | B | Reproduces the p = 1 equivalence and the timing |
| M4 | A (MNIST), B (CIFAR) | the other | No test-set access in any trial log; equal trial counts per arm |
| M5 | A | B | Gate check against the thresholds frozen in M0 |
| M6 | B | A | Gate check; parameter count; mapping of the six p-values to layers |
| M7 | A | B | Qualitative shape of each sweep |
| M8 | A (MNIST + supplementary), B (CIFAR) | each other | Every deviation has a causal explanation or a documented unknown |
| M9 | A (README, `run_all`), B (layout, logs, archive) | each other | B runs the clean-environment test from A's README alone |

**Handoffs**

| When | From to | Item |
|---|---|---|
| Day 1 | A to B | `Dropout` / max-norm function signatures, so B can plan the ConvNet |
| Day 1 | B to A | Repo, config format, launcher skeleton, shared results folder |
| Day 2 | B to A | MNIST loader and saved split (needed for M3) |
| Day 2 | A to B | Tested `Dropout` and max-norm (M1 gate), needed for the ConvNet |
| Day 5 | A to B | MNIST gate lessons (test-time scaling, input dropout off, max-norm axis) before CIFAR tuning |
| Day 9 | both | Joint decision on the CIFAR gate (Section 4.2) |
| Day 10 | each to the other | Draft tables for cross-review |
| Day 11 | A and B to the video part | Own plots and data only; the paper's numbers re-plotted, never paper images |
| Day 12 | A to B | README for the clean-environment test |
| Day 13 | B to A | Clean-test result and list of fixes |

**Working rules**
- **Git:** one branch per track, merged on Days 2, 5, 9 and 12. A writes `configs/mnist_*`, B writes `configs/cifar_*`, so configs and results do not conflict.
- **Oral exam:** both members must be able to explain every component. At the M1, M2 and M6 gates the reviewer gives the lead a short walkthrough of the component in their own words; note it in the lab notebook.
- **Cover rule:** the launcher is idempotent and keyed by config hash, so either member can rerun or take over the other's job. If a member is unavailable for a day, the other takes the urgent GPU jobs first.
- **Contributions:** keep `CONTRIBUTIONS.md` updated at the end of Days 4, 9 and 12 with tasks and completion % per member; the report's grading uses it.

### M0: Scope and setup (Day 1)

**Lead / reviewer:** B for setup, A for the plan draft; both sign the freeze

**Deliverables**
- [ ] Repo with pinned `requirements.txt`
- [ ] `EXPERIMENT_PLAN.md`: arms, seeds, and pass thresholds **frozen before any test-set run**
- [ ] `DEVIATIONS.md` started (first entry: reduced training length and short-run tuning)
- [ ] Hyperparameters extracted from the five `.pbtxt` model files on the authors' page (open them in a text editor; they may hold the authors' exact settings)
- [ ] Authors' Deepnet code: **time-box to 2 hours** (not 1 day), document the outcome and move on; if it runs, keep its outputs for a side-by-side comparison with your implementation
- [ ] `ENVIRONMENT.md`: GPU model, Python and library versions, dataset sources and preprocessing (spec 1.2.1 asks for hardware and software versions)
- [ ] Day 1 mapped to a real date; Day 14 checked against the Moodle deadline
- [ ] `CONTRIBUTIONS.md` started: tasks and estimated completion % for the lab part (feeds the report's task-assignment section)

**Gate:** a toy job runs on GPU; the plan is committed.

### M1: Core module and unit tests (Days 1-2)

**Lead / reviewer:** A / B

**Deliverables**
- [ ] `Dropout` layer: Bernoulli mask, keep-probability p, weight scaling at test time (the paper's method)
- [ ] Inverted-dropout variant (what modern frameworks do)
- [ ] Max-norm projection on each unit's incoming weight vector
- [ ] Momentum ramp and learning-rate decay
- [ ] Monte-Carlo evaluation mode

**Unit tests**
- [ ] Mask mean is approximately p
- [ ] Expected training-time output approximately equals test-time output (paper Fig. 2)
- [ ] Eval mode is deterministic
- [ ] After every optimizer step, each unit's incoming weight norm is <= c
- [ ] Dropped units receive zero gradient
- [ ] p = 1 reproduces the baseline exactly under the same seed
- [ ] Weight-scaling and inverted-dropout variants agree (with appropriate learning-rate and initialization scaling)

**Theory check:** verify paper Section 9.1 numerically. Dropout on linear regression should match the ridge-like closed form with Gamma = diag(X^T X)^(1/2), within Monte-Carlo error.

**Gate:** all tests pass and the regression check matches.

### M2: Data pipelines (Days 2-3)

**Lead / reviewer:** B / A

**Deliverables**
- [ ] MNIST loader with 50K/10K train/validation split (Day 2)
- [ ] CIFAR GCN + ZCA pipeline with 45K/5K split (Day 3)
- [ ] Split indices saved to disk

**Checks**
- [ ] Class balance per split
- [ ] No train/validation overlap
- [ ] Whitened covariance approximately identity
- [ ] A few images plotted before and after preprocessing

**Gate:** all checks pass.

### M3: MNIST sanity (Day 2)

**Lead / reviewer:** A / B

**Checks**
- [ ] A single batch can be overfit to ~0 loss
- [ ] Baseline reaches roughly 97-98% validation accuracy within a few epochs
- [ ] p = 1 equivalence holds on real data
- [ ] Per-epoch timing measured

**Gate:** no pipeline bugs; the epoch budget is chosen from the measured timing.

### M4: Hyperparameter tuning (Day 3 for MNIST, Day 5 for CIFAR)

**Lead / reviewer:** A (MNIST) and B (CIFAR) / the other member

**Method:** random search per arm on the validation set only, using short proxy runs and **equal trial counts across arms** (suggested: 8 on MNIST, 6 on CIFAR). Log every trial.

**Gate:** one chosen config per arm; zero test-set access so far.

### M5: MNIST final runs (Days 4-5)

**Lead / reviewer:** A / B

**Method:** retrain on all 60K for a fixed number of epochs, evaluate on test once per run. Launch Day 4, check results Day 5.

**Suggested gate (set your own thresholds in M0, before running)**
- [ ] Paper's ordering holds: none/L2 > max-norm > dropout+L2 > dropout+max-norm
- [ ] Absolute errors within about +/-0.2 pp of the paper's values (allow a wider band, e.g. +/-0.3 pp, because training is much shorter than the paper's 1M updates; decide this in M0)

**If the gate fails, check**
- Weight scaling actually applied at test time
- Input dropout switched off at test time
- Max-norm applied along the wrong dimension
- Learning rate too low for the dropout arms
- Training too short (dropout nets converge more slowly)

### M6: CIFAR-10 (Days 4-9)

**Lead / reviewer:** B / A

**Steps:** 5-epoch smoke test (Day 4), print and log the parameter count, short-run tuning (Day 5), final runs launched Day 6, gate check Day 9. Reruns of failed or diverged runs happen on Day 9 only.

**Suggested gate**
- [ ] Ordering none > FC-only dropout > all-layer dropout
- [ ] All-layer dropout beats no dropout by at least about 1.5 pp
- [ ] Absolute errors within about +/-1.5 pp of the paper's (a wider band such as +/-2 pp is reasonable given the shortened training; decide in M0)

**Optional (only if Day 9 gate passes):** CIFAR-100, reusing the pipeline. SVHN is cut from this schedule.

### M7: Supplementary analyses (Days 7-8)

**Lead / reviewer:** A / B

A drafts the scripts on Day 6 and finishes them on Day 7 while B's CIFAR finals run; the sweeps run on A's session so they never queue behind CIFAR.

**Gate:** each sweep reproduces the paper's qualitative shape:
- [ ] Error roughly flat for 0.4 <= p <= 0.8
- [ ] No gain from dropout at 100-500 samples
- [ ] Monte-Carlo average approaches weight scaling around k = 50

If time is tight, run items 1-3 of Section 2.4 with 2 seeds each and skip the autoencoder visualizations.

### M8: Comparison and code analysis (Days 7-11)

**Lead / reviewer:** A (MNIST + supplementary) and B (CIFAR) / each other

Start with the MNIST results on Day 7 (code-to-paper mapping can be written before CIFAR finishes); finish the tables and explanations Days 10-11. A writes the MNIST and supplementary parts, B the CIFAR parts, and each cross-reviews the other's explanations on Day 11.

**Deliverables**
- [ ] Tables of paper vs. ours with relative deviation for every number
- [ ] A causal explanation per deviation (epochs, unstated settings, library versions, seeds, hardware)
- [ ] Mapping table: paper equation / section -> class / function in your code
- [ ] "What if removed" evidence from your own arms (no max-norm, no momentum ramp, p = 1)
- [ ] List of implementation details the paper omits (Section 2.3 above)
- [ ] Design rationale: one or two sentences per technical choice (why weight scaling, why max-norm, why a decaying learning rate, why the momentum ramp), as spec 1.2.2 requires
- [ ] Evidence list for the report's Section 1.1.3: at least 2 strengths and at least 2 limitations, each backed by one of your runs
- [ ] Figures and data exported for the video part (Day 11); these are plots of **your own** results with the paper's numbers re-plotted, never images copied from the paper (spec 1.3)

**Gate:** every deviation above your tolerance has an explanation backed by an experiment or a documented unknown.

### M9: Packaging (Days 12-13)

**Lead / reviewer:** A (README, `run_all`) and B (layout, logs, archive) / each other

**Deliverables**
- [ ] README with exact commands
- [ ] One `run_all` script
- [ ] Folder layout required by the spec: `Source/`, `README.md`, `requirements.txt` (plus `Manim/`, `Report.pdf`, `url.txt` from the other parts)
- [ ] AI-tool usage declaration
- [ ] `CONTRIBUTIONS.md` finalized (task list and completion % per member)
- [ ] Submission archive named `MSSV1_MSSV2`; checkpoints excluded; if larger than 25 MB, upload to Drive and submit a public link
- [ ] `ENVIRONMENT.md` and seeds list included in the README

**Gate (Day 13):** from a clean environment (run by the member who did not write the README, using the README alone), one MNIST config reproduces within tolerance of your logged result. Bitwise equality on GPU is not guaranteed; state this in the report. Day 14 stays free as submission reserve.

---

## 5. Mapping to the rubric (practical part)

| Rubric item (Section 1.2) | Where it is covered |
|---|---|
| 1.2.1 Reproduction (scope, scale, datasets, setup, seeds) | Sections 0-3; M0, M2-M6 |
| 1.2.1 Seeds fixed and logged | M0 plan; every run's JSON log |
| 1.2.1 Tracking tool / automatic data loading (encouraged) | W&B or CSV; torchvision loaders |
| 1.2.2 Code components vs. paper equations | M1 unit tests, M8 mapping table |
| 1.2.2 Details the paper does not state | Section 2.3, `DEVIATIONS.md` |
| 1.2.2 What happens if components are modified or removed | Ablation arms (Section 2.1), M8 |
| 1.2.3 Side-by-side results and relative deviation | M5, M6, M8 tables |
| 1.2.3 Plausible explanations for differences | M8 gate |
| 1.2.1 Hardware and software versions recorded | `ENVIRONMENT.md` (M0) |
| 1.2.1 Compare against original code if available | M0 time-box, M8 comparison |
| 1.2.2 Rationale for technical design choices | M8 design-rationale deliverable |
| Report: task assignment and completion % | Section 4.3 roles and handoffs, `CONTRIBUTIONS.md` (M0, M9) |
| Submission format (archive name, 25 MB rule) | M9 |
| 1.2.4 Bonus (max 1 point) | Section 6 |

---

## 6. Bonus ideas (maximum 1 point)

*With the 2-week limit, treat bonus work as Day 9-11 filler only. Pick at most one low-cost item (the timing measurement or Fashion-MNIST), and only if the Day 9 gate has passed. One member leads it and the other reviews; the timing measurement fits B's CIFAR session, Fashion-MNIST fits A's MNIST session.*

- **Training-time cost:** measure the paper's 2-3x claim as epochs or wall-clock time to a target validation error.
- **Multiplicative Gaussian noise:** compare with Bernoulli dropout (paper Section 10 / Table 10).
- **Ablations:** separate the contributions of max-norm, momentum, and learning rate.
- **A dataset outside the paper:** Fashion-MNIST is nearly free to add.
- **A violated assumption:** label noise or extremely small data; this also feeds the limitations section (1.1.3) of the report.

---

## 7. Cut list if time runs short

Under the 2-week schedule, SVHN is already cut and CIFAR-100 is optional. Drop in this order:
1. Bonus experiments
2. CIFAR-100 (and SVHN)
3. Autoencoder feature / sparsity visualizations
4. The 10-seed MNIST pair
5. Seed reductions (MNIST 5 -> 3, CIFAR-10 3 -> 2), as triggered by the checkpoints in Section 4.2

**Never drop:** the five-arm MNIST grid, the three-arm CIFAR-10 comparison, and at least two supplementary analyses.

---

## 8. Risks and mitigations

| Risk | Mitigation |
|---|---|
| Colab/Kaggle disconnects | Checkpointing, idempotent launcher, results saved to Drive |
| Test-set leakage | Freeze plan in M0; evaluate on test once per final run |
| Strawman baseline | Per-arm tuning with equal budgets |
| GPU nondeterminism | Fix seeds, log library versions, report repeatability within tolerance |
| Unstated paper details | Log every guess in `DEVIATIONS.md` |
| Original code does not run | Time-boxed to 2 hours; document and move on |
| 2-week deadline slips | Decision checkpoints in Section 4.2; overlap GPU jobs with coding; Day 13 buffer and Day 14 reserve are not to be spent on new experiments |
| Short training leaves dropout nets under-trained | Report this explicitly as the main deviation; widen the pass thresholds in M0 and show the training curves |
| Paper figures leaking into the video | Export only your own plots; re-plot paper numbers yourself (spec 1.3 requires all visuals to be rebuilt by the team) |
| One member blocked by the other's work, or uneven workload | Function signatures and config format agreed on Day 1; handoff table in Section 4.3; either member can run the other's launcher; `CONTRIBUTIONS.md` updated on Days 4, 9, 12 |
| Merge conflicts between the two tracks | One branch per track, separate `configs/mnist_*` and `configs/cifar_*`, merges on fixed days |
| Oral exam on the code | Keep a lab notebook; both members must be able to explain every component; reviewers give walkthroughs at the M1, M2, M6 gates (Section 4.3) |
| Dropout conventions differ from the paper | Paper's `p` is the **keep** probability and it scales **weights** at test time; PyTorch's `nn.Dropout(p)` uses the **drop** probability and scales **activations** during training. Convert carefully and state which convention each table uses. |

---

## 9. Suggested repository layout

```
Source/
  README.md
  requirements.txt
  configs/            # one YAML per arm; hash used as run id
  dropout_lab/
    layers.py         # Dropout (weight-scaling + inverted), max-norm
    models.py         # MLP, ConvNet
    data.py           # MNIST/CIFAR loaders, GCN + ZCA, saved splits
    train.py          # training loop, momentum ramp, LR decay, checkpoint/resume
    eval.py           # test eval, Monte-Carlo averaging
    tune.py           # random search on validation
  tests/              # M1 unit tests, regression-equivalence check
  experiments/        # run_all, supplementary sweeps
  results/            # per-run JSON, aggregated tables
  EXPERIMENT_PLAN.md
  DEVIATIONS.md
```

Primary owners: `layers.py`, `eval.py`, MNIST `models.py` (MLP), `train.py` and the MNIST/supplementary scripts belong to A; `data.py`, the ConvNet in `models.py`, `tune.py` for CIFAR, the launcher and the CIFAR configs belong to B. Both review each other's files (Section 4.3).

---

## 10. Source notes

- Paper details (architectures, hyperparameters, results tables) were read from the JMLR paper text.
- The authors' page (https://www.cs.toronto.edu/~nitish/dropout/) lists model files for MNIST, CIFAR-10, CIFAR-100, SVHN and TIMIT, plus the Deepnet code repository. The `.pbtxt` files could not be read by the tool used to prepare this plan, and the repository and original PDF link could not be opened, so their contents are unverified here.
- Compute figures are rough estimates and must be replaced by measured timings at M3 and M6.
- The day-by-day schedule assumes both members are available for most days, each on their own track (Section 4.3). If one member's availability is lower, move that track's tasks to the other member by the cover rule and apply the Section 4.2 cuts earlier.

---

## 11. Revision notes (consistency pass against the project spec)

- SVHN is now consistently "not scheduled" (it was "stretch" in Sections 0-2 but cut in M6 and Section 7).
- Time-box for the authors' code is 2 hours everywhere (Section 0 said 1 day).
- Section 4 heading corrected to a 14-day calendar with 12 planned working days.
- Added items required by the spec: justification of the "core" scope, environment record, comparison with original code, design rationale, evidence for Section 1.1.3, contribution log, submission packaging, and own-figures-only rule for the video.
- Experiment design, paper numbers, gates and the day-by-day schedule are unchanged.
- Second pass: both members work on the lab, so the plan now has a per-member calendar (Section 4.1), roles, reviewers and handoffs (Section 4.3), a lead/reviewer line per milestone, two GPU sessions (A: MNIST, B: CIFAR), ownership in the repository layout, and new risks for blocking and merge conflicts. Milestone days, gates, experiment design and paper numbers are unchanged. "Video teammate" wording was changed to "video part".
