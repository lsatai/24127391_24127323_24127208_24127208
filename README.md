# Intro2ML - Dropout Reproduction

Reproduction of Srivastava et al., *Dropout: A Simple Way to Prevent Neural
Networks from Overfitting*, JMLR 15 (2014), for CSC14005.

The project studies whether dropout reduces overfitting by comparing the same
network with different regularization methods. It reproduces the paper's core
comparison at reduced compute scale, with sensitivity analyses on MNIST.

## Contents

- [Project status](#project-status)
- [Directory layout](#directory-layout)
- [Install and verify](#install-and-verify)
- [Run the full MNIST workflow](#run-the-full-mnist-workflow)
- [Run the full CIFAR-10 workflow](#run-the-full-cifar-10-workflow)
- [Single-config launcher and analyses](#single-config-launcher-and-analyses)
- [Outputs and reproducibility](#outputs-and-reproducibility)
- [Integrated MNIST and CIFAR code](#integrated-mnist-and-cifar-code)
- [Environment and datasets](#environment-and-datasets)
- [Experiment protocol](#experiment-protocol)
- [Implementation assumptions and deviations](#implementation-assumptions-and-deviations)
- [Code-to-paper mapping and analysis](#code-to-paper-mapping-and-analysis)
- [Verification and remaining work](#verification-and-remaining-work)
- [Original project planning reference](#original-project-planning-reference)

## Project status

Both the MNIST (MLP) and CIFAR-10 (ConvNet) pipelines, models, data adapters,
training loops, and reporting workflows are fully implemented and software-verified.
Verification recorded 40 passing unit and workflow tests across numerical properties,
exact $p=1$ baseline equivalence, GCN, ZCA whitening, and execution isolation.
Sanity checks verify that single batches overfit to near-zero loss on both datasets.
These are software verification checks; full-scale GPU runs for the final paper tables
(Table 9 for MNIST, Table 4 for CIFAR) are ready to be run on GPU sessions.

## Directory layout

Run commands from the repository root. Organize files by function and dataset;
MNIST and CIFAR belong in the same repository.

```text
Intro2ML---Dropout-Reproduction/
  README.md                     # Consolidated project documentation
  requirements.txt              # Environment dependencies
  AGENTS.md                     # Commit conventions and agent guidelines
  configs/
    mnist_*.yaml                # Five regularization arms and sanity config
    cifar10_*.yaml              # Three CIFAR regularization arms (none, fc, all)
  dropout_lab/
    layers.py                   # Reusable dropout, max-norm and MC mode
    models.py                   # Unified model factory (MLP and ConvNet)
    cifar_models.py             # 3 Conv + 2 FC ConvNet architecture
    mnist_data.py               # MNIST loading and saved 50K/10K split
    cifar_data.py               # CIFAR-10 loading, GCN, ZCA whitening, 45K/5K split
    train.py                    # SGD, schedules, checkpoints, resume, loader routing
    tune.py                     # MNIST equal-budget random search
    cifar_tune.py               # CIFAR equal-budget random search and finals
    eval.py                     # Classification and MC evaluation
  experiments/
    run.py                      # Single-config YAML launcher (MNIST & CIFAR)
    run_all.py                  # Full MNIST pipeline (tune, finals, sweeps, report)
    run_cifar.py                # Full CIFAR pipeline (tune, finals, report)
    sanity.py                   # MNIST batch-overfit / p=1 / accuracy checks
    cifar_sanity.py             # CIFAR batch-overfit / p=1 / timing checks
    theory_check.py             # Linear-regression dropout identity (Section 9.1)
    supplementary.py           # Retention, size, momentum and MC analyses
    report.py                   # Comparison tables, gates, plots and CSV exports
    verify_workflow.py          # Small real-data integration check
  tests/                        # Numerical and workflow tests (MNIST & CIFAR)
    test_core.py                # Layer mathematical and gradient properties
    test_workflow.py            # MNIST training/resume/final test isolation
    test_cifar.py               # ConvNet forward, max-norm, GCN and ZCA
    test_cifar_workflow.py      # CIFAR tuning, manifests and test isolation
  Scripts/dataDownload.py       # Download MNIST and CIFAR datasets
  docs/
    MNIST_VERIFICATION.json     # Recorded measurements and actual versions
  splits/                       # Generated split indices & preprocessed data
  checkpoints/                  # Generated model/optimizer/RNG states
  logs/                         # Per-epoch CSVs
  results/                      # Per-run JSONs, manifests and exported comparisons
```

## Install and verify

```bash
python -m venv .venv
# Windows PowerShell:
.venv\Scripts\Activate.ps1
# Linux/macOS instead: source .venv/bin/activate
python -m pip install -r requirements.txt
python -m pytest -q
python experiments/run_all.py --smoke
```

The smoke command checks Section 9.1 and real-MNIST batch overfitting, exact p=1
baseline equivalence, validation accuracy and timing. It downloads MNIST only
when needed. torchvision may download both raw partitions but smoke/tuning never
instantiate or evaluate the test dataset. It uses a small 784-256-128-10 model;
full experiments retain 784-1024-1024-2048-10. The small real-data integration
check additionally exercises every tuning arm and all analysis types:

```bash
python experiments/verify_workflow.py
```

Integration output lives in `verification/` and must not be called a paper result.
The script requires MNIST from the smoke command. Tests use synthetic fixtures
and make no network calls. Checkpoints contain trusted local pickle data: load
only checkpoints produced by this project.

## Run the full MNIST workflow

Read the [experiment protocol](#experiment-protocol) before any final evaluation. Defaults are eight
validation-only trials per arm, 20 proxy epochs, 70 final epochs, five seeds per
arm and two supplementary seeds. Training can be lengthy on CPU; the trainer
uses CUDA automatically when available and logs the actual device.

```bash
python experiments/run_all.py
```

Or run stages separately, with the same output root:

```bash
python experiments/run_all.py --stages tune
python experiments/run_all.py --stages finals
python experiments/run_all.py --stages supplementary report
# Optional separately tuned Table 10 architecture, with ten seeds per arm:
python experiments/run_all.py --stages report --headline
```

The optional headline pair has an independent `headline/` results directory.
A final stage requires the saved selection manifest from tuning. It merges the
50K training and 10K validation images, reinitializes each model and evaluates
test once after fixed-budget training. Re-running identical configs resumes
interrupted epochs or skips completed results. Keep checkpoints, logs, splits,
and results on persistent storage in Colab/Kaggle, e.g.:

```bash
python experiments/run_all.py --output-root /content/drive/MyDrive/dropout_mnist
```

Overrides such as `--epochs 40 --trials 4 --seeds 1 2 3` change the protocol;
record them in the report. Never change hyperparameters after viewing final test
errors. No final accuracy is promised by the software verification checks.

## Run the full CIFAR-10 workflow

The CIFAR track (Member B) reproduces Table 4 of the paper using the 3 Conv + 2 FC
ConvNet architecture, Global Contrast Normalization (GCN), and ZCA whitening.
Defaults are 6 validation-only trials per arm, 30 proxy epochs, 80 final epochs,
and 3 final seeds per arm (`none`, `dropout_fc`, `dropout_all`).

```bash
# Fast smoke verification (GCN, ZCA, exact p=1, batch overfit, report export)
python experiments/run_cifar.py --smoke

# Full end-to-end CIFAR workflow (tune -> finals -> report)
python experiments/run_cifar.py

# Or run stages independently:
python experiments/run_cifar.py --stages tune
python experiments/run_cifar.py --stages finals report
```

In Google Colab or Kaggle, pass `--output-root` pointing to persistent Google Drive storage:

```bash
python experiments/run_cifar.py --output-root /content/drive/MyDrive/dropout_cifar
```

Outputs:
- `results/cifar_tuning_trials.json`: validation error and config for every random trial.
- `results/cifar_selection.json`: validation-selected winning configs for the 3 arms.
- `results/exports/cifar_comparison.md` & `.csv`: side-by-side comparison with Srivastava et al. Table 4.
- `results/exports/cifar_gates.json`: gate status checking ordering (`none > dropout_fc > dropout_all`) and $\ge 1.5$ pp dropout margin.

## Single-config launcher and analyses

```bash
python experiments/run.py configs/mnist_baseline.yaml
python experiments/run.py configs/mnist_dropout_maxnorm.yaml --device cpu
python experiments/run.py configs/mnist_l2.yaml
python experiments/theory_check.py
python experiments/report.py
```

The provided MNIST YAMLs default to `phase: tune` for safe validation-only runs.
Full finals should use selected configs through `run_all.py --stages finals`.
`--force` on the single launcher explicitly discards an existing checkpoint and
restarts that config. Ordinarily omit it. `--output-root` controls data, split,
checkpoint, CSV and JSON locations for both launchers. Manual sweeps may use:

```bash
python experiments/supplementary.py --config configs/mnist_dropout_maxnorm.yaml --epochs 70 --seeds 1 2
```

That direct command uses the supplied YAML as-is; the full workflow uses the
validation-selected dropout+max-norm recipe instead.

## Outputs and reproducibility

- `splits/mnist_seed1729_val10000.npz`: saved train/validation indices; digest,
  class counts and no-overlap audit are embedded in each result.
- `checkpoints/<id>.pt`: epoch, model, optimizer, complete history and Python,
  NumPy, torch, CUDA and shuffle-generator RNG state.
- `logs/<id>.csv`: measured per-epoch CE, accuracy, LR, momentum and training time.
- `results/<id>.json`: actual config, seed, phase, metrics, hardware and versions.
- `results/mnist_tuning_trials.json`: all equal-budget trials, including failures.
- `results/mnist_selection.json`: validation-only winners and selection rule.
- `results/mnist_supplementary.json`: retention, nested-size, momentum and MC data.
- `results/exports/`: CSV/JSON/Markdown comparison, original plots and sweep data.
  No final runs means an explicit missing-results message, never invented scores.

IDs hash the parsed config (16 SHA-256 hex characters), so YAML comments or key
order do not create different experiments. Runtime and protocol fields such as
seed, phase, architecture and device overrides distinguish runs. Cached results
must match the config hash. Seeds: final 1-5; optional headline 1-10;
supplementary 1-2; split 1729; subset 2718; tuning search 31415.

Every `p` means **keep probability**, unlike PyTorch nn.Dropout's drop
probability. Paper mode computes x*mask in training, p*x in evaluation immediately
before each affine layer. Inverted mode uses x*mask/p and x respectively.
Incoming max-norm is per output row/filter, excludes biases and runs after each
SGD update. The [code-to-paper analysis](#code-to-paper-mapping-and-analysis)
explains equations and rationale; the [deviations section](#implementation-assumptions-and-deviations)
records implementation assumptions.

Exact CPU resume is tested; bitwise GPU equality across devices is not guaranteed.
The original setup is described in the environment section below; the measured MNIST environment
and checks are in `docs/MNIST_VERIFICATION.json`. An independent clean-environment
review remains outstanding.

## Source layout and remaining team work

`dropout_lab/` contains layers, MLP, MNIST adapter, training, tuning and evaluation;
`experiments/` contains launchers, sanity/theory checks, sweeps and report export;
`tests/` covers numerical behavior and workflow integrity. The existing
`Scripts/dataDownload.py` still downloads MNIST and both CIFAR datasets if wanted.

The remaining combined-project work includes CIFAR model/preprocessing and
experiments, the original-code comparison, contribution declarations and final
report/video packaging. The verification section below states what has and has not been executed for MNIST. Codex assisted with implementation, tests and documentation;
include that use in the final AI declaration.

## Integrated MNIST and CIFAR code

Both MNIST and CIFAR-10 tracks are fully integrated into the shared repository architecture:
- Shared layers: `dropout_lab/layers.py` implements paper-convention `Dropout` with keep probability $p$, modern inverted dropout, and `max_norm_` weight projection across both `Linear` and `Conv2d` layers.
- Model factory: `dropout_lab/models.py` routes to `MLP` for MNIST and `ConvNet` for CIFAR-10.
- Dataset routing: `dropout_lab/train.py` dynamically routes `training_loaders` and `test_loader` to either `mnist_data.py` (50K/10K split) or `cifar_data.py` (45K/5K split, GCN, and ZCA whitening).
- Unified launchers: `experiments/run.py` launches any MNIST or CIFAR YAML config directly; `experiments/run_all.py` manages the MNIST reproduction; `experiments/run_cifar.py` manages the CIFAR reproduction.
- Consolidated results: `experiments/report.py` aggregates final runs and outputs side-by-side comparison tables against both Table 9 (MNIST) and Table 4 (CIFAR).

## Environment and datasets

The verified MNIST execution used Python 3.13.5, CPU-only PyTorch 2.9.1+cpu,
torchvision 0.24.1+cpu, NumPy 2.2.6, PyYAML 6.0.2, matplotlib 3.11.2 and pytest
9.0.1. `requirements-mnist.txt` records the corresponding dependency versions.
Actual per-run versions and device information are logged with results; the
verification snapshot is `docs/MNIST_VERIFICATION.json`.

The original setup notes listed Python 3.14.0, NVIDIA-SMI/KMD 617.14 and CUDA UMD
13.4. These are separate setup notes, not the hardware used for the recorded CPU
checks. The original dependency freeze is preserved in `requirements.txt`.

| Dataset | Library/source | Training / test size | Status |
|---|---|---:|---|
| MNIST | torchvision `datasets.MNIST` | 60,000 / 10,000 | Loader implemented; 50K/10K train/validation split |
| CIFAR-10 | torchvision `datasets.CIFAR10`, original Krizhevsky archive | 50,000 / 10,000 | GCN + ZCA preprocessed; 45K/5K split; ConvNet verified |
| CIFAR-100 | torchvision `datasets.CIFAR100`, original Krizhevsky archive | 50,000 / 10,000 | Optional planned extension |

`python Scripts/dataDownload.py` downloads all three datasets to `data/`. To obtain
only MNIST as needed, use the smoke or training command instead. MNIST pixels are
scaled to [0,1] and flattened by the MLP. CIFAR preprocessing is planned as
per-image, per-channel mean subtraction followed by training-fitted ZCA whitening;
its epsilon and implementation are not yet verified in this checkout.
Reference: Krizhevsky (2009), *Learning Multiple Layers of Features from Tiny Images*.

## Experiment protocol


Status: implementation protocol recorded before any real test-set evaluation in
this session. Team sign-off and the course's Moodle deadline are not known and
are not claimed. The repository's lab plan remains the source of task ownership.

### Scope and comparison

Core reproduction: same MLP with/without dropout on MNIST. CIFAR is a separate experiment track.
Primary architecture: 784-1024-1024-2048-10, ReLU (paper Table 9).
Arms: none, L2, max-norm, dropout+L2, dropout+max-norm. Five final seeds each:
1, 2, 3, 4, 5. Optional Table 10 pair uses 784-1024-1024-10 and seeds 1 through
10, with its own tuning rather than recycling the larger model's hyperparameters.
No ImageNet/TIMIT/SVHN run is part of MNIST work.

### Data and test isolation

Torchvision MNIST, pixels float32 in [0,1], no augmentation or normalization beyond
division by 255. Random 50,000/10,000 train/validation holdout, split seed 1729.
Saved indices, file digest, class counts and overlap audit accompany each result.
Dataset-size sweeps use nested random subsets with subset seed 2718, independent
of model seed. No test dataset object is constructed by tuning, sanity or sweeps.
Torchvision's download utility may download both partitions; downloading does not
mean evaluating the test partition.

Tune each primary arm independently with eight random trials, 20 epochs/trial,
same model seed 1 and search seed 31415. Baseline LR log-uniform in
[10^-1.5,10^-0.5]; dropout uses that range multiplied by 10. Decay time is sampled
from {5,10,20} epochs. L2 arms tune lambda log-uniform in [10^-6,10^-3]. Select
lowest last-epoch validation error; break ties by trial index. Failed numerical
trials count towards the same budget, are logged, and are never assigned a fake
score. If every trial in an arm fails, halt rather than claim a winner.

Final runs merge training and validation (all 60,000), retrain from initialization
for 70 epochs, then evaluate on the 10,000 test images once. Completed runs are
skipped; `--force` explicitly restarts a run, including its test evaluation.
Do not adjust the recipe based on final test results. Checkpoints preserve
optimizer and Python/NumPy/CPU/CUDA/loader RNG states at epoch boundaries.

### Technical recipe

Paper dropout: input keep probability .8, hidden keep probability .5. Evaluation
multiplies each dropped layer's input by its keep probability, exactly equivalent
to scaling the following weights while leaving biases unchanged. No sampled
input mask is active at evaluation. All fully connected layers, including output,
receive max-norm projection on incoming vectors (c=2) when enabled.
Gaussian initialization std=.01, zero biases; SGD momentum .5 -> .95 over the
first ten epochs. LR(t) = LR0 / (1+t/decay_epochs), with zero-based epoch t.
L2 is SGD weight decay on weights AND biases; this choice is documented as an
implementation assumption. No batchnorm, augmentation or early stopping.

### Gates specified before final tests

- M1: all core tests and Section 9.1 numerical checks pass.
- M3: one batch loss < .02, p=1 exact CPU equivalence, >=97% validation
  accuracy within five epochs on the explicitly smaller sanity model.
- M5: mean error order none/L2 > max-norm > dropout+L2 > dropout+max-norm;
  error within .3 percentage points of each available Table 9 reference.
  There is no Table 9 number for `none`; its paper deviation is N/A.
- Optional Table 10: dropout error within .3 pp of 1.08; report measured SD,
  comparing with paper's .04 across ten seeds.
- M7: run retention {.2,.4,.5,.6,.8,1}, sizes {100,500,1000,5000,10000,50000},
  two seeds, and MC k={1,5,10,20,50,100}, plus deterministic scaling. Inspect
  qualitative shape; do not manufacture a pass if the expected trend fails.
- M9: tests, smoke workflow, and a second member's clean-environment rerun.
  Automated tests here do not substitute for that independent review.

### Reporting

Use mean and sample SD across seeds; SD is undefined for one seed. Relative
deviation = 100*(ours-paper)/paper. Export run IDs and seeds with all summaries.
Keep sanity/integration results separate from final test comparisons. Record
hardware/library versions per run and all shortened-training deviations. M8
strength/limitation claims require final or sweep evidence, not just unit tests.

## Implementation assumptions and deviations


Reference: Srivastava et al., JMLR 15 (2014), supplied `srivastava14a.pdf`.

| Choice | Paper / plan | Implementation and reason |
|---|---|---|
| Training length | Appendix B.1: one million updates | Default 70 epochs, batch 128: 32,830 final updates, 3.283% of paper budget. Dropout can be undertrained; lower accuracy is not automatically a dropout implementation bug. |
| Dropout scaling | Multiply outgoing weights by p at inference | Multiply the activation entering each affine layer by p. Algebraically identical, including input dropout; weights are never mutated and biases are not scaled. |
| Alternative convention | Section 10 describes inverted dropout | Available for controlled checks; primary configs use paper convention. Weight/LR equivalence test uses per-layer W_inv=p*W_paper and LR_inv=p^2*LR_paper, with bias LR unchanged. Keeping the same LR/init is not an equivalence test. |
| LR and schedule | MNIST numeric rate/schedule not specified | Equal trial count, independent arm search, inverse-time decay by epoch. Dropout search rates are 10x higher. No claim these are the authors' exact rates. |
| Momentum ramp | Final momentum .95; exact ramp not specified | Linear .5 to .95 over ten epochs, epoch-based. Supplementary no-ramp arm holds the rest fixed. |
| Initialization | Not fully specified for reproduced setting | Normal std=.01 and zero biases. Sanity/integration models use .05 to test training quickly; those results are labeled separately. |
| L2 convention | Exact coefficient/loss normalization not specified | torch.optim.SGD weight_decay=lambda, equivalent to adding lambda/2 times squared parameter norm to mean CE; includes biases. |
| Optimizer | Original GPU implementation | PyTorch SGD momentum, no Nesterov/dampening. Max-norm constrains parameters, not momentum buffers. |
| Data handoff | Shared dataset infrastructure | Local checkout at ebab5d0 contains no loader/ConvNet. The MNIST workflow supplies a separate minimal `mnist_data.py`, leaving the CIFAR configs and pipeline separate. |
| Supplementary split | Figures 9-11 use test errors | All sweeps use held-out validation to preserve final test isolation. Figures are labeled validation; no direct claim of matching the paper's test values. |
| Size sweep | Paper's large architecture | Full defaults retain 784-1024-1024-2048-10. Integration verification deliberately uses 784-64-32-10, 1000 training samples, two epochs. Its curves are software checks only. |
| MC mean | Section 7.5 says average predictions | Arithmetic probability mean is primary; normalized geometric mean also exported, using log probabilities for stability. Neither makes exact equality to scaling a theorem for nonlinear networks. |
| p=1 sweep endpoint | Hidden-p sweep with input p=.8 | p_hidden=1 still retains input dropout (.8). Separate p_input=p_hidden=1 tests establish exact baseline equivalence. |
| Runtime | Plan estimated GPU cost | Actual verification environment is CPU-only; small sanity model measured ~3.36 training seconds/epoch. Do not extrapolate that timing to the larger final model or a T4. |
| Reproducibility | Independent multi-seed / clean-run review | Exact CPU resume checked automatically. GPU bitwise equality is not promised; Independent M9 review remains outstanding. |
| Original code | Two-hour Deepnet attempt planned | No attempt log exists in this checkout. No original-code execution or failure reason is claimed. |

No paper-level final accuracy is claimed from the verification runs. Final
deviation explanations must be revisited after the multi-seed pipeline finishes;
training budget, optimizer conventions and unstated initialization are candidate
causes, not experimentally proven explanations for any as-yet-unmeasured gap.

## Code-to-paper mapping and analysis


| Paper component | Code | Why it exists / removal experiment |
|---|---|---|
| Sections 3-4 Bernoulli masks and test scaling, Fig. 2 | `dropout_lab.layers.Dropout`, `models.MLP` | Random independent unit removal prevents reliance on a fixed set of peers. Eval p*x implements outgoing weight scaling. Compare `none`/`maxnorm` with matched dropout arms. |
| Section 4 incoming weight constraints; Appendix A.3 | `layers.max_norm_`, `train.train_epoch` | Project after every SGD step to bound incoming-vector length. Compare dropout+L2 vs dropout+max-norm; `maxnorm` vs `none`. These are different regularizers, so avoid attributing all changes exclusively to dropout. |
| Appendix A.2 LR/momentum advice | `train.schedule`, `tune.tune` | Larger dropout LR offsets noisy updates; momentum smooths them. The ramp is an explicit assumption; `momentum_ramp` supplementary pair isolates it. |
| Appendix B.1 validation then full retraining | `mnist_data.training_loaders`, `train.fit`, `tune.final_runs` | Tune without testing; reinitialize, merge 60K, fixed final budget then one test evaluation. Equal trial counts avoid a deliberately weak baseline. |
| Table 9 regularization comparison | `tune.ARMS`, `arm_config`, `configs/mnist_*.yaml` | Five arms separate L2 and max-norm from dropout. The unregularized arm has no direct Table 9 paper number. |
| Section 9.1 expected linear-regression objective | `experiments.theory_check.check` | Check E\|\|y-(R*X)w\|\|^2 = \|\|y-pXw\|\|^2 + p(1-p)\|\|Gamma*w\|\|^2 and its closed-form minimizer. This exact linear result does not establish an exact penalty for the MLP. |
| Section 10 inverted convention | `Dropout(convention='inverted')`, `test_paper_inverted_reparameterization_and_sgd` | Rescale receiving weights and per-layer weight learning rates; bias learning rates stay unchanged. The test uses fixed masks, so it checks parameterization, not just output shapes. |
| Fig. 9 sensitivity | `supplementary.run`: retention | Plot deterministic training and validation error across hidden keep p. Input keep stays .8; p_hidden=1 is not the no-dropout arm. |
| Fig. 10 data size | `supplementary.run`: size_baseline / size_dropout | Same nested subsets across seeds/arms, same architecture and max-norm. The 100-500 regime tests whether dropout still overfits small datasets. |
| Fig. 11 model averaging | `eval.evaluate`, `layers.mc_dropout` | Sample only dropout, keep other module modes in eval and restore all flags. Stream probability/log-probability sums to keep memory independent of k. |
| Tables/relative deviation for rubric 1.2.3 | `experiments.report.export` | Exports mean, sample SD, pp difference, relative %, seeds and run IDs. Rejects mixing different recipes and repeated final seeds. |

### Measured checks and limits of the evidence

Real MNIST M3, seed 1: smaller 784-256-128-10 network, 235,146 parameters;
97.44% validation accuracy after five epochs; batch-overfit CE .013319;
exact p=1 baseline equality; mean training epoch ~3.36 seconds on CPU.
This demonstrates a functioning data/training path, not matching Table 9.

Section 9.1, seed 7, 20,000 masks: expected objective 9747.384706, MC estimate
9735.727053, standard error 17.522159 (0.665 standard errors apart). Relative L2
distance between empirical and analytic minimizers is .009086 (0.909%).

Two strengths supported by these checks: (1) correct deterministic inference has
no sampling loop and retains model parameters unchanged; (2) the linear case
admits a numerically verified analytic regularizer. Generalization gains and
robustness to keep probability require the full M5/M7 runs before being claimed.

Two limitations to test: (1) noisy optimization can need more updates: compare
time/error trajectories of selected baseline/dropout recipes; (2) tiny datasets
may remain memorizable: inspect matched size sweeps at 100/500. An improvement
linked to the compute limitation is deterministic marginalization for linear
models; Section 9.1 verifies that special case but does not solve nonlinear MLPs.

The automatically generated `results/exports/mnist_comparison.md` deliberately
says no finals are available until real final results exist. Its PNGs and CSVs
use measured values, with paper numbers re-plotted from numeric references.
Do not paste smoke figures into the report as full reproduction results.

### Outstanding evidence before submission

Run the full equal-budget search, five-seed finals, optional separately tuned
ten-seed pair if time permits, and two-seed full-budget supplementary suite.
Inspect ordering and deviations against the experiment protocol above; for failing gates
record a measured explanation or an explicit unknown. Obtain an independent review
of core tests and independent clean-environment rerun. This verification has not independently
reviewed CIFAR whitening or accuracy because those implementations/results are
absent from this checkout.

## Verification and remaining work


Implemented and verified against local checkout `ebab5d0` on 2026-11-18.
See [integration guidance](#combining-mnist-and-cifar-code) for how this workflow fits the shared repository.

### Implemented and verified

- M0 MNIST protocol: [experiment protocol](#experiment-protocol), with scope, seeds, fairness, test isolation,
  schedules, pre-test thresholds and reporting rules. No teammate signature is
  claimed.
- M1: paper/inverted keep-probability dropout, per-output incoming max-norm,
  momentum/LR schedules, MC mode; numerical and workflow tests, including
  equivalent rescaled SGD trajectories and exact CPU checkpoint resume.
- M3: real MNIST, 50K/10K saved split; batch loss .013319, p=1 exact equality,
  97.44% validation accuracy after five epochs on 784-256-128-10, mean training
  epoch ~3.36 s. Full-size baseline/dropout also receive one-epoch smoke checks;
  measured timing and metrics are in docs/MNIST_VERIFICATION.json.
- M4/M5 implementation: five-arm equal-budget search, validation-only manifests,
  selected-config five-seed finals, optional separately tuned ten-seed pair;
  test evaluation only after merged-60K fixed-budget training.
- M7 implementation: retention and matched nested-size sweeps, momentum ramp
  ablation, arithmetic/geometric MC averaging versus weight scaling.
- M8 implementation: mean/sample SD, paper-relative differences, gates,
  measured learning curves, original PNG figures and CSV exports. Mapping,
  design rationale, assumptions and evidence limits are documented separately.
- M9 MNIST implementation: README with exact commands and `experiments/run_all.py`.
- Reduced integration execution: all five arms, two trials/arm, two-epoch proxy
  runs; two seeds across the small supplementary suite, 40 summary rows. This
  uses 1000 training images and 784-64-32-10 to verify software paths. It is
  explicitly labeled integration verification and is not a generalization claim.

### Still requires full experiments or teammate review

Full-budget eight-trial tuning, 25 Table 9 finals, full-budget supplementary
sweeps, optional 20 Table 10 finals and their empirical M5/M7 gates are not
completed in this CPU-only verification session. Therefore no paper-level final
mean, SD, accuracy improvement, successful reproduction gate, or causal account
of a measured final gap is claimed. Use `python experiments/run_all.py` to run
the full pipeline. Expected time is substantially longer than the small sanity
run; the large-architecture timings are recorded separately.

Independent reviews, CIFAR checks, the original-code attempt, final
contribution percentages, combined report/video and submission packaging also
remain external to this handoff. The initial checkout does not contain those
completed implementations or logs; this file does not certify external
completion status elsewhere.

### Files kept separate

`requirements.txt`, [environment and datasets](#environment-and-datasets), CIFAR configs and the dataset-download
utility are retained from the original repository setup. `mnist_data.py` is a minimal separate adapter since
the planned loader handoff was absent. The verified MNIST dependency versions are in
`requirements-mnist.txt`. Generated results, model weights and raw datasets
remain ignored by Git. The final machine-readable verification summary and
analysis notes are tracked candidates under `docs/`, so measured evidence does
not depend on accidentally committing datasets or weights.

AI declaration for the team: Codex assisted with reading the supplied plan and
PDF text, implementation, automated verification and technical documentation.
The students should review and understand the code and disclose this assistance
in the final report. This is a declaration of actual assistance, not a claim of
independent student authorship or completed teammate review.

## Original project planning reference

The following is the original two-track schedule and rubric checklist, retained
for planning context. Its budgets and milestones are targets, not an execution
record. The concrete MNIST commands and protocol above take precedence where
the historical suggested layout or filenames differ. In its handoff/calendar
tables, A denotes the MNIST track and B denotes the CIFAR/infrastructure track;
these are role labels, not student names or completion percentages.

### Archived lab plan


**Course:** CSC14005, Machine Learning, Course Project (Practical part)
**Paper:** Srivastava, Hinton, Krizhevsky, Sutskever, Salakhutdinov. *JMLR* 15(56):1929-1958, 2014
**Team size:** 2 | **Reproduction scope:** Core ("cốt lõi")
**Owners of this document:** MNIST track and CIFAR track (both work on the lab part)

---

#### 0. Summary of decisions

| Topic | Decision |
|---|---|
| Scope | **Core**: reproduce the paper's main comparison (same network with vs. without dropout) on MNIST and CIFAR-10. Replace the other experiments with self-designed supplementary analyses taken from the paper's own sweeps. |
| Why "core" (state this in the report) | The main comparison (same network with vs. without dropout) is cheap enough to repeat with several seeds, while the skipped experiments (ImageNet, TIMIT, SVHN extra split) need data or compute the team does not have. The skipped experiments are replaced by self-designed analyses (Section 2.4), as the spec allows. |
| Methods compared | Baseline without dropout vs. the paper's full dropout recipe, **plus** ablation arms (L2, max-norm, dropout+L2, dropout+max-norm) so the effect of dropout is not confounded with max-norm, momentum, and learning rate. |
| Datasets | **Must:** MNIST (MLP), CIFAR-10 (ConvNet). **Optional third:** CIFAR-100 (2 required + 1 optional = your intended 2-3 datasets, all from the authors' page). **Not scheduled:** SVHN (standard 73K training split only), kept as a post-deadline extension. **Dropped:** ImageNet, TIMIT (paid LDC licence, Kaldi preprocessing), Reuters, Alternative Splicing, SVHN "extra" split. |
| Implementation | Re-implement the core in PyTorch (rated higher by the rubric). Time-box (max 2 hours, as in M0) an attempt to run the authors' original code (Deepnet / cudamat). If it runs, compare its outputs with yours and list the differences (spec 1.2.1); if not, document why. |
| Compute | Free-tier GPU (Colab/Kaggle T4 class) is enough once training length is scaled down. Checkpoint and resume everything. |
| Time limit | **Under 2 weeks**: 12 working days of planned work (Days 1-12), Day 13 as buffer and freeze, Day 14 left as untouched submission reserve. Training length, tuning budget and overlap of GPU jobs with coding are set to fit this (Sections 3 and 4). Two members work in parallel tracks (Section 4.3). |
| Work split | Both members work on the lab. **MNIST track:** core module + MNIST + supplementary analyses. **CIFAR track:** setup/infrastructure + data pipelines + CIFAR. Each reviews the other's milestones (Section 4.3). Milestone days and gates are the same as for a single worker. |
| Fairness rule | Each arm gets its own validation-based hyperparameter tuning with an **equal trial budget**. The test set is touched once per final run. |

##### Why the compute concern is smaller than it looks

Most of the paper's datasets are small: MNIST has 60K training images, CIFAR-10/100 have 50K each. The expensive parts are ImageNet (1.2M images), TIMIT, and the SVHN "extra" split. All three are skipped. The real compute cost in the paper is training length (e.g. 1 million weight updates for MNIST), which is scaled down and documented as a deviation.

---

#### 1. Paper reference numbers (the ground truth to compare against)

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

#### 2. Experiment design

##### 2.1 Arms and seeds

| Dataset | Model | Arms | Seeds |
|---|---|---|---|
| MNIST | MLP 784-1024-1024-2048-10, ReLU | (a) none, (b) L2, (c) max-norm, (d) dropout+L2, (e) dropout+max-norm | 5 each |
| MNIST (headline pair) | MLP 784-1024-1024-10 | none vs. dropout+max-norm (paper's Table 10 setting) | 10 each |
| CIFAR-10 | 3 conv + 2 FC | (a) none, (b) dropout in FC layers only, (c) dropout in all layers | 3 each |
| CIFAR-100 (optional) | same | none vs. all-layer dropout | 2 each |
| SVHN (not scheduled) | same | none vs. all-layer dropout | 1-2 each, only after the deadline |

Report **mean +/- std over seeds**, not a single run.

##### 2.2 Recipe details taken from the paper (Appendix B)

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

##### 2.3 Details the paper does NOT specify (log each guess in [implementation assumptions and deviations](#implementation-assumptions-and-deviations))

- Learning-rate values and schedule (paper says only "high, decaying"; for dropout nets it advises 10-100x the baseline's rate)
- Batch size
- Weight initialization
- Convolution padding
- ZCA epsilon
- Exact position of dropout relative to pooling layers
- How the six p-values map onto layers (my reading: each p applies to the input of one of the six weight layers; this is an interpretation, flag it as such)
- Number of epochs corresponding to "1M updates" at your batch size

##### 2.4 Supplementary analyses (replace the non-core experiments)

1. **Retention-probability sweep on MNIST** (paper Fig. 9a): train and test error vs. p. This is the bias-variance link for the report.
2. **Dataset-size sweep on MNIST** (paper Fig. 10): sizes 100, 500, 1K, 5K, 10K, 50K, with and without dropout.
3. **Monte-Carlo averaging vs. weight scaling** (paper Fig. 11): evaluation only, nearly free.
4. **Optional:** autoencoder feature and sparsity histograms (paper Figs. 7-8); good visuals for the video part.

---

#### 3. Compute budget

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
- Epoch counts are reduced from the paper's 1M updates; record this in [implementation assumptions and deviations](#implementation-assumptions-and-deviations) as the main scale-down.

**Survival rules for disconnecting sessions**
- Checkpoint and resume every run.
- Write each run's result to a JSON file on Drive.
- Make the launcher idempotent, keyed by a hash of the config, so a restart skips finished runs.
- Log with Weights & Biases (encouraged by the spec) or CSV.

---

#### 4. Milestones with verification gates (14-day calendar, 12 planned working days)

Planned work: Days 1-12. Day 13 = buffer, clean-environment test and freeze. Day 14 = submission reserve, no planned work. Milestone names (M0-M9) are unchanged; only the dates, the overlap of GPU jobs with coding, and the split of work between the two members (Section 4.3) are new. Map Day 1 to a real calendar date in M0 and check that Day 14 falls on or before the Moodle deadline; if the deadline is earlier, shorten the buffer, not the gates.

##### 4.1 Calendar overview

| Day | MNIST track (core + MNIST) | CIFAR track (setup + data + CIFAR) | GPU running in background |
|---|---|---|---|
| 1 | M0: draft [experiment protocol](#experiment-protocol) and thresholds; start M1 (agree the `Dropout` / max-norm function signatures with B) | M0: repo, pinned `requirements.txt`, [environment and datasets](#environment-and-datasets), launcher skeleton, W&B; extract `.pbtxt` hyperparameters; 2-hour Deepnet time-box; both freeze the plan | - |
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
| 12 | M9: README with exact commands, `run_all` script | M9: folder layout, the final report contribution statement, AI declaration, archive | - |
| 13 | Buffer: fix whatever the clean test finds; final freeze with B | Buffer: clean-environment reproduction test from the README alone; final freeze with A | - |
| 14 | Submission reserve (no planned work) | Submission reserve (no planned work) | - |

##### 4.2 Decision checkpoints (protect the deadline)

| End of day | If this is not true... | Do this |
|---|---|---|
| 2 | M1 tests not passing | Drop the inverted-dropout variant and Monte-Carlo mode for now; keep the paper's weight-scaling dropout and max-norm; finish the rest later |
| 4 | MNIST finals not launched | Reduce MNIST seeds 5 -> 3 and skip the 10-seed headline pair until later |
| 6 | CIFAR finals not launched | Reduce CIFAR seeds 3 -> 2 and cut CIFAR-100/SVHN completely |
| 9 | CIFAR gate not passed | Stop launching new runs; spend Days 9-11 explaining the deviation (this is rubric-valid per Section 1.2.3 of the spec) rather than chasing the paper's number |
| 11 | Report tables incomplete | Drop optional analyses and bonus; finish the required comparison only |

Each checkpoint is checked by the member who owns that track at the end of the day and confirmed by the other member. The launch checkpoints (Days 4 and 6) take priority over writing tasks for both members.

##### 4.3 Team roles and handoffs (team of 2, both on the lab)

Both members work on the practical part, in two parallel tracks that meet at M8-M9. Milestone names, days and gates are unchanged; this section only says who does what.

| Track | Member | Owns |
|---|---|---|
| Core + MNIST | **MNIST track** | M1 core module, tests and theory check; M3; M4 (MNIST); M5; M7; the MNIST and supplementary parts of M8; README commands and `run_all` (M9). GPU session A: MNIST and supplementary jobs. |
| Setup + data + CIFAR | **CIFAR track** | M0 setup (repo, requirements, [environment and datasets](#environment-and-datasets), launcher, W&B, authors'-code time-box); M2; M4 (CIFAR); M6; CIFAR-100 if run; the CIFAR parts of M8; folder layout, the final report contribution statement, AI declaration and archive (M9). GPU session B: all CIFAR jobs. |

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
- **Contributions:** keep the final report contribution statement updated at the end of Days 4, 9 and 12 with tasks and completion % per member; the report's grading uses it.

##### M0: Scope and setup (Day 1)

**Lead / reviewer:** B for setup, A for the plan draft; both sign the freeze

**Deliverables**
- [ ] Repo with pinned `requirements.txt`
- [ ] [experiment protocol](#experiment-protocol): arms, seeds, and pass thresholds **frozen before any test-set run**
- [ ] [implementation assumptions and deviations](#implementation-assumptions-and-deviations) started (first entry: reduced training length and short-run tuning)
- [ ] Hyperparameters extracted from the five `.pbtxt` model files on the authors' page (open them in a text editor; they may hold the authors' exact settings)
- [ ] Authors' Deepnet code: **time-box to 2 hours** (not 1 day), document the outcome and move on; if it runs, keep its outputs for a side-by-side comparison with your implementation
- [ ] [environment and datasets](#environment-and-datasets): GPU model, Python and library versions, dataset sources and preprocessing (spec 1.2.1 asks for hardware and software versions)
- [ ] Day 1 mapped to a real date; Day 14 checked against the Moodle deadline
- [ ] the final report contribution statement started: tasks and estimated completion % for the lab part (feeds the report's task-assignment section)

**Gate:** a toy job runs on GPU; the plan is committed.

##### M1: Core module and unit tests (Days 1-2)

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

##### M2: Data pipelines (Days 2-3)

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

##### M3: MNIST sanity (Day 2)

**Lead / reviewer:** A / B

**Checks**
- [ ] A single batch can be overfit to ~0 loss
- [ ] Baseline reaches roughly 97-98% validation accuracy within a few epochs
- [ ] p = 1 equivalence holds on real data
- [ ] Per-epoch timing measured

**Gate:** no pipeline bugs; the epoch budget is chosen from the measured timing.

##### M4: Hyperparameter tuning (Day 3 for MNIST, Day 5 for CIFAR)

**Lead / reviewer:** A (MNIST) and B (CIFAR) / the other member

**Method:** random search per arm on the validation set only, using short proxy runs and **equal trial counts across arms** (suggested: 8 on MNIST, 6 on CIFAR). Log every trial.

**Gate:** one chosen config per arm; zero test-set access so far.

##### M5: MNIST final runs (Days 4-5)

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

##### M6: CIFAR-10 (Days 4-9)

**Lead / reviewer:** B / A

**Steps:** 5-epoch smoke test (Day 4), print and log the parameter count, short-run tuning (Day 5), final runs launched Day 6, gate check Day 9. Reruns of failed or diverged runs happen on Day 9 only.

**Suggested gate**
- [ ] Ordering none > FC-only dropout > all-layer dropout
- [ ] All-layer dropout beats no dropout by at least about 1.5 pp
- [ ] Absolute errors within about +/-1.5 pp of the paper's (a wider band such as +/-2 pp is reasonable given the shortened training; decide in M0)

**Optional (only if Day 9 gate passes):** CIFAR-100, reusing the pipeline. SVHN is cut from this schedule.

##### M7: Supplementary analyses (Days 7-8)

**Lead / reviewer:** A / B

A drafts the scripts on Day 6 and finishes them on Day 7 while B's CIFAR finals run; the sweeps run on A's session so they never queue behind CIFAR.

**Gate:** each sweep reproduces the paper's qualitative shape:
- [ ] Error roughly flat for 0.4 <= p <= 0.8
- [ ] No gain from dropout at 100-500 samples
- [ ] Monte-Carlo average approaches weight scaling around k = 50

If time is tight, run items 1-3 of Section 2.4 with 2 seeds each and skip the autoencoder visualizations.

##### M8: Comparison and code analysis (Days 7-11)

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

##### M9: Packaging (Days 12-13)

**Lead / reviewer:** A (README, `run_all`) and B (layout, logs, archive) / each other

**Deliverables**
- [ ] README with exact commands
- [ ] One `run_all` script
- [ ] Folder layout required by the spec: `Source/`, `README.md`, `requirements.txt` (plus `Manim/`, `Report.pdf`, `url.txt` from the other parts)
- [ ] AI-tool usage declaration
- [ ] the final report contribution statement finalized (task list and completion % per member)
- [ ] Submission archive named `MSSV1_MSSV2`; checkpoints excluded; if larger than 25 MB, upload to Drive and submit a public link
- [ ] [environment and datasets](#environment-and-datasets) and seeds list included in the README

**Gate (Day 13):** from a clean environment (run by the member who did not write the README, using the README alone), one MNIST config reproduces within tolerance of your logged result. Bitwise equality on GPU is not guaranteed; state this in the report. Day 14 stays free as submission reserve.

---

#### 5. Mapping to the rubric (practical part)

| Rubric item (Section 1.2) | Where it is covered |
|---|---|
| 1.2.1 Reproduction (scope, scale, datasets, setup, seeds) | Sections 0-3; M0, M2-M6 |
| 1.2.1 Seeds fixed and logged | M0 plan; every run's JSON log |
| 1.2.1 Tracking tool / automatic data loading (encouraged) | W&B or CSV; torchvision loaders |
| 1.2.2 Code components vs. paper equations | M1 unit tests, M8 mapping table |
| 1.2.2 Details the paper does not state | Section 2.3, [implementation assumptions and deviations](#implementation-assumptions-and-deviations) |
| 1.2.2 What happens if components are modified or removed | Ablation arms (Section 2.1), M8 |
| 1.2.3 Side-by-side results and relative deviation | M5, M6, M8 tables |
| 1.2.3 Plausible explanations for differences | M8 gate |
| 1.2.1 Hardware and software versions recorded | [environment and datasets](#environment-and-datasets) (M0) |
| 1.2.1 Compare against original code if available | M0 time-box, M8 comparison |
| 1.2.2 Rationale for technical design choices | M8 design-rationale deliverable |
| Report: task assignment and completion % | Section 4.3 roles and handoffs, the final report contribution statement (M0, M9) |
| Submission format (archive name, 25 MB rule) | M9 |
| 1.2.4 Bonus (max 1 point) | Section 6 |

---

#### 6. Bonus ideas (maximum 1 point)

*With the 2-week limit, treat bonus work as Day 9-11 filler only. Pick at most one low-cost item (the timing measurement or Fashion-MNIST), and only if the Day 9 gate has passed. One member leads it and the other reviews; the timing measurement fits B's CIFAR session, Fashion-MNIST fits A's MNIST session.*

- **Training-time cost:** measure the paper's 2-3x claim as epochs or wall-clock time to a target validation error.
- **Multiplicative Gaussian noise:** compare with Bernoulli dropout (paper Section 10 / Table 10).
- **Ablations:** separate the contributions of max-norm, momentum, and learning rate.
- **A dataset outside the paper:** Fashion-MNIST is nearly free to add.
- **A violated assumption:** label noise or extremely small data; this also feeds the limitations section (1.1.3) of the report.

---

#### 7. Cut list if time runs short

Under the 2-week schedule, SVHN is already cut and CIFAR-100 is optional. Drop in this order:
1. Bonus experiments
2. CIFAR-100 (and SVHN)
3. Autoencoder feature / sparsity visualizations
4. The 10-seed MNIST pair
5. Seed reductions (MNIST 5 -> 3, CIFAR-10 3 -> 2), as triggered by the checkpoints in Section 4.2

**Never drop:** the five-arm MNIST grid, the three-arm CIFAR-10 comparison, and at least two supplementary analyses.

---

#### 8. Risks and mitigations

| Risk | Mitigation |
|---|---|
| Colab/Kaggle disconnects | Checkpointing, idempotent launcher, results saved to Drive |
| Test-set leakage | Freeze plan in M0; evaluate on test once per final run |
| Strawman baseline | Per-arm tuning with equal budgets |
| GPU nondeterminism | Fix seeds, log library versions, report repeatability within tolerance |
| Unstated paper details | Log every guess in [implementation assumptions and deviations](#implementation-assumptions-and-deviations) |
| Original code does not run | Time-boxed to 2 hours; document and move on |
| 2-week deadline slips | Decision checkpoints in Section 4.2; overlap GPU jobs with coding; Day 13 buffer and Day 14 reserve are not to be spent on new experiments |
| Short training leaves dropout nets under-trained | Report this explicitly as the main deviation; widen the pass thresholds in M0 and show the training curves |
| Paper figures leaking into the video | Export only your own plots; re-plot paper numbers yourself (spec 1.3 requires all visuals to be rebuilt by the team) |
| One member blocked by the other's work, or uneven workload | Function signatures and config format agreed on Day 1; handoff table in Section 4.3; either member can run the other's launcher; the final report contribution statement updated on Days 4, 9, 12 |
| Merge conflicts between the two tracks | One branch per track, separate `configs/mnist_*` and `configs/cifar_*`, merges on fixed days |
| Oral exam on the code | Keep a lab notebook; both members must be able to explain every component; reviewers give walkthroughs at the M1, M2, M6 gates (Section 4.3) |
| Dropout conventions differ from the paper | Paper's `p` is the **keep** probability and it scales **weights** at test time; PyTorch's `nn.Dropout(p)` uses the **drop** probability and scales **activations** during training. Convert carefully and state which convention each table uses. |

---

#### 9. Suggested repository layout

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
  README.md (experiment protocol section)
  README.md (deviations section)
```

Primary owners: `layers.py`, `eval.py`, MNIST `models.py` (MLP), `train.py` and the MNIST/supplementary scripts belong to A; `data.py`, the ConvNet in `models.py`, `tune.py` for CIFAR, the launcher and the CIFAR configs belong to B. Both review each other's files (Section 4.3).

---

#### 10. Source notes

- Paper details (architectures, hyperparameters, results tables) were read from the JMLR paper text.
- The authors' page (https://www.cs.toronto.edu/~nitish/dropout/) lists model files for MNIST, CIFAR-10, CIFAR-100, SVHN and TIMIT, plus the Deepnet code repository. The `.pbtxt` files could not be read by the tool used to prepare this plan, and the repository and original PDF link could not be opened, so their contents are unverified here.
- Compute figures are rough estimates and must be replaced by measured timings at M3 and M6.
- The day-by-day schedule assumes both members are available for most days, each on their own track (Section 4.3). If one member's availability is lower, move that track's tasks to the other member by the cover rule and apply the Section 4.2 cuts earlier.

---

#### 11. Revision notes (consistency pass against the project spec)

- SVHN is now consistently "not scheduled" (it was "stretch" in Sections 0-2 but cut in M6 and Section 7).
- Time-box for the authors' code is 2 hours everywhere (Section 0 said 1 day).
- Section 4 heading corrected to a 14-day calendar with 12 planned working days.
- Added items required by the spec: justification of the "core" scope, environment record, comparison with original code, design rationale, evidence for Section 1.1.3, contribution log, submission packaging, and own-figures-only rule for the video.
- Experiment design, paper numbers, gates and the day-by-day schedule are unchanged.
- Second pass: both members work on the lab, so the plan now has a per-member calendar (Section 4.1), roles, reviewers and handoffs (Section 4.3), a lead/reviewer line per milestone, two GPU sessions (A: MNIST, B: CIFAR), ownership in the repository layout, and new risks for blocking and merge conflicts. Milestone days, gates, experiment design and paper numbers are unchanged. "Video teammate" wording was changed to "video part".
