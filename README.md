# Intro2ML — Dropout Reproduction

Reproduction of Srivastava et al., *Dropout: A Simple Way to Prevent Neural Networks from Overfitting* (JMLR, 2014), for **CSC14005 — Introduction to Machine Learning**.

The repository reproduces the paper's core comparisons on **MNIST** (MLP, Table 9) and **CIFAR-10** (3 Conv + 2 FC, Table 4), along with supplementary sensitivity analyses.

## Repository Structure

```text
.
├── README.md                  # Setup and run instructions
├── url.txt                    # Public link to the Manim explanation video
├── Manim/                     # Manim scripts for the visualization video
└── Source/
    ├── requirements.txt       # Python dependencies
    ├── configs/               # YAML experiment configurations (MNIST & CIFAR-10)
    ├── dropout_lab/           # Core models, layers, data loaders, training & tuning
    ├── experiments/           # Pipeline launchers, sanity checks, report exports
    ├── OurResults/            # Our code results after running
    └── Scripts/               # Dataset download utility (dataDownload.py)
```

Generated artifacts (`data/`, `splits/`, `checkpoints/`, `logs/`, `results/`) are written inside `Source/` by default (or to `--output-root <dir>` if specified) and are excluded by `.gitignore`.

## Setup

1. Create and activate a virtual environment (Python 3.11+ recommended):

```powershell
python -m venv venv
.\venv\Scripts\Activate.ps1
```

*(Linux/macOS: `source venv/bin/activate`)*

2. Install dependencies:

```powershell
python -m pip install -r Source/requirements.txt
```

*(For CUDA GPU support, install PyTorch with the matching `--index-url` from pytorch.org before or alongside `requirements.txt`.)*

3. (Optional) Pre-download datasets:

```powershell
python Source/Scripts/dataDownload.py
```

## Quick Verification (Smoke Checks)

Verify the pipeline, Section 9.1 linear-regression identity, and single-batch overfitting without running full training:

```powershell
python Source/experiments/run_all.py --smoke
python Source/experiments/run_cifar.py --smoke
```

## Running the Full Pipelines

### MNIST Pipeline

Runs hyperparameter search (8 trials × 20 epochs), 5-seed final training (70 epochs on 60,000 images), supplementary sweeps, and report export:

```powershell
python Source/experiments/run_all.py
```

You can also run individual stages via `--stages`:

```powershell
python Source/experiments/run_all.py --stages tune
python Source/experiments/run_all.py --stages finals report
```

### CIFAR-10 Pipeline

Runs hyperparameter search (6 trials × 30 epochs on 45,000/5,000 split with GCN + ZCA whitening), 3-seed final training (80 epochs on 50,000 images), and Table 4 comparison export:

```powershell
python Source/experiments/run_cifar.py
```

Run individual stages via `--stages`:

```powershell
python Source/experiments/run_cifar.py --stages tune
python Source/experiments/run_cifar.py --stages finals report
```

### Single-Config Run

Run any YAML configuration directly:

```powershell
python Source/experiments/run.py Source/configs/cifar10_dropout_all.yaml
```

*(Pass `--output-root .` to any launcher if you want `data/`, `splits/`, `checkpoints/`, `logs/`, and `results/` read/written at the repository root instead of inside `Source/`.)*

## Outputs

- `results/*.json` — Per-run metrics, configuration fingerprints, and selection manifests
- `results/exports/` — Comparison tables (`mnist_comparison.csv`, `cifar_comparison.csv`) and plots
- `logs/*.csv` — Per-epoch training/validation loss and accuracy histories
- `checkpoints/*.pt` — Saved model, optimizer, and RNG states for resumability
