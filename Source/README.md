# Intro2ML — Dropout Reproduction

Reproduction of Srivastava et al., *Dropout: A Simple Way to Prevent Neural Networks from Overfitting* (JMLR, 2014), for **CSC14005 — Introduction to Machine Learning**.

The repository reproduces the paper's core comparisons on **MNIST** (MLP, Table 9) and **CIFAR-10** (3 Conv + 2 FC, Table 4), along with supplementary sensitivity analyses.

## Repository Structure

```text
.
├── Report.pdf                 # Final project report
├── url.txt                    # Public link to the Manim explanation video
├── Manim/                     # Manim scripts and assets for the explanation video
└── Source/
    ├── README.md              # Setup and run instructions (this file)
    ├── requirements.txt       # Python dependencies
    ├── configs/               # YAML experiment configurations (MNIST & CIFAR-10)
    ├── dropout_lab/           # Core models, layers, data loaders, training & tuning
    ├── experiments/           # Pipeline launchers, sanity checks, report exports
    ├── OurResults/            # Archived experimental logs, exports, and p_conv3=0.50 ablation
    └── Scripts/               # Dataset download utility (dataDownload.py)
```

Generated artifacts (`data/`, `splits/`, `checkpoints/`, `logs/`, `results/`) are written inside `Source/` by default (or to `--output-root <dir>` if specified) and are excluded by `.gitignore`.

## Setup

Run all commands below from inside `Source/` (or prefix paths with `Source/` if running from the repository root):

1. Create and activate a virtual environment (Python 3.11+ recommended):

```powershell
python -m venv venv
.\venv\Scripts\Activate.ps1
```

*(Linux/macOS: `source venv/bin/activate`)*

2. Install dependencies:

```powershell
python -m pip install -r requirements.txt
```

*(For CUDA GPU support, install PyTorch with the matching `--index-url` from pytorch.org before or alongside `requirements.txt`.)*

3. Pre-download datasets:

```powershell
python Scripts/dataDownload.py
```

## Quick Verification (Smoke Checks)

Verify the pipeline, Section 9.1 linear-regression identity, and single-batch overfitting without running full training:

```powershell
python experiments/run_all.py --smoke
python experiments/run_cifar.py --smoke
```

## Running the Full Pipelines

### MNIST Pipeline

Runs hyperparameter search (8 trials × 20 epochs), 5-seed final training (70 epochs on 60,000 images), supplementary sweeps, and report export:

```powershell
python experiments/run_all.py
```

You can also run individual stages via `--stages`:

```powershell
python experiments/run_all.py --stages tune
python experiments/run_all.py --stages finals report
```

### CIFAR-10 Pipeline

Runs hyperparameter search (6 trials × 30 epochs on 45,000/5,000 split with GCN + ZCA whitening), 3-seed final training (80 epochs on 50,000 images), and Table 4 comparison export:

```powershell
python experiments/run_cifar.py
```

Run individual stages via `--stages`:

```powershell
python experiments/run_cifar.py --stages tune
python experiments/run_cifar.py --stages finals report
```

### Single-Config Run

Run any YAML configuration directly:

```powershell
python experiments/run.py configs/cifar10_dropout_all.yaml
```

*(Pass `--output-root <dir>` to any launcher to read/write `data/`, `splits/`, `checkpoints/`, `logs/`, and `results/` in a custom directory.)*

## Archived Results & Outputs

- `OurResults/` — Archived JSON run logs and selection manifests used in `Report.pdf` (MNIST Table 9 + supplementary sweeps, and CIFAR-10 Table 4 with $p_{\mathrm{conv3}} = 0.75$)
- `OurResults/ablation_pconv3_0.50/` — Preserved CIFAR-10 sensitivity ablation runs ($p_{\mathrm{conv3}} = 0.50$) and comparison exports
- `OurResults/exports/` — Exported comparison tables (`mnist_comparison.csv`, `cifar_comparison.csv`, `supplementary.csv`) and plots
- `results/*.json` & `results/exports/` — Output directory created when re-running the pipelines locally
- `logs/*.csv` — Per-epoch training/validation loss and accuracy histories
- `checkpoints/*.pt` — Saved model, optimizer, and RNG states for resumability
