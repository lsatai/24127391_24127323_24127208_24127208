# Intro2ML — Dropout Reproduction

Reproduction of *"Dropout: A Simple Way to Prevent Neural Networks from Overfitting"* (Srivastava et al., JMLR 2014) for the CSC14005 Machine Learning course project.

## Setup

### 1. Create a virtual environment

```bash
python -m venv venv
```

Activate it:

```bash
# Windows
venv\Scripts\activate

# Linux / macOS
source venv/bin/activate
```

### 2. Install dependencies

```bash
pip install -r requirements.txt
```

### 3. Download datasets

```bash
python Scripts/dataDownload.py
```

Downloads MNIST, CIFAR-10, and CIFAR-100 into the `data/` folder at the project root.

## Running an Experiment

Each experiment is defined by a YAML config file. The launcher reads the config, computes a fingerprint, and skips runs that are already finished.

```bash
# Run a single experiment
python experiments/run.py configs/mnist_baseline.yaml

# Force re-run (even if results exist)
python experiments/run.py configs/mnist_baseline.yaml --force
```

**Output:**
- `results/<fingerprint>.json` — config + final metrics
- `logs/<fingerprint>.csv` — per-epoch `train_loss`, `train_acc`, `val_loss`, `val_acc`

The fingerprint is the first 8 hex characters of the SHA-256 hash of the config file, so identical configs always produce the same run ID. A restart skips any run whose JSON already exists.

## Repository Structure

```
Intro2ML---Dropout-Reproduction/
│
├── configs/                    # YAML config files (one per experiment arm)
│   ├── mnist_baseline.yaml
│   ├── mnist_dropout_maxnorm.yaml
│   ├── cifar10_baseline.yaml
│   └── cifar10_dropout_all.yaml
│
├── dropout_lab/                # Source code for models, layers, and data
│
├── experiments/                # Experiment launcher and sweep scripts
│   └── run.py                  # Main launcher (read config → train → save)
│
├── Scripts/                    # Quick setup utilities
│   └── dataDownload.py         # Download MNIST, CIFAR-10, CIFAR-100
│
├── docs/                       # Documentation and reference materials
│   ├── dropout_lab_plan.md     # Full experiment plan
│   ├── Dropout_Theory_EN.docx
│   └── ML - Course Project.pdf
│
├── results/                    # (gitignored) Per-run JSON results
├── logs/                       # (gitignored) Per-epoch CSV logs
├── data/                       # (gitignored) Downloaded datasets
│
├── AGENTS.md                   # Commit message conventions
├── ENVIRONMENT.md              # GPU, Python, and dataset details
├── requirements.txt            # Pinned Python dependencies
└── .gitignore
```

## Config Format

Each YAML config defines one experiment arm. Example:

```yaml
dataset: mnist
model: mlp
architecture: [784, 1024, 1024, 2048, 10]
activation: relu

arm: dropout_maxnorm
dropout: true
dropout_p_hidden: 0.5
dropout_p_input: 0.8
max_norm: true
max_norm_c: 2.0
l2_lambda: 0.0

seed: 1
epochs: 70
batch_size: 128
learning_rate: 1.0
lr_schedule: decay
momentum: 0.95
```

See [`configs/`](configs/) for all available configurations.

## Seeds and Reproducibility

All random seeds (Python, NumPy, PyTorch, cuDNN) are set from the `seed` field in the config. Deterministic cuDNN is enabled. See `ENVIRONMENT.md` for hardware and software versions.

## Commit Conventions

See [`AGENTS.md`](AGENTS.md) for the commit message format (`[ADD]`, `[FIX]`, `[REFACTOR]`, etc.).
