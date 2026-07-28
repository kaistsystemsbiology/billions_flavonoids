# Machine learning assisted flavonoid prioritisation

## Procedure

Note: This source code was developed in Linux and tested with Python 3.8, PyTorch 1.13.1 and Chemprop 1.6.1.

### Clone the repository

```bash
git clone https://github.com/kaistsystemsbiology/billions_flavonoids.git
cd billions_flavonoids
```

### Create and activate the environment

CPU:

```bash
bash scripts/environment/setup_environment.sh --cpu
conda activate flavonoid-ai
```

GPU:

```bash
bash scripts/environment/setup_environment.sh --gpu
conda activate flavonoid-ai-gpu
```

## Example

### Reproduce checkpoint based inference and downstream analyses

```bash
bash scripts/workflows/run_full_reproduction.sh
```

### Run additional validation analyses

```bash
bash scripts/workflows/run_generalisation_validation.sh
DEVICE=cpu bash scripts/workflows/run_external_validation.sh
DEVICE=cpu bash scripts/workflows/run_external_overlap_sensitivity.sh
```
