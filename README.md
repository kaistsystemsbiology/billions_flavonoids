# Machine learning assisted flavonoid prioritisation

## Procedure

Note: This source code was developed in Linux and tested with Python 3.8, PyTorch 1.13.1 and Chemprop 1.6.1.

### Clone the repository

```bash
git clone https://github.com/kaistsystemsbiology/billions_flavonoids.git
cd billions_flavonoids
```

### Create and activate the environment

CPU — exact canonical reproduction environment:

```bash
bash scripts/environment/setup_environment.sh --cpu --force
conda activate flavonoid-ai
```

GPU — optional checkpoint inference environment:

```bash
bash scripts/environment/setup_environment.sh --gpu --force
conda activate flavonoid-ai-gpu
```

The exact numerical reproduction workflow is verified in the locked CPU environment. The GPU environment is provided for optional accelerated checkpoint inference.

## Full reproduction

```bash
bash scripts/workflows/run_full_reproduction.sh
```

This single workflow reconstructs the deposited target datasets, runs checkpoint-based Chemprop inference, retrains and verifies the fingerprint baselines, performs the generalisation and external-overlap analyses, and rebuilds and verifies the numerical source tables for Fig. 5b–e.

All reproduced outputs are written under:

```text
results/reproduction_check/
```
