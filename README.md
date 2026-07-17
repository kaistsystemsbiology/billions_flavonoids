# Machine learning assisted flavonoid prioritisation

## Procedure

Note: This source code was developed in Linux and tested with Python 3.8.

### Clone the repository

```bash
git clone https://github.com/kaistsystemsbiology/billions_flavonoids.git
cd billions_flavonoids
```

### Create and activate the environment

```bash
conda env create -f envs/environment_cpu.yml
conda activate flavonoid-ai
```

For GPU execution, use `envs/environment_gpu.yml` and set `DEVICE=cuda` where applicable.

## Example

### Reproduce the full workflow

```bash
bash scripts/workflows/run_full_reproduction.sh
```

### Reproduce individual steps

```bash
bash scripts/workflows/run_reproduce_curation.sh
bash scripts/workflows/run_model_evaluation.sh
bash scripts/workflows/run_reproduce_inference.sh
bash scripts/workflows/run_generalisation_validation.sh
DEVICE=cpu bash scripts/workflows/run_external_validation.sh
DEVICE=cpu bash scripts/workflows/run_external_overlap_sensitivity.sh
```

To fetch BindingDB records before external validation, use:

```bash
RUN_BINDINGDB_FETCH=1 DEVICE=cpu bash scripts/workflows/run_external_validation.sh
RUN_BINDINGDB_FETCH=1 DEVICE=cpu bash scripts/workflows/run_external_overlap_sensitivity.sh
```

ChEMBL and BindingDB records are used for research reproducibility under the terms of the original data providers.
