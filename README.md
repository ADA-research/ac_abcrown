# Automated Algorithm Configuration of $\alpha\beta$-CROWN

This directory contains the code, configurations, selected results, and plotting
artifacts for the paper "Automated Algorithm Configuration of $\alpha\beta$-CROWN to appear at SAIV 2026.


## Contents

- `hpo_vnncomp.py`: SMAC-based algorithm configuration entry point.
- `eval_abcrown_vnncomp.py`: evaluation entry point for default, author, and
  HPO configurations.
- `abcrown_vnncomp_smac_runner.py`: isolated abCROWN runner used by HPO and
  evaluation jobs.
- `configspace_abcrown.py`: abCROWN configuration space optimized by SMAC.
- `util.py`: shared config conversion, ONNX inspection, and serialization
  utilities.
- `analyze_eval_results.py`: result aggregation and plotting script.
- `abCROWN/`: verifier code used by the runner. Bundled example model binaries
  are intentionally omitted.
- `experiments/vnncomp_25/configs/`: HPO JSON configs for the VNN-COMP
  benchmarks.
- `experiments/vnncomp_25/eval/`: evaluation JSON configs.
- `experiments/vnncomp_25/results/`: HPO result files and selected SMAC output,
  excluding logs.
- `experiments/vnncomp_25/eval_results/`: evaluation result and summary JSON
  files, excluding `eval_logs`.
- `eval_plots/`: generated CSV summaries and PDF plots.

The VNN-COMP benchmark ONNX/VNNLIB files are not included here. The JSON configs
record the benchmark paths used for the original runs; edit `benchmark_dir` if
running on another machine.

## Environment

Install dependencies from:

```bash
pip install torch==2.8.0 torchvision==0.23.0 torchaudio==2.8.0 --index-url https://download.pytorch.org/whl/cu128
pip install -r requirements.txt
pip3 install git+https://github.com/Verified-Intelligence/auto_LiRPA.git@9d100ec070868440b48d34e2f1dd21b97aab9172
```

For cluster runs, abCROWN also expects the usual solver/GPU environment used for
the original experiments, including CUDA and a valid Gurobi license when MIP
features are enabled.

## Run HPO

Run from this directory:

```bash
export PYTHONPATH="$PWD"
python hpo_vnncomp.py --config experiments/vnncomp_25/configs/hpo_vnncomp_acas_test.json
```

The configs write new HPO outputs below `experiments/vnncomp_25/results/`.

To submit all jobs via SLURM/submitit:

```bash
python experiments/vnncomp_25/submit_experiments.py --type hpo --dry-run
python experiments/vnncomp_25/submit_experiments.py --type hpo
```

Use the script flags to override account, partition, time, memory, and GPU
settings for a different cluster.

## Run Evaluation

```bash
export PYTHONPATH="$PWD"
python eval_abcrown_vnncomp.py \
  --config experiments/vnncomp_25/eval/eval_vnncomp_acasxu.json \
  --config-types std,author,hpo
```

Evaluation configs write result JSON files below
`experiments/vnncomp_25/eval_results/`.

## Regenerate Plots

```bash
python analyze_eval_results.py \
  --results-dir experiments/vnncomp_25/eval_results \
  --output-dir eval_plots
```

This recreates the benchmark statistics CSV files and all PDF plots from the
included evaluation result JSON files.
