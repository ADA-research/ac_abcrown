#!/usr/bin/env python3
"""
Submit all vnncomp HPO and evaluation experiments found in 
experiments/vnncomp_25/configs/ and experiments/vnncomp_25/eval/
using submitit (SLURM backend).

Run from the repository root:
    python experiments/vnncomp_25/submit_experiments.py

Optional flags:
    --configs-dir   Path to directory with HPO JSON config files
                    (default: experiments/vnncomp_25/configs)
    --eval-configs-dir  Path to directory with eval JSON config files
                    (default: experiments/vnncomp_25/eval)
    --configs       One or more substrings to filter config files by name.
                    Only configs whose filename contains at least one of the
                    given substrings will be submitted. When omitted, all
                    configs are submitted.
    --type          Job type to submit: 'hpo', 'eval', or 'both'
                    (default: both)
    --no-split-eval-configs
                    Combine all eval config types into a single SLURM job
                    instead of submitting one job per type (default: split)
    --eval-types    One or more eval config types to run: std, author, hpo
                    (default: all three). Only relevant when --type is 'eval'
                    or 'both'.
    --dry-run       Print jobs that would be submitted without submitting
"""

import argparse
import json
import os
import sys
import glob
import subprocess

# ---------------------------------------------------------------------------
# Submitit is an optional dependency – give a helpful error if missing
# ---------------------------------------------------------------------------
try:
    import submitit
except ImportError:
    print("ERROR: submitit is not installed.  Run: pip install submitit")
    sys.exit(1)

# ---------------------------------------------------------------------------
# Default SLURM resource settings
# ---------------------------------------------------------------------------
DEFAULT_SLURM = dict(
    nodes=1,
    slurm_ntasks_per_node=1,
    cpus_per_task=24,
    slurm_gres="gpu:1",
    slurm_mem_per_cpu="4G",
    slurm_time="30:00:00",
    slurm_mail_type="ALL",
    slurm_mail_user="konstantin.kaulen@rwth-aachen.de",
    slurm_account="rwth1873",
    slurm_partition="c23g"
)

# Valid eval config type identifiers
EVAL_CONFIG_TYPES = ["std", "author", "hpo"]

# Root of the repository (two levels up from this file)
REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))


def run_hpo_via_subprocess(config_file: str):
    """
    Worker function executed on the SLURM node.
    Loads required modules, activates the venv, and calls hpo_vnncomp.py.
    """
    venv_python = os.path.join(REPO_ROOT, "venv", "bin", "python3")
    script = os.path.join(REPO_ROOT, "hpo_vnncomp.py")

    # Build a small shell script that replicates the SBATCH preamble
    shell_script = f"""
#!/usr/bin/bash
module load GCCcore/.13.2.0
module load Python/3.11.5
module load CUDA
source {REPO_ROOT}/venv/bin/activate
export PYTHONPATH={REPO_ROOT}
export GRB_LICENSE_FILE=~/gurobi.lic
python3 {script} --config {config_file}
""".strip()

    print(f"[submitit worker] Running hpo_vnncomp.py with config: {config_file}")
    result = subprocess.run(["bash", "-c", shell_script], cwd=REPO_ROOT)
    if result.returncode != 0:
        raise RuntimeError(
            f"hpo_vnncomp.py exited with code {result.returncode} for config {config_file}"
        )


def run_eval_via_subprocess(config_file: str, config_types: str = None):
    """
    Worker function executed on the SLURM node for evaluation.
    Loads required modules, activates the venv, and calls eval_abcrown_vnncomp.py.
    """
    venv_python = os.path.join(REPO_ROOT, "venv", "bin", "python3")
    script = os.path.join(REPO_ROOT, "eval_abcrown_vnncomp.py")

    # Build a small shell script that replicates the SBATCH preamble
    shell_script = f"""
#!/usr/bin/bash
module load GCCcore/.13.2.0
module load Python/3.11.5
module load CUDA
source {REPO_ROOT}/venv/bin/activate
export PYTHONPATH={REPO_ROOT}
export GRB_LICENSE_FILE=~/gurobi.lic
python3 {script} --config {config_file}"""
    
    if config_types:
        shell_script += f" --config-types {config_types}"
    
    shell_script = shell_script.strip()

    if config_types:
        print(f"[submitit worker] Running eval_abcrown_vnncomp.py with config: {config_file} (types: {config_types})")
    else:
        print(f"[submitit worker] Running eval_abcrown_vnncomp.py with config: {config_file}")
    result = subprocess.run(["bash", "-c", shell_script], cwd=REPO_ROOT)
    if result.returncode != 0:
        raise RuntimeError(
            f"eval_abcrown_vnncomp.py exited with code {result.returncode} for config {config_file}"
        )


def discover_configs(configs_dir: str):
    pattern = os.path.join(configs_dir, "hpo_vnncomp*.json")
    configs = sorted(glob.glob(pattern))
    return configs


def discover_eval_configs(eval_configs_dir: str):
    pattern = os.path.join(eval_configs_dir, "eval_vnncomp*.json")
    configs = sorted(glob.glob(pattern))
    return configs


def submit_all(
    configs_dir: str,
    eval_configs_dir: str = None,
    dry_run: bool = False,
    slurm_kwargs: dict = None,
    config_filter: list = None,
    job_type: str = "both",
    split_eval_configs: bool = True,
    eval_types: list = None,
):
    """
    Submit HPO and/or evaluation jobs.
    
    Args:
        configs_dir: Directory with HPO config files
        eval_configs_dir: Directory with eval config files
        dry_run: If True, print jobs without submitting
        slurm_kwargs: Additional SLURM parameters
        config_filter: Filter configs by name substring
        job_type: 'hpo', 'eval', or 'both'
        split_eval_configs: If True (default), create a separate SLURM job for each
            eval config type. Pass False (--no-split-eval-configs) to combine them
            into a single job.
        eval_types: Subset of eval config types to submit. Defaults to all three:
            ['std', 'author', 'hpo']. Ignored when split_eval_configs is False
            (all types are passed together in that case).
    """
    # Validate and default eval_types
    if eval_types is None:
        eval_types = list(EVAL_CONFIG_TYPES)
    else:
        invalid = [t for t in eval_types if t not in EVAL_CONFIG_TYPES]
        if invalid:
            print(f"ERROR: Unknown eval type(s): {invalid}. Valid options: {EVAL_CONFIG_TYPES}")
            sys.exit(1)

    hpo_configs = []
    eval_configs = []
    
    # Discover HPO configs
    if job_type in ["hpo", "both"]:
        hpo_configs = discover_configs(configs_dir)
        if not hpo_configs:
            print(f"No HPO config files found in {configs_dir}")
        else:
            print(f"Found {len(hpo_configs)} HPO config(s) in {configs_dir}:")
            for c in hpo_configs:
                print(f"  {c}")
    
    # Discover eval configs
    if job_type in ["eval", "both"]:
        if eval_configs_dir:
            eval_configs = discover_eval_configs(eval_configs_dir)
            if not eval_configs:
                print(f"No eval config files found in {eval_configs_dir}")
            else:
                print(f"Found {len(eval_configs)} eval config(s) in {eval_configs_dir}:")
                for c in eval_configs:
                    print(f"  {c}")
    
    # Check that we found at least something to submit
    if not hpo_configs and not eval_configs:
        print("ERROR: No config files found to submit")
        sys.exit(1)

    # Apply optional name filter
    if config_filter:
        hpo_configs_unfiltered = hpo_configs
        eval_configs_unfiltered = eval_configs
        
        hpo_configs = [
            c for c in hpo_configs
            if any(f in os.path.basename(c) for f in config_filter)
        ]
        eval_configs = [
            c for c in eval_configs
            if any(f in os.path.basename(c) for f in config_filter)
        ]
        
        if not hpo_configs and not eval_configs:
            print(
                f"No configs matched the filter(s): {config_filter}\n"
                f"Available HPO configs:\n"
                + "\n".join(f"  {os.path.basename(c)}" for c in hpo_configs_unfiltered)
                + f"\nAvailable eval configs:\n"
                + "\n".join(f"  {os.path.basename(c)}" for c in eval_configs_unfiltered)
            )
            sys.exit(1)

    if dry_run:
        print("\n[dry-run] Jobs that would be submitted:")
        for config_file in hpo_configs:
            with open(config_file) as f:
                cfg = json.load(f)
            name = cfg.get("experiment_name", os.path.basename(config_file))
            print(f"  [HPO]  {name}")
        for config_file in eval_configs:
            with open(config_file) as f:
                cfg = json.load(f)
            name = cfg.get("experiment_name", os.path.basename(config_file))
            if split_eval_configs:
                for t in eval_types:
                    print(f"  [EVAL] {name} ({t})")
            else:
                types_str = " ".join(eval_types)
                print(f"  [EVAL] {name} (types: {types_str})")
        print("\n[dry-run] No jobs submitted.")
        return

    resources = {**DEFAULT_SLURM, **(slurm_kwargs or {})}

    # Log directory for submitit's own stderr/stdout
    log_dir = os.path.join(os.path.dirname(__file__), "slurm_logs", "%j")
    os.makedirs(os.path.dirname(log_dir), exist_ok=True)

    executor = submitit.AutoExecutor(folder=log_dir)
    executor.update_parameters(**resources)

    jobs = []
    
    # Submit HPO jobs
    for config_file in hpo_configs:
        with open(config_file) as f:
            cfg = json.load(f)

        experiment_name = cfg.get("experiment_name", os.path.basename(config_file))

        # Per-job name so SLURM output files are identifiable
        executor.update_parameters(name=f"hpo_{experiment_name}")

        job = executor.submit(run_hpo_via_subprocess, config_file)
        jobs.append(("HPO", experiment_name, job))
        print(f"  Submitted HPO '{experiment_name}' -> job id {job.job_id}")
    
    # Submit eval jobs
    for config_file in eval_configs:
        with open(config_file) as f:
            cfg = json.load(f)

        experiment_name = cfg.get("experiment_name", os.path.basename(config_file))
        
        if split_eval_configs:
            # Submit a separate job for each requested config type
            for config_type in eval_types:
                executor.update_parameters(name=f"eval_{experiment_name}_{config_type}")
                job = executor.submit(run_eval_via_subprocess, config_file, config_type)
                jobs.append(("EVAL", f"{experiment_name} ({config_type})", job))
                print(f"  Submitted EVAL '{experiment_name} ({config_type})' -> job id {job.job_id}")
        else:
            # Submit a single job for all requested config types
            types_arg = " ".join(eval_types) if eval_types != EVAL_CONFIG_TYPES else None
            executor.update_parameters(name=f"eval_{experiment_name}")
            job = executor.submit(run_eval_via_subprocess, config_file, types_arg)
            jobs.append(("EVAL", experiment_name, job))
            print(f"  Submitted EVAL '{experiment_name}' -> job id {job.job_id}")

    print(f"\nAll {len(jobs)} job(s) submitted successfully.")
    print("Job IDs:")
    for jtype, name, job in jobs:
        print(f"  [{jtype}] {name:50s}  {job.job_id}")


def main():
    default_configs_dir = os.path.join(os.path.dirname(__file__), "configs")
    default_eval_configs_dir = os.path.join(os.path.dirname(__file__), "eval")

    parser = argparse.ArgumentParser(
        description="Submit all vnncomp HPO and evaluation experiments via submitit (SLURM)"
    )
    parser.add_argument(
        "--configs-dir",
        default=default_configs_dir,
        help=f"Directory containing hpo_vnncomp*.json config files (default: {default_configs_dir})",
    )
    parser.add_argument(
        "--eval-configs-dir",
        default=default_eval_configs_dir,
        help=f"Directory containing eval_vnncomp*.json config files (default: {default_eval_configs_dir})",
    )
    parser.add_argument(
        "--configs",
        nargs="+",
        metavar="SUBSTR",
        default=None,
        help=(
            "Only submit configs whose filename contains at least one of the "
            "given substrings (e.g. --configs cifar mnist). "
            "When omitted, all configs are submitted."
        ),
    )
    parser.add_argument(
        "--type",
        choices=["hpo", "eval", "both"],
        default="both",
        help="Job type to submit: 'hpo', 'eval', or 'both' (default: both)",
    )
    parser.add_argument(
        "--no-split-eval-configs",
        dest="split_eval_configs",
        action="store_false",
        default=True,
        help=(
            "Combine all eval config types into a single SLURM job instead of "
            "submitting one job per type (default: split into separate jobs)"
        ),
    )
    parser.add_argument(
        "--eval-types",
        nargs="+",
        metavar="TYPE",
        choices=EVAL_CONFIG_TYPES,
        default=None,
        help=(
            "Eval config types to submit. One or more of: std, author, hpo. "
            "When omitted, all three are submitted. "
            "Example: --eval-types hpo  or  --eval-types std hpo"
        ),
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="List configs that would be submitted without actually submitting",
    )
    # Allow overriding a few key SLURM params from the command line
    parser.add_argument("--partition", default=None, help="SLURM partition")
    parser.add_argument("--account", default=None, help="Compute project account, e.g. rwth0123 (--account)")
    parser.add_argument("--time", default=None, help="Wall-clock time limit, e.g. 48:00:00")
    parser.add_argument("--mem-per-cpu", default=None, help="Memory per CPU, e.g. 4G")
    parser.add_argument("--gpus", type=int, default=None, help="Number of GPUs (passed as --gres=gpu:N)")

    args = parser.parse_args()

    overrides = {}
    if args.partition:
        overrides["slurm_partition"] = args.partition
    if args.account:
        overrides["slurm_account"] = args.account
    if args.time:
        overrides["slurm_time"] = args.time
    if args.mem_per_cpu:
        overrides["slurm_mem_per_cpu"] = args.mem_per_cpu
    if args.gpus is not None:
        overrides["slurm_gres"] = f"gpu:{args.gpus}"

    submit_all(
        configs_dir=args.configs_dir,
        eval_configs_dir=args.eval_configs_dir,
        dry_run=args.dry_run,
        slurm_kwargs=overrides,
        config_filter=args.configs,
        job_type=args.type,
        split_eval_configs=args.split_eval_configs,
        eval_types=args.eval_types,
    )


if __name__ == "__main__":
    main()