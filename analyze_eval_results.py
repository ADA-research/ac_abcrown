"""
Analysis and visualization script for VNN-COMP evaluation results.
Computes PAR10 scores and generates comparative plots.
"""

import os
import json
import glob
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path
import argparse

# Configure plotting style
sns.set_style("whitegrid")
plt.rcParams['figure.figsize'] = (12, 6)

MAX_LOSS = 2**30


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def extract_timeout_from_instance(instance_name):
    """
    Extract timeout value in seconds from instance name.
    Instance format: onnx_path|vnnlib_path|timeout_seconds
    Returns timeout as float, or None if not found.
    """
    try:
        parts = instance_name.split('|')
        if len(parts) >= 3:
            return float(parts[-1])
    except (ValueError, IndexError):
        pass
    return None


def penalise_times(times, statuses, instances, max_penalty_multiplier=10):
    """
    Return a per-instance array of penalised runtimes.
    Solved (sat/unsat) instances keep their actual time.
    Unsolved instances get max_penalty_multiplier * per-instance timeout.

    Raises ValueError loudly if instances is missing or a timeout cannot be
    parsed, so bad data is never silently swallowed.
    """
    times = np.array(times, dtype=float)
    result = times.copy()

    invalid = np.array([s not in ('sat', 'unsat') for s in statuses])

    if not np.any(invalid):
        return result

    if instances is None:
        raise ValueError("instances must be provided to compute penalties")

    for i, is_invalid in enumerate(invalid):
        if not is_invalid:
            continue
        timeout = extract_timeout_from_instance(instances[i])
        if timeout is None:
            raise ValueError(
                f"Could not extract timeout from instance name: {instances[i]!r}"
            )
        result[i] = max_penalty_multiplier * timeout

    return result


def par10_score(times, statuses, instances, max_penalty_multiplier=10):
    """
    Compute PAR10 (Penalized Average Runtime) score.
    For sat/unsat instances: use actual runtime.
    For timeout/unknown instances: use max_penalty_multiplier * instance_timeout.

    Args:
        times: array of runtimes
        statuses: list of result statuses (sat/unsat/timeout/unknown)
        instances: list of instance names (to extract per-instance timeout values)
        max_penalty_multiplier: multiplier for timeout penalty (default 10)
    """
    times = np.array(times, dtype=float)
    if len(times) == 0:
        return np.inf
    penalised = penalise_times(times, statuses, instances,
                               max_penalty_multiplier=max_penalty_multiplier)
    return float(np.mean(penalised))


# ---------------------------------------------------------------------------
# Data loading
# ---------------------------------------------------------------------------

CONFIG_TYPES = ('std', 'author', 'hpo')


def _parse_bench_dir(bench_dir):
    """
    Parse a benchmark directory name into (bench_key, config_type, job_id).

    Handles two directory naming conventions:

    1. Config-specific:  eval_vnncomp_<bench>_<config>_<job_id>
       e.g. eval_vnncomp_mnist_hpo_12345  ->  ('mnist', 'hpo', 12345)

    2. Fused (all configs together):  eval_vnncomp_<bench>_<job_id>
       e.g. eval_vnncomp_mnist_12345     ->  ('mnist', None, 12345)

    The job ID is the trailing run of all-digit tokens.
    config_type is None when the directory name contains no recognised config
    token immediately before the job ID (i.e. it is a fused directory).

    Returns:
        (bench_key, config_type, job_id)
        config_type is one of 'std'/'author'/'hpo', or None for fused dirs.
        job_id is an int, or -1 if no trailing digits were found.
    """
    bench_name = os.path.basename(bench_dir)
    parts = bench_name.replace('eval_vnncomp_', '').split('_')

    # Strip trailing all-digit tokens to find the job ID
    job_id_start = len(parts)
    for i in range(len(parts) - 1, -1, -1):
        if parts[i].isdigit():
            job_id_start = i
        else:
            break

    job_id = int(''.join(parts[job_id_start:])) if job_id_start < len(parts) else -1
    name_parts = parts[:job_id_start]  # everything before the job digits

    # Check whether the last name token is a recognised config type
    if name_parts and name_parts[-1] in CONFIG_TYPES:
        config_type = name_parts[-1]
        bench_key   = '_'.join(name_parts[:-1]) if len(name_parts) > 1 else name_parts[0]
    else:
        config_type = None
        bench_key   = '_'.join(name_parts) if name_parts else ''

    return bench_key, config_type, job_id


def _find_config_file(bench_dir, config_type):
    """
    Return the path to the result file for config_type inside bench_dir,
    or None if no usable file exists.

    Checks results_<config_type>.json first, then a unified results.json
    that contains a '<config_type>_config' key.  Does a lightweight JSON
    peek for the unified case to confirm the key is present.
    """
    per_config = os.path.join(bench_dir, f'results_{config_type}.json')
    if os.path.exists(per_config):
        return per_config

    unified = os.path.join(bench_dir, 'results.json')
    if os.path.exists(unified):
        try:
            with open(unified) as f:
                data = json.load(f)
            if f'{config_type}_config' in data:
                return unified
        except Exception:
            pass

    return None


def _collect_best_sources(results_dirs):
    """
    Scan all results directories and determine, for each
    (bench_key, config_type) pair, which file to load.

    Selection rule: for each config type independently, pick the directory
    that (a) **actually contains** a result file for that config type, and
    (b) has the highest Slurm job ID among all such directories.  A directory
    with a higher job ID but no file for a given config type is simply ignored
    for that config type — it does not displace a lower-job-ID directory that
    does have the file.

    Ties in job ID are broken by later position in results_dirs.

    Returns:
        best : dict[(bench_key, config_type) -> (job_id, bench_dir, result_file)]
    """
    # (bench_key, config_type) -> (job_id, bench_dir, result_file)
    best: dict = {}

    for results_dir in results_dirs:
        bench_dirs = glob.glob(os.path.join(results_dir, "eval_vnncomp_*"))
        for bench_dir in sorted(bench_dirs):
            bench_name = os.path.basename(bench_dir)
            if '.old' in bench_name:
                print(f"  [skip] Old results directory: {bench_dir}")
                continue

            bench_key, config_type_from_name, job_id = _parse_bench_dir(bench_dir)
            if not bench_key:
                continue

            # Determine which config types to probe in this directory
            if config_type_from_name is not None:
                candidates = [config_type_from_name]
            else:
                candidates = list(CONFIG_TYPES)

            for ct in candidates:
                result_file = _find_config_file(bench_dir, ct)
                if result_file is None:
                    # This directory has no data for ct — don't compete for it
                    continue

                key = (bench_key, ct)
                existing = best.get(key)
                if existing is None or job_id > existing[0]:
                    best[key] = (job_id, bench_dir, result_file)

    return best


def _load_config_file(result_file, config_type):
    """
    Load and return result data for config_type from result_file.

    result_file may be a per-config file (results_<config_type>.json) or a
    unified results.json.  Returns the data dict, or None on error.
    """
    try:
        with open(result_file) as f:
            data = json.load(f)
        key = f'{config_type}_config'
        return data[key] if key in data else data
    except Exception as e:
        print(f"  [warning] Could not load {result_file}: {e}")
        return None


def load_evaluation_results(results_dirs):
    """
    Load all evaluation results from one or more results directories.

    Selection logic
    ---------------
    For each (benchmark, config_type) pair the directory with the **highest
    Slurm job ID** is used, evaluated *independently* per config type.  This
    correctly handles the case where std/author/hpo results live in separate
    directories with different job IDs, as well as fused directories that
    contain all config types together.

    A config-specific directory (e.g. eval_vnncomp_mnist_hpo_67890) always
    beats a fused directory with the same job ID.

    The user is shown a selection table before any files are read, and every
    file that is actually loaded is printed.

    Args:
        results_dirs: str or list of str — paths to search for eval_vnncomp_*
                      directories.

    Returns:
        dict[bench_key -> dict[config_type -> result_data]]
    """
    if isinstance(results_dirs, str):
        results_dirs = [results_dirs]

    print(f"\nSearching {len(results_dirs)} results "
          f"director{'y' if len(results_dirs) == 1 else 'ies'}:")
    for d in results_dirs:
        print(f"  {d}")

    best = _collect_best_sources(results_dirs)

    if not best:
        return {}

    # ---- Report selection table -------------------------------------------
    # Group by bench_key for a readable display
    bench_keys = sorted({bk for bk, _ in best})
    col_w = max(len(k) for k in bench_keys)

    print("\nSelected sources (highest Slurm job ID per benchmark × config type):")
    for bench_key in bench_keys:
        for config_type in CONFIG_TYPES:
            key = (bench_key, config_type)
            if key not in best:
                continue
            job_id, bench_dir, result_file = best[key]
            job_str = f"job_id={job_id}" if job_id >= 0 else "no job id"
            print(f"  {bench_key:<{col_w}}  {config_type:<6}  [{job_str}]  {result_file}")

    # ---- Load results ------------------------------------------------------
    print()
    results: dict = {}
    for bench_key in bench_keys:
        bench_results = {}
        for config_type in CONFIG_TYPES:
            key = (bench_key, config_type)
            if key not in best:
                continue
            _, _, result_file = best[key]
            data = _load_config_file(result_file, config_type)
            if data is not None:
                bench_results[config_type] = data
                print(f"  [loaded] {bench_key}  config={config_type:<6}  {result_file}")
            else:
                print(f"  [warning] {bench_key}  config={config_type}  "
                      f"failed to read {result_file}")

        if bench_results:
            results[bench_key] = bench_results
        else:
            print(f"  [warning] No results loaded for benchmark '{bench_key}'")

    return results


def extract_times(result_data, config_type):
    """
    Extract times, instance names, and statuses for a given config type.
    Returns tuple of (times_array, instances_list, statuses_list).
    """
    times = []
    instances = []
    statuses = []

    if config_type not in result_data:
        return np.array(times, dtype=float), instances, statuses

    config_results = result_data[config_type]
    if not isinstance(config_results, dict):
        return np.array(times, dtype=float), instances, statuses

    for instance, result_info in config_results.items():
        if not isinstance(result_info, dict) or 'time' not in result_info:
            continue

        times.append(result_info['time'])
        instances.append(instance)

        result_field = result_info.get('result', None)
        if isinstance(result_field, dict):
            raw_status = str(result_field.get('result', 'unknown'))
        elif result_field is not None:
            raw_status = str(result_field)
        else:
            raw_status = 'unknown'

        raw_status = raw_status.lower().strip()
        if 'unsat' in raw_status:
            status = 'unsat'
        elif 'sat' in raw_status:
            status = 'sat'
        elif 'timeout' in raw_status or 'exceed' in raw_status:
            status = 'timeout'
        else:
            status = 'unknown'

        statuses.append(status)

    return np.array(times, dtype=float), instances, statuses


# ---------------------------------------------------------------------------
# Statistics
# ---------------------------------------------------------------------------

def compute_benchmark_stats(results):
    """
    Compute statistics per benchmark and config type.
    Returns a DataFrame with benchmark-level statistics.
    """
    stats = []

    for benchmark, bench_data in sorted(results.items()):
        for config_type in ('std', 'author', 'hpo'):
            times, instances, statuses = extract_times(bench_data, config_type)

            if len(times) == 0:
                continue

            par10 = par10_score(times, statuses=statuses, instances=instances)

            statuses_arr = np.array(statuses)
            solved_mask  = (statuses_arr == 'sat') | (statuses_arr == 'unsat')
            timeout_mask = statuses_arr == 'timeout'
            unknown_mask = statuses_arr == 'unknown'

            solved  = int(np.sum(solved_mask))
            timeout = int(np.sum(timeout_mask))
            unknown = int(np.sum(unknown_mask))

            solved_times = times[solved_mask]
            avg_time    = float(np.mean(solved_times))   if solved > 0 else np.inf
            median_time = float(np.median(solved_times)) if solved > 0 else np.inf

            stats.append({
                'Benchmark':   benchmark,
                'Config':      config_type,
                'PAR10':       par10,
                'Solved':      solved,
                'Timeout':     timeout,
                'Unknown':     unknown,
                'Total':       len(times),
                'Avg Time':    avg_time,
                'Median Time': median_time,
            })

    return pd.DataFrame(stats)


def create_par10_table(stats_df):
    """Print and return a PAR10 summary table per benchmark."""
    par10_pivot = stats_df.pivot(index='Benchmark', columns='Config', values='PAR10')
    print("\n" + "=" * 70)
    print("PAR10 SCORES PER BENCHMARK")
    print("=" * 70)
    print(par10_pivot.to_string())
    print()
    return par10_pivot


def create_status_table(stats_df):
    """
    Print and return a table of solved/timeout/unknown counts per benchmark,
    summed across all config types.
    """
    # FIX: pull Timeout and Unknown directly from stats_df (computed per-row
    # in compute_benchmark_stats) instead of re-deriving them from Total-Solved,
    # which previously double-counted and always gave Unknown=0.
    status_table = (
        stats_df
        .groupby('Benchmark')[['Solved', 'Timeout', 'Unknown', 'Total']]
        .sum()
    )

    print("\n" + "=" * 70)
    print("STATUS COUNTS PER BENCHMARK (summed across configs)")
    print("=" * 70)
    print(status_table.to_string())
    print()
    return status_table


def create_status_comparison_table(stats_df):
    """
    Print and return a table comparing solved/timeout/unknown across
    std / hpo / author configs.
    """
    # FIX: pivot Timeout and Unknown directly from stats_df instead of
    # computing them as Total-Solved (which always yielded Unknown=0).
    comparison_table = stats_df.pivot_table(
        index='Benchmark',
        columns='Config',
        values=['Solved', 'Timeout', 'Unknown'],
        aggfunc='sum',
        fill_value=0,
    )

    # Reorder columns: group by config for easy reading
    ordered_cols = []
    for config in ('std', 'hpo', 'author'):
        for metric in ('Solved', 'Timeout', 'Unknown'):
            col = (metric, config)
            if col in comparison_table.columns:
                ordered_cols.append(col)

    comparison_table = comparison_table[ordered_cols]

    print("\n" + "=" * 70)
    print("STATUS COUNTS COMPARISON PER BENCHMARK")
    print("=" * 70)
    print(comparison_table.to_string())
    print()
    return comparison_table


# ---------------------------------------------------------------------------
# VNN-COMP scoring
# ---------------------------------------------------------------------------

VNNCOMP_POINTS_PER_SOLVED = 10


def compute_vnncomp_scores(results):
    """
    Compute VNN-COMP style scores for each (benchmark, config) pair.

    Scoring rules
    -------------
    1. Each solved instance (SAT or UNSAT) earns VNNCOMP_POINTS_PER_SOLVED
       raw points.
    2. Per benchmark, each config's normalised score is:
           (raw_points / best_raw_points_on_this_benchmark) * 100
       where best_raw_points is the maximum across all configs that have data
       for this benchmark.  The best config scores 100; others score a
       proportional percentage.  A config with 0 raw points scores 0.
    3. The aggregate normalised score is the sum of normalised scores across
       all benchmarks (identical to the official VNN-COMP methodology).

    Returns
    -------
    scores_df : pd.DataFrame
        Columns: Benchmark, Config, RawPoints, NormalisedScore
        One row per (benchmark, config) pair that has data.
    """
    rows = []

    # First pass: collect raw points per (benchmark, config)
    for benchmark, bench_data in sorted(results.items()):
        for config_type in CONFIG_TYPES:
            times, instances, statuses = extract_times(bench_data, config_type)
            if len(times) == 0:
                continue
            statuses_arr = np.array(statuses)
            solved = int(np.sum((statuses_arr == 'sat') | (statuses_arr == 'unsat')))
            raw_points = solved * VNNCOMP_POINTS_PER_SOLVED
            rows.append({
                'Benchmark': benchmark,
                'Config':    config_type,
                'RawPoints': raw_points,
            })

    if not rows:
        return pd.DataFrame(columns=['Benchmark', 'Config', 'RawPoints', 'NormalisedScore'])

    scores_df = pd.DataFrame(rows)

    # Second pass: normalise within each benchmark
    best_per_bench = scores_df.groupby('Benchmark')['RawPoints'].transform('max')
    scores_df['NormalisedScore'] = np.where(
        best_per_bench > 0,
        scores_df['RawPoints'] / best_per_bench * 100.0,
        0.0,
    )

    return scores_df


def create_vnncomp_score_tables(scores_df):
    """
    Print per-benchmark and aggregated VNN-COMP score tables.
    Returns (per_bench_pivot, agg_df).
    """
    # --- Per-benchmark table ------------------------------------------------
    per_bench = scores_df.pivot(
        index='Benchmark', columns='Config', values='NormalisedScore'
    )
    # Reorder columns to a consistent order, keeping only those present
    col_order = [c for c in CONFIG_TYPES if c in per_bench.columns]
    per_bench = per_bench[col_order]

    raw_bench = scores_df.pivot(
        index='Benchmark', columns='Config', values='RawPoints'
    )[col_order]

    print("\n" + "=" * 70)
    print("VNN-COMP RAW POINTS PER BENCHMARK  "
          f"({VNNCOMP_POINTS_PER_SOLVED} pts per solved instance)")
    print("=" * 70)
    print(raw_bench.to_string())
    print()

    print("=" * 70)
    print("VNN-COMP NORMALISED SCORES PER BENCHMARK  "
          "(100 = best config on that benchmark)")
    print("=" * 70)
    print(per_bench.round(2).to_string())
    print()

    # --- Aggregated table ---------------------------------------------------
    agg = (
        scores_df
        .groupby('Config')['NormalisedScore']
        .sum()
        .reindex(list(CONFIG_TYPES))
        .dropna()
        .rename('AggregatedScore')
        .reset_index()
    )

    print("=" * 70)
    print("VNN-COMP AGGREGATED SCORE  (sum of normalised scores across benchmarks)")
    print("=" * 70)
    print(agg.to_string(index=False))
    print()

    return per_bench, agg


def create_vnncomp_score_plot(scores_df, output_dir='./eval_plots'):
    """
    Create two side-by-side bar charts:
      left  — normalised VNN-COMP scores per benchmark (grouped by config)
      right — aggregated score across all benchmarks
    """
    os.makedirs(output_dir, exist_ok=True)

    bar_colors = {'std': '#1f77b4', 'author': '#ff7f0e', 'hpo': '#2ca02c'}
    col_order  = [c for c in CONFIG_TYPES if c in scores_df['Config'].unique()]
    col_order_display = [display_config_name(c) for c in col_order]
    colors     = [bar_colors[c] for c in col_order]

    per_bench = scores_df.pivot(
        index='Benchmark', columns='Config', values='NormalisedScore'
    )[col_order].rename(columns=display_config_name)

    agg = (
        scores_df
        .groupby('Config')['NormalisedScore']
        .sum()
        .reindex(col_order)
    )
    agg.index = agg.index.map(display_config_name)

    fig, axes = plt.subplots(1, 2, figsize=(16, 6),
                             gridspec_kw={'width_ratios': [3, 1]})

    # Left: per-benchmark
    ax = axes[0]
    per_bench.plot(kind='bar', ax=ax, color=colors)
    ax.set_title('VNN-COMP Normalised Score per Benchmark',
                 fontsize=13, fontweight='bold')
    ax.set_ylabel('Normalised Score (100 = best on benchmark)', fontsize=11)
    ax.set_xlabel('Benchmark', fontsize=11)
    ax.set_ylim(0, 110)
    ax.axhline(100, color='grey', linewidth=0.8, linestyle='--', alpha=0.6)
    ax.legend(fontsize=9)
    ax.grid(True, alpha=0.3, axis='y')
    plt.setp(ax.xaxis.get_majorticklabels(), rotation=45, ha='right', fontsize=9)

    # Right: aggregated
    ax = axes[1]
    bars = ax.bar(col_order_display, agg.values, color=colors)
    ax.set_title('Aggregated Score', fontsize=13, fontweight='bold')
    ax.set_ylabel('Sum of Normalised Scores', fontsize=11)
    ax.set_xlabel('Config', fontsize=11)
    ax.grid(True, alpha=0.3, axis='y')
    for bar, val in zip(bars, agg.values):
        ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.5,
                f'{val:.1f}', ha='center', va='bottom', fontsize=10)

    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, 'vnncomp_scores.pdf'),
                dpi=150, bbox_inches='tight')
    plt.close()
    print("Saved VNN-COMP score plot")


def create_vnncomp_score_heatmap(scores_df, output_dir='./eval_plots'):
    """Heatmap of normalised VNN-COMP scores (benchmarks × configs)."""
    os.makedirs(output_dir, exist_ok=True)

    col_order = [c for c in CONFIG_TYPES if c in scores_df['Config'].unique()]
    per_bench = scores_df.pivot(
        index='Benchmark', columns='Config', values='NormalisedScore'
    )[col_order]

    fig, ax = plt.subplots(figsize=(6, max(4, len(per_bench) * 0.55 + 2)))
    sns.heatmap(
        per_bench, annot=True, fmt='.1f', cmap='YlGn', ax=ax,
        vmin=0, vmax=100,
        cbar_kws={'label': 'Normalised Score'},
        linewidths=0.5,
    )
    ax.set_title('VNN-COMP Normalised Score Heatmap', fontsize=14, fontweight='bold')
    ax.set_xlabel('Configuration', fontsize=12)
    ax.set_ylabel('Benchmark', fontsize=12)

    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, 'vnncomp_score_heatmap.pdf'),
                dpi=150, bbox_inches='tight')
    plt.close()
    print("Saved VNN-COMP score heatmap")


# ---------------------------------------------------------------------------
# Plot helpers
# ---------------------------------------------------------------------------

def get_status_color(status):
    """Map status string to a plot colour."""
    return {
        'sat':     '#2ecc71',
        'unsat':   '#3498db',
        'timeout': '#e74c3c',
        'unknown': '#95a5a6',
    }.get(status.lower(), '#95a5a6')


def display_config_name(config_type):
    """Return user-friendly plot label for config type."""
    if config_type == 'std':
        return 'Default'
    if config_type == 'author':
        return 'Author'
    if config_type == 'hpo':
        return 'SMAC (ours)'
    return config_type


# ---------------------------------------------------------------------------
# Plots
# ---------------------------------------------------------------------------

def create_scatter_plots(results, output_dir='./eval_plots'):
    """
    Create scatter plots comparing configs for each benchmark.
    Uses PAR10-penalised times so unsolved instances appear at 10*timeout
    instead of MAX_LOSS, keeping log-scale axes readable.
    Points are coloured by status (sat/unsat/timeout/unknown).
    """
    os.makedirs(output_dir, exist_ok=True)

    for benchmark, bench_data in sorted(results.items()):
        times_std,    instances_std,    statuses_std    = extract_times(bench_data, 'std')
        times_hpo,    instances_hpo,    statuses_hpo    = extract_times(bench_data, 'hpo')
        times_author, instances_author, statuses_author = extract_times(bench_data, 'author')

        # Penalise so unsolved instances land at 10*timeout, not MAX_LOSS
        if len(times_std) > 0:
            times_std    = penalise_times(times_std,    statuses_std,    instances_std)
        if len(times_hpo) > 0:
            times_hpo    = penalise_times(times_hpo,    statuses_hpo,    instances_hpo)
        if len(times_author) > 0:
            times_author = penalise_times(times_author, statuses_author, instances_author)

        fig, axes = plt.subplots(1, 2, figsize=(14, 6))

        # --- default vs HPO ---
        ax = axes[0]
        if len(times_std) > 0 and len(times_hpo) > 0:
            std_idx = {inst: i for i, inst in enumerate(instances_std)}
            hpo_idx = {inst: i for i, inst in enumerate(instances_hpo)}
            common  = sorted(set(instances_std) & set(instances_hpo))

            if common:
                si = [std_idx[inst] for inst in common]
                hi = [hpo_idx[inst] for inst in common]

                pt_std      = times_std[si]
                pt_hpo      = times_hpo[hi]
                pt_statuses = [statuses_std[i] for i in si]

                for status in ('sat', 'unsat', 'timeout', 'unknown'):
                    mask = np.array(pt_statuses) == status
                    if np.any(mask):
                        ax.scatter(pt_std[mask], pt_hpo[mask],
                                   label=status.upper(), alpha=0.7, s=50,
                                   color=get_status_color(status))

                diag_min = min(pt_std.min(), pt_hpo.min())
                diag_max = max(pt_std.max(), pt_hpo.max())
                ax.plot([diag_min, diag_max], [diag_min, diag_max],
                        'r--', label='Equal', linewidth=2, alpha=0.5)

                ax.set_xscale('log')
                ax.set_yscale('log')
                ax.set_xlabel('Default Config Time (s, log scale)', fontsize=12)
                ax.set_ylabel('HPO Config Time (s, log scale)', fontsize=12)
                ax.set_title(f'{benchmark}: default vs HPO ({len(common)} instances)',
                             fontsize=13, fontweight='bold')
                ax.legend(loc='best')
                ax.grid(True, alpha=0.3, which='both')
            else:
                ax.set_visible(False)
        else:
            ax.set_visible(False)

        # --- Author vs HPO ---
        ax = axes[1]
        if len(times_author) > 0 and len(times_hpo) > 0:
            author_idx = {inst: i for i, inst in enumerate(instances_author)}
            hpo_idx    = {inst: i for i, inst in enumerate(instances_hpo)}
            common     = sorted(set(instances_author) & set(instances_hpo))

            if common:
                ai = [author_idx[inst] for inst in common]
                hi = [hpo_idx[inst]    for inst in common]

                pt_author   = times_author[ai]
                pt_hpo      = times_hpo[hi]
                pt_statuses = [statuses_author[i] for i in ai]

                for status in ('sat', 'unsat', 'timeout', 'unknown'):
                    mask = np.array(pt_statuses) == status
                    if np.any(mask):
                        ax.scatter(pt_author[mask], pt_hpo[mask],
                                   label=status.upper(), alpha=0.7, s=50,
                                   color=get_status_color(status))

                diag_min = min(pt_author.min(), pt_hpo.min())
                diag_max = max(pt_author.max(), pt_hpo.max())
                ax.plot([diag_min, diag_max], [diag_min, diag_max],
                        'r--', label='Equal', linewidth=2, alpha=0.5)

                ax.set_xscale('log')
                ax.set_yscale('log')
                ax.set_xlabel('Author Config Time (s, log scale)', fontsize=12)
                ax.set_ylabel('HPO Config Time (s, log scale)', fontsize=12)
                ax.set_title(f'{benchmark}: Author vs HPO ({len(common)} instances)',
                             fontsize=13, fontweight='bold')
                ax.legend(loc='best')
                ax.grid(True, alpha=0.3, which='both')
            else:
                ax.set_visible(False)
        else:
            ax.set_visible(False)

        plt.tight_layout()
        plt.savefig(os.path.join(output_dir, f'scatter_{benchmark}.pdf'),
                    dpi=150, bbox_inches='tight')
        plt.close()
        print(f"Saved scatter plot for {benchmark}")


def create_boxplots(results, output_dir='./eval_plots'):
    """
    Create per-benchmark boxplots of penalised runtime distributions.

    One figure per benchmark, with one box per available config (std/author/hpo).
    Times are PAR10-penalised (unsolved = 10*timeout) so the log y-axis stays
    meaningful — no MAX_LOSS outliers distorting the scale.
    """
    os.makedirs(output_dir, exist_ok=True)

    configs = ('std', 'author', 'hpo')
    colors  = {'std': '#1f77b4', 'author': '#ff7f0e', 'hpo': '#2ca02c'}

    for benchmark, bench_data in sorted(results.items()):
        data_per_config = {}
        for config in configs:
            times, instances, statuses = extract_times(bench_data, config)
            if len(times) == 0:
                continue
            data_per_config[config] = penalise_times(times, statuses, instances)

        if not data_per_config:
            continue

        present_configs = list(data_per_config.keys())
        fig, ax = plt.subplots(figsize=(max(5, len(present_configs) * 2.5), 6))

        bp = ax.boxplot(
            [data_per_config[c] for c in present_configs],
            patch_artist=True,
            medianprops=dict(color='black', linewidth=2),
            whiskerprops=dict(linewidth=1.5),
            capprops=dict(linewidth=1.5),
            flierprops=dict(marker='o', markersize=4, alpha=0.5),
        )

        for patch, config in zip(bp['boxes'], present_configs):
            patch.set_facecolor(colors[config])
            patch.set_alpha(0.75)

        ax.set_yscale('log')
        ax.set_xticks(range(1, len(present_configs) + 1))
        ax.set_xticklabels([c.upper() for c in present_configs], fontsize=11)
        ax.set_xlabel('Configuration', fontsize=12)
        ax.set_ylabel('Penalised Runtime (s, log scale)', fontsize=12)
        ax.set_title(f'{benchmark}: Runtime Distribution (PAR10-penalised)',
                     fontsize=13, fontweight='bold')
        ax.grid(True, alpha=0.3, axis='y', which='both')

        plt.tight_layout()
        plt.savefig(os.path.join(output_dir, f'boxplot_{benchmark}.pdf'),
                    dpi=150, bbox_inches='tight')
        plt.close()
        print(f"Saved boxplot for {benchmark}")


def create_config_comparison_plot(stats_df, output_dir='./eval_plots'):
    """Create a combined 2x2 figure comparing configs across all benchmarks."""
    os.makedirs(output_dir, exist_ok=True)

    fig, axes = plt.subplots(2, 2, figsize=(14, 10))
    bar_colors = ['#1f77b4', '#ff7f0e', '#2ca02c']

    # (ax, column, title, ylabel, log_y, relative)
    panels = [
        (axes[0, 0], 'PAR10',       'PAR10 Score Comparison',                   'PAR10 (s)',        True,  False),
        (axes[0, 1], 'Solved',      'Solved Instances Comparison (%)',           'Solved (%)',       False, True),
        (axes[1, 0], 'Median Time', 'Median Runtime Comparison (Solved Only)',   'Median Time (s)',  False, False),
        (axes[1, 1], 'Avg Time',    'Average Runtime Comparison (Solved Only)',  'Average Time (s)', False, False),
    ]

    for ax, col, title, ylabel, log_y, relative in panels:
        pivot = stats_df.pivot(index='Benchmark', columns='Config', values=col)

        if relative and col == 'Solved':
            total_instances = stats_df.groupby('Benchmark')['Total'].max()
            pivot = pivot.div(total_instances, axis=0) * 100

        pivot = pivot.rename(columns=display_config_name)
        pivot.plot(kind='bar', ax=ax, color=bar_colors)
        ax.set_title(title, fontsize=12, fontweight='bold')
        ax.set_ylabel(ylabel, fontsize=11)
        # ax.set_xlabel('Benchmark', fontsize=11)
        if log_y:
            ax.set_yscale('log')
        ax.legend(fontsize=9)
        ax.grid(True, alpha=0.3, axis='y')
        plt.setp(ax.xaxis.get_majorticklabels(), rotation=45, ha='right', fontsize=9)

    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, 'config_comparison.pdf'),
                dpi=150, bbox_inches='tight')
    plt.close()
    print("Saved config comparison plot")


def create_config_comparison_plots(stats_df, output_dir='./eval_plots'):
    """Create individual bar plots comparing configs across all benchmarks."""
    os.makedirs(output_dir, exist_ok=True)

    bar_colors = ['#1f77b4', '#ff7f0e', '#2ca02c']

    panels = [
        ('PAR10',       'PAR10 Score Comparison',                  'PAR10 (s)',        True,  False),
        ('Solved',      'Solved Instances Comparison (Relative)',   'Solved (%)',       False, True),
        ('Median Time', 'Median Runtime Comparison (Solved Only)',  'Median Time (s)',  False, False),
        ('Avg Time',    'Average Runtime Comparison (Solved Only)', 'Average Time (s)', False, False),
    ]

    for col, title, ylabel, log_y, relative in panels:
        pivot = stats_df.pivot(index='Benchmark', columns='Config', values=col)

        if relative and col == 'Solved':
            total_instances = stats_df.groupby('Benchmark')['Total'].max()
            pivot = pivot.div(total_instances, axis=0) * 100

        pivot = pivot.rename(columns=display_config_name)

        fig, ax = plt.subplots(figsize=(12, 7))
        pivot.plot(kind='bar', ax=ax, color=bar_colors)
        # ax.set_title(title, fontsize=16, fontweight='bold')
        ax.set_ylabel(ylabel, fontsize=16)
        # ax.set_xlabel('Benchmark', fontsize=14)
        ax.set_xlabel('')
        if log_y:
            ax.set_yscale('log')
        ax.legend(fontsize=14)
        ax.tick_params(axis='both', labelsize=14)
        ax.grid(True, alpha=0.3, axis='y')
        plt.setp(ax.xaxis.get_majorticklabels(), rotation=45, ha='right', fontsize=14)

        plot_filename = (
            title.lower()
            .replace(' ', '_')
            .replace('(', '')
            .replace(')', '')
            .replace('/', '_')
        )
        plt.tight_layout()
        plt.savefig(os.path.join(output_dir, f'{plot_filename}.pdf'),
                    dpi=150, bbox_inches='tight')
        plt.close()
        print(f"Saved plot: {plot_filename}.pdf")


def create_heatmap(stats_df, output_dir='./eval_plots'):
    """Create a heatmap of PAR10 scores."""
    os.makedirs(output_dir, exist_ok=True)

    par10_pivot = stats_df.pivot(index='Benchmark', columns='Config', values='PAR10')

    fig, ax = plt.subplots(figsize=(8, max(4, len(par10_pivot) * 0.6 + 2)))
    sns.heatmap(par10_pivot, annot=True, fmt='.0f', cmap='RdYlGn_r', ax=ax,
                cbar_kws={'label': 'PAR10 (s)'}, linewidths=0.5)
    ax.set_title('PAR10 Score Heatmap', fontsize=14, fontweight='bold')
    ax.set_xlabel('Configuration', fontsize=12)
    ax.set_ylabel('Benchmark', fontsize=12)

    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, 'heatmap_par10.pdf'),
                dpi=150, bbox_inches='tight')
    plt.close()
    print("Saved heatmap")


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser(description='Analyse VNN-COMP evaluation results')
    parser.add_argument(
        '--results-dir',
        type=str,
        nargs='+',
        default=['./experiments/vnncomp_25/eval_results'],
        metavar='DIR',
        help=(
            'One or more paths to evaluation results directories. '
            'When the same benchmark appears in multiple directories, '
            'the copy with the highest Slurm job ID is used.'
        ),
    )
    parser.add_argument('--output-dir', type=str, default='./eval_plots',
                        help='Path to output plots directory')
    args = parser.parse_args()

    print("Loading evaluation results...")
    results = load_evaluation_results(args.results_dir)

    if not results:
        dirs_str = ', '.join(args.results_dir)
        print(f"No evaluation results found in: {dirs_str}")
        return

    print(f"\nLoaded results for {len(results)} benchmark(s)")

    print("\nComputing statistics...")
    stats_df = compute_benchmark_stats(results)

    create_par10_table(stats_df)
    create_status_table(stats_df)
    create_status_comparison_table(stats_df)

    print("\nComputing VNN-COMP scores...")
    scores_df = compute_vnncomp_scores(results)
    per_bench_scores, agg_scores = create_vnncomp_score_tables(scores_df)

    print("\nGenerating plots...")
    create_scatter_plots(results, args.output_dir)
    create_boxplots(results, args.output_dir)
    create_config_comparison_plot(stats_df, args.output_dir)
    create_config_comparison_plots(stats_df, args.output_dir)
    create_heatmap(stats_df, args.output_dir)
    create_vnncomp_score_plot(scores_df, args.output_dir)
    create_vnncomp_score_heatmap(scores_df, args.output_dir)

    stats_csv = os.path.join(args.output_dir, 'benchmark_stats.csv')
    stats_df.to_csv(stats_csv, index=False)

    scores_csv = os.path.join(args.output_dir, 'vnncomp_scores.csv')
    scores_df.to_csv(scores_csv, index=False)

    agg_csv = os.path.join(args.output_dir, 'vnncomp_scores_aggregated.csv')
    agg_scores.to_csv(agg_csv, index=False)

    print(f"\nSaved statistics to {stats_csv}")
    print(f"Saved VNN-COMP scores to {scores_csv}")
    print(f"Saved aggregated VNN-COMP scores to {agg_csv}")
    print(f"All plots saved to {args.output_dir}")


if __name__ == "__main__":
    main()