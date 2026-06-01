import os
import sys
import time
import yaml
import random
import json
import argparse
import pickle
import subprocess
from functools import partial
import numpy as np
import torch

from util import abcrown_config_to_smac, count_nonlinear_activations, count_onnx_inputs, count_onnx_outputs, count_onnx_parameters, smac_to_abcrown_config, NumpyEncoder, nested_set, get_abcrown_standard_conf

MAX_LOSS = 2**30

def get_hash_from_dict(dict_to_hash):
    return hash(json.dumps(dict_to_hash, sort_keys=True))

def limited_abcrown_vnncomp_eval(config, seed, instance, benchmark_dir='/tmp', work_dir='/tmp', log_path='/tmp/logs', no_cores=28, par_factor=10, fixed_config_keys=None):
    timestamp = time.time()
    _, _, timeout_str = instance.split('|')
    timeout = float(timeout_str)
    outer_timeout = timeout * 1.5 + 60  # Give ABCROWN some buffer to timeout internally first

    config = json.loads(json.dumps(dict(config), cls=NumpyEncoder))
    if fixed_config_keys is not None:
        for key, value in fixed_config_keys.items():
            config[key] = value

    abcrown_args = {
        "config": config,
        "seed": seed,
        "instance": instance,
        "benchmark_dir": benchmark_dir,
        "no_cores": no_cores,
        "par_factor": par_factor
    }

    config_hash = get_hash_from_dict(json.loads(json.dumps(dict(config), cls=NumpyEncoder)))

    args_pkl_path = f'{work_dir}/args_vnncomp_{timestamp}.pkl'
    result_path = f"{work_dir}/result_vnncomp_{timestamp}.pkl"

    with open(args_pkl_path, "wb") as f:
        pickle.dump(abcrown_args, f)

    def kill_process_tree(proc):
        try:
            import psutil
            parent = psutil.Process(proc.pid)
            children = parent.children(recursive=True)
            for child in children:
                try:
                    child.kill()
                except psutil.NoSuchProcess:
                    pass
            try:
                parent.kill()
            except psutil.NoSuchProcess:
                pass
        except Exception as e:
            print(f"Error killing process tree: {e}")
            proc.kill()  # fallback

    verification_ok = False
    stdout, stderr = b"", b""

    runner_args = [args_pkl_path, result_path]

    attempts = 1 if config.get('general:complete_verifier', None) == 'bab' else 5

    for attempt in range(attempts):
        print(f"Attempt {attempt+1}/{attempts} for instance {instance} with config hash {config_hash}")
        if attempt > 0:
            print(f"Chilling for 5 seconds before retrying...")
            time.sleep(5)

        process = None
        try:
            print(f"Running ['python3', 'abcrown_vnncomp_smac_runner.py'] + runner_args")
            process = subprocess.Popen(
                ["python3", "abcrown_vnncomp_smac_runner.py"] + runner_args,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
            )

            try:
                stdout, stderr = process.communicate(timeout=outer_timeout)
                print("Function finished successfully.")
                verification_ok = True

            except subprocess.TimeoutExpired:
                print(f"Function exceeded timeout of {outer_timeout} seconds. Killing process tree...")
                kill_process_tree(process)
                stdout, stderr = b"", b""
                print("Partial Output:", stdout.decode())
                print("Partial Error Output:", stderr.decode())
                verification_ok = False

        except Exception as e:
            print(f"Error running the process: {e}")
            if process is not None:
                kill_process_tree(process)
            stdout, stderr = b"", b""

        instance_name = instance.replace('/', '_').replace('|', '_').replace('.vnnlib', '')
        os.makedirs(f'{log_path}/{config_hash}/{instance_name}', exist_ok=True)
        with open(f'{log_path}/{config_hash}/{instance_name}/stdout.log', 'wb') as f:
            f.write(stdout)
        with open(f'{log_path}/{config_hash}/{instance_name}/stderr.log', 'wb') as f:
            f.write(stderr)

        if verification_ok:
            try:
                with open(result_path, 'rb') as f:
                    running_time, result = pickle.load(f)
                    if isinstance(result, dict):
                        result['config_hash'] = config_hash
                    elif isinstance(result, str):
                        result = {'result': result, 'config_hash': config_hash}
                    else:
                        result = {'result': 'unknown (bad format)', 'config_hash': config_hash}
                
                if result['result'] != 'unknown' or attempt == attempts - 1:
                    return running_time, result
            except:
                if attempt == attempts - 1:
                    return MAX_LOSS, {'result': 'unknown (crashed)', 'config_hash': config_hash}
        
    return MAX_LOSS, {'result': 'unknown (crashed)', 'config_hash': config_hash}

def read_instances_csv(csv_path):
    instances = []
    with open(csv_path, 'r', encoding='u8') as f:
        for line in f:
            line = line.strip()
            if not line: continue
            parts = line.split(',')
            if len(parts) >= 3:
                # Format: onnx_path, vnnlib_path, timeout
                onnx_path, vnnlib_path, timeout = parts[0], parts[1], parts[2]
                instances.append(f"{onnx_path}|{vnnlib_path}|{timeout}")
    return instances

def run_eval(config_file, config_types=None):
    with open(config_file, 'r', encoding='u8') as f:
        config = json.load(f)

    fixed_config_keys = config.get('fixed_config_keys', None)  # Extract fixed_config_keys from the config

    current_slurm_id = os.environ.get('SLURM_JOB_ID', str(random.choice(range(1000, 9999))))

    experiment_name = config.get('experiment_name', 'vnncomp_cifar100_eval')
    benchmark_dir = config['benchmark_dir']
    
    tune_on_test = config.get('tune_on_test', False)
    print(f'Evaluating on {"test" if tune_on_test else "train"} set.')
    
    instances_file_name = config.get('test_instances', 'test_instances.csv') if tune_on_test else config.get('train_instances', 'train_instances.csv')
    instances_csv_path = os.path.join(benchmark_dir, instances_file_name)
    print(f'Loading instances from {instances_csv_path}')
    
    if not os.path.isfile(instances_csv_path):
        print(f"Error: Could not find instances csv at {instances_csv_path}")
        sys.exit(1)
    
    hpo_config_path = config['hpo_config_path']
    author_config_path = config.get('author_config_path', None)
    no_cores = config['no_cores']
    results_path = config['results_path']
    seed = config.get('seed', 42)
    no_eval_instances = config.get('no_eval_instances', None)
    
    # If config_types is specified, only evaluate those configs
    if config_types is None:
        config_types = ['std', 'hpo']
        if author_config_path is not None:
            config_types.append('author')
    else:
        config_types = config_types.split(',')
        # Validate config_types
        valid_types = {'std', 'author', 'hpo'}
        invalid = set(config_types) - valid_types
        if invalid:
            print(f"Error: Invalid config types: {invalid}. Valid types are: {valid_types}")
            sys.exit(1)
    
    random.seed(seed)
    torch.manual_seed(seed)
    
    results_path = f'{results_path}/{experiment_name}_{current_slurm_id}'
    os.makedirs(f'{results_path}', exist_ok=True)
        
    work_dir = f'/tmp/{current_slurm_id}_vnncomp_eval'
    os.makedirs(work_dir, exist_ok=True)
    
    instances_list = read_instances_csv(instances_csv_path)
    
    # Select subset of instances if specified
    if no_eval_instances is not None and no_eval_instances < len(instances_list):
        instances_list = random.sample(instances_list, k=no_eval_instances)
    
    print(f'Evaluating on {len(instances_list)} instances.')
    print(f'Config types to evaluate: {", ".join(config_types)}')
    
    # Determine results file suffix based on config_types
    # If evaluating only one config type, append suffix to avoid conflicts with parallel jobs
    results_suffix = ''
    if len(config_types) == 1:
        results_suffix = f'_{config_types[0]}'
    
    if '.yaml' in hpo_config_path:
        with open(hpo_config_path, 'r', encoding='u8') as f:
            hpo_config = yaml.load(f, Loader=yaml.SafeLoader)
    elif '.json' in hpo_config_path:
        with open(hpo_config_path, 'r', encoding='u8') as f:
            hpo_config = json.load(f)
    else:
        print(f"Error: Unsupported config file format for HPO config: {hpo_config_path}")
        sys.exit(1)
    
    author_config = None
    if author_config_path is not None:
        with open(author_config_path, 'r', encoding='u8') as f:
            author_config = yaml.load(f, Loader=yaml.SafeLoader)
            author_config = abcrown_config_to_smac(author_config)
    
    # std config is loaded in runner --> no keys have to be overwritten here
    std_config = {}

    # Warm-up run with one random instance (not counted in results)
    print("\n" + "="*70)
    print("WARM-UP PHASE")
    print("="*70)
    warmup_instance = random.choice(instances_list)
    warmup_instance_name = warmup_instance.replace('/', '_').replace('|', '_').replace('.vnnlib', '')
    print(f"\nRunning warm-up on instance: {warmup_instance_name}")
    
    # Pass fixed_config_keys to limited_abcrown_vnncomp_eval
    if 'std' in config_types:
        print("  Warm-up with standard config...")
        limited_abcrown_vnncomp_eval(
            work_dir=work_dir,
            config=std_config,
            seed=seed,
            instance=warmup_instance,
            benchmark_dir=benchmark_dir,
            no_cores=no_cores,
            log_path=f'{results_path}/eval_logs/std/',
            fixed_config_keys=fixed_config_keys
        )
        print("  Standard config warm-up completed.")
    
    elif 'author' in config_types and author_config is not None:
        print("  Warm-up with author config...")
        limited_abcrown_vnncomp_eval(
            work_dir=work_dir,
            config=author_config,
            seed=seed,
            instance=warmup_instance,
            benchmark_dir=benchmark_dir,
            no_cores=no_cores,
            log_path=f'{results_path}/eval_logs/author/',
            fixed_config_keys=fixed_config_keys
        )
        print("  Author config warm-up completed.")
    
    elif 'hpo' in config_types:
        print("  Warm-up with HPO config...")
        limited_abcrown_vnncomp_eval(
            work_dir=work_dir,
            config=hpo_config,
            seed=seed,
            instance=warmup_instance,
            benchmark_dir=benchmark_dir,
            no_cores=no_cores,
            log_path=f'{results_path}/eval_logs/hpo/',
            fixed_config_keys=fixed_config_keys
        )
        print("  HPO config warm-up completed.")
    
    print("\nWarm-up phase completed. Starting evaluation...")
    print("="*70)
    
    results = {
        'instances': instances_list,
        'std_config': {},
        'hpo_config': {},
    }
    
    if author_config is not None:
        results['author_config'] = {}
    
    # Evaluate on each instance
    for idx, instance in enumerate(instances_list):
        instance_name = instance.replace('/', '_').replace('|', '_').replace('.vnnlib', '')
        print(f"\n[{idx+1}/{len(instances_list)}] Evaluating instance: {instance_name}")
        
        # Evaluate with standard config
        if 'std' in config_types:
            print("  Evaluating with standard config...")
            std_running_time, std_result = limited_abcrown_vnncomp_eval(
                work_dir=work_dir,
                config=std_config,
                seed=seed,
                instance=instance,
                benchmark_dir=benchmark_dir,
                no_cores=no_cores,
                log_path=f'{results_path}/eval_logs/std/',
                fixed_config_keys=fixed_config_keys
            )
            results['std_config'][instance] = {
                'time': std_running_time,
                'result': std_result
            }
            print(f"  Standard config: time={std_running_time:.2f}s, result={std_result.get('result', 'unknown')}")
        
        # Evaluate with author config if provided
        if 'author' in config_types and author_config is not None:
            print("  Evaluating with author config...")
            author_running_time, author_result = limited_abcrown_vnncomp_eval(
                work_dir=work_dir,
                config=author_config,
                seed=seed,
                instance=instance,
                benchmark_dir=benchmark_dir,
                no_cores=no_cores,
                log_path=f'{results_path}/eval_logs/author/',
                fixed_config_keys=fixed_config_keys
            )
            results['author_config'][instance] = {
                'time': author_running_time,
                'result': author_result
            }
            print(f"  Author config: time={author_running_time:.2f}s, result={author_result.get('result', 'unknown')}")
        
        # Evaluate with HPO config
        if 'hpo' in config_types:
            print("  Evaluating with HPO config...")
            hpo_running_time, hpo_result = limited_abcrown_vnncomp_eval(
                work_dir=work_dir,
                config=hpo_config,
                seed=seed,
                instance=instance,
                benchmark_dir=benchmark_dir,
                no_cores=no_cores,
                log_path=f'{results_path}/eval_logs/hpo/',
                fixed_config_keys=fixed_config_keys
            )
            results['hpo_config'][instance] = {
                'time': hpo_running_time,
                'result': hpo_result
            }
            print(f"  HPO config: time={hpo_running_time:.2f}s, result={hpo_result.get('result', 'unknown')}")
        
        # Save results after each instance
        with open(f'{results_path}/results{results_suffix}.json', 'w', encoding='u8') as f:
            json.dump(results, f, indent=2, cls=NumpyEncoder)
    
    # Summary statistics
    print("\n" + "="*70)
    print("EVALUATION SUMMARY")
    print("="*70)
    
    def compute_stats(config_results):
        times = [v['time'] for v in config_results.values() if v['time'] < MAX_LOSS]
        verified = sum(1 for v in config_results.values() if v['result'].get('result') == 'verified')
        timeout = sum(1 for v in config_results.values() if v['result'].get('result') == 'timeout')
        unknown = sum(1 for v in config_results.values() if v['result'].get('result') != 'verified' and v['result'].get('result') != 'timeout')
        
        return {
            'num_verified': verified,
            'num_timeout': timeout,
            'num_unknown': unknown,
            'total_time': sum(times) if times else 0,
            'avg_time': np.mean(times) if times else 0,
            'median_time': np.median(times) if times else 0,
        }
    
    std_stats = compute_stats(results['std_config'])
    hpo_stats = compute_stats(results['hpo_config'])
    
    if 'std' in config_types:
        print("\nStandard Config:")
        print(f"  Verified: {std_stats['num_verified']}/{len(instances_list)}")
        print(f"  Timeout: {std_stats['num_timeout']}/{len(instances_list)}")
        print(f"  Unknown: {std_stats['num_unknown']}/{len(instances_list)}")
        print(f"  Total time: {std_stats['total_time']:.2f}s")
        print(f"  Avg time: {std_stats['avg_time']:.2f}s")
        print(f"  Median time: {std_stats['median_time']:.2f}s")
    
    if 'author' in config_types and author_config is not None:
        author_stats = compute_stats(results['author_config'])
        print("\nAuthor Config:")
        print(f"  Verified: {author_stats['num_verified']}/{len(instances_list)}")
        print(f"  Timeout: {author_stats['num_timeout']}/{len(instances_list)}")
        print(f"  Unknown: {author_stats['num_unknown']}/{len(instances_list)}")
        print(f"  Total time: {author_stats['total_time']:.2f}s")
        print(f"  Avg time: {author_stats['avg_time']:.2f}s")
        print(f"  Median time: {author_stats['median_time']:.2f}s")
    
    if 'hpo' in config_types:
        print("\nHPO Config:")
        print(f"  Verified: {hpo_stats['num_verified']}/{len(instances_list)}")
        print(f"  Timeout: {hpo_stats['num_timeout']}/{len(instances_list)}")
        print(f"  Unknown: {hpo_stats['num_unknown']}/{len(instances_list)}")
        print(f"  Total time: {hpo_stats['total_time']:.2f}s")
        print(f"  Avg time: {hpo_stats['avg_time']:.2f}s")
        print(f"  Median time: {hpo_stats['median_time']:.2f}s")
    
    # Save summary
    summary = {}
    if 'std' in config_types:
        summary['std_config'] = std_stats
    if 'author' in config_types and author_config is not None:
        summary['author_config'] = author_stats
    if 'hpo' in config_types:
        summary['hpo_config'] = hpo_stats
    
    with open(f'{results_path}/summary{results_suffix}.json', 'w', encoding='u8') as f:
        json.dump(summary, f, indent=2, cls=NumpyEncoder)
    
    print("\nEvaluation Completed!")
    print(f"Results saved to {results_path}")

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument('--config', type=str, required=True, help='Path to eval config JSON')
    parser.add_argument('--config-types', type=str, default=None, help='Comma-separated list of config types to evaluate: std, author, hpo (default: all available)')
    args = parser.parse_args()
    print(args)
    run_eval(config_file=args.config, config_types=args.config_types)
