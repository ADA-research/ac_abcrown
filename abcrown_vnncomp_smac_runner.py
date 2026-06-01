import json
import pickle
import sys
import time
import traceback
import os
import yaml

from abCROWN.complete_verifier.abcrown import ABCROWN
from abCROWN.complete_verifier.read_vnnlib import read_vnnlib
from util import NumpyEncoder, get_abcrown_standard_conf, nested_set, resolve_pgd_preset

MAX_LOSS = 2**30

def run_abcrown_vnncomp(config, seed, instance, benchmark_dir, no_cores=28, par_factor=10):
    print(config, seed, instance)
    # instance is a string like "onnx_path|vnnlib_path|timeout"
    onnx_rel_path, vnnlib_rel_path, timeout_str = instance.split('|')
    timeout = float(timeout_str)
    
    onnx_path = os.path.join(benchmark_dir, onnx_rel_path)
    vnnlib_path = os.path.join(benchmark_dir, vnnlib_rel_path)
    
    std_conf = get_abcrown_standard_conf(timeout=timeout, no_cores=no_cores)
    
    # Configure for pure ONNX model
    if 'name' in std_conf['model']:
        del std_conf['model']['name']
    std_conf['model']['onnx_path'] = onnx_path
    std_conf['model']['path'] = None
    
    std_conf['specification']['vnnlib_path'] = vnnlib_path
    
    timestamp = time.time()
    
    config = json.loads(json.dumps(dict(config), cls=NumpyEncoder))
    config = resolve_pgd_preset(config)
    
    config['general:output_file'] = f'/tmp/out_vnncomp_{timestamp}.pkl'
    config['general:save_output'] = True

    print("SMAC Config:")
    print(json.dumps(config, indent=2))
    
    for param, value in config.items():
        keys = param.split(":")
        if keys[-1] in ['vnnlib_path', 'onnx_path', 'timeout', 'csv_name', 'root_path', 'seed', 'specification_path']:
            continue
        nested_set(std_conf, keys, value)
    
    std_conf['attack']['cex_path'] = f'/tmp/cex_vnncomp_{timestamp}.pkl'

    # Write configuration
    conf_path = f"/tmp/smac_vnncomp_conf_{timestamp}.yaml"
    with open(conf_path, "w", encoding='u8') as f:
        yaml.dump(std_conf, f)
    
    abcrown_instance = ABCROWN(
        ['--config', conf_path]
    )
    
    # Precompile VNN-LIB s.t. each run can access the cache
    _ = read_vnnlib(vnnlib_path)
    
    running_time = MAX_LOSS
    
    start_time = time.time()
    try:
        verification_res = abcrown_instance.main()
        print("VERIFICATION RESULT:", verification_res)
    except Exception as e:
        print(type(e), e)
        print(traceback.format_exc())
        return MAX_LOSS, 'unknown'
    end_time = time.time()
    
    os.system(f'rm {conf_path}')

    try:
        with open(config['general:output_file'], 'rb') as f:
            result_dict = pickle.load(f)
        result = result_dict['results']
    except Exception as e:
        print("Failed to read output file, traceback:")
        print(traceback.format_exc())
        result = 'unknown'
    
    if result in ['unknown', 'timeout']:
        print("PENALISING RUNNING TIME DUE TO TIMEOUT!")
        running_time = timeout * par_factor
    else:
        running_time = end_time - start_time
    
    return running_time, {"running_time": running_time, "result": result}

if __name__ == "__main__":
    args_path = sys.argv[1]
    result_path = sys.argv[2]
    
    with open(args_path, 'rb') as f:
        kwargs = pickle.load(f)
    
    running_time, additional_info = run_abcrown_vnncomp(**kwargs)
    
    with open(result_path, 'wb') as f:
        pickle.dump((running_time, additional_info), f)
    
    sys.exit(0)
