import onnx
import yaml
from yaml import Loader
import numpy as np
import torch
import json
import time
import torchvision
from torchvision import transforms, datasets
import onnxruntime as ort

pgd_preset_values = {
    'weak':      {'pgd_steps': 10,   'pgd_restarts': 5,  'pgd_lr_decay': 0.99, 'pgd_alpha': 0.25, 'pgd_alpha_scale': False, 'enable_mip_attack': False, 'attack_mode': 'PGD'},
    'strong':    {'pgd_steps': 100,  'pgd_restarts': 30,  'pgd_lr_decay': 0.99, 'pgd_alpha': 0.1,  'pgd_alpha_scale': False, 'enable_mip_attack': False, 'attack_mode': 'PGD'},
    'super_strong': {'pgd_steps': 200,'pgd_restarts': 100, 'pgd_lr_decay': 0.99, 'pgd_alpha': 0.01,  'pgd_alpha_scale': False, 'enable_mip_attack': False, 'attack_mode': 'PGD'},
    'extreme':   {'pgd_steps': 1000, 'pgd_restarts': 250, 'pgd_lr_decay': 0.997, 'pgd_alpha': 0.005,  'pgd_alpha_scale': False, 'enable_mip_attack': False,  'attack_mode': 'PGD'},
}

# TODO: Make number of cores and timeout adjustable
def get_abcrown_standard_conf(std_conf_path='./abcrown_standard_conf.yaml', timeout=600, no_cores=28):
    with open(std_conf_path, "r", encoding='u8') as f:
        std_conf = yaml.load(f, Loader=Loader)
    
    device = 'cuda' if torch.cuda.is_available() else 'mps' if torch.backends.mps.is_available() else 'cpu'
    
    std_conf['general']['device'] = device
    std_conf['bab']['timeout'] = timeout
    std_conf['solver']['mip']['parallel_solvers'] = no_cores
    std_conf['solver']['mip']['solver_threads'] = no_cores
    std_conf['general']['save_output'] = True
    std_conf['general']['save_adv_example'] = True
    
    return std_conf

def load_eran_mnist(data_file='./X_eran.npy', labels_file='./y_eran.npy', eps_temp=.3, normalise=True):
    X = np.load(data_file)
    labels = np.load(labels_file)
    
    if normalise:
        mean = 0.1307
        std = 0.3081
    else:
        mean = 0
        std = 1.0
    X = (X - mean) / std

    runnerup = np.copy(labels)
    X = torch.from_numpy(X.astype(np.float32))
    labels = torch.from_numpy(labels.astype(int))
    runnerup = torch.from_numpy(runnerup.astype(int))
    if eps_temp is None: eps_temp = 0.3

    eps_temp = torch.tensor(eps_temp / std).reshape(1, -1, 1, 1)
    data_max = torch.tensor((1. - mean) / std).reshape(1, -1, 1, 1)
    data_min = torch.tensor((0. - mean) / std).reshape(1, -1, 1, 1)

    print("############################")
    print("Sampled data loaded. Data already preprocessed!")
    print("Shape:", X.shape, labels.shape, runnerup.shape)
    print("X range:", X.max(), X.min(), X.mean())
    # print("epsilon:", eps_temp)
    # print("max, min:", data_max, data_min)
    print("Note runnerup label is empty here!")
    print("############################")
    
    return X, labels, data_min, data_max, eps_temp


def load_cifar(eps_temp=2/255, data_root='./data', normalise=True):
    loader = datasets.CIFAR10
    mean = np.array([0.4914, 0.4822, 0.4465]).astype(np.float32)
    std = np.array([0.2471, 0.2435, 0.2616]).astype(np.float32)
    
    normalize = transforms.Normalize(mean=mean, std=std)
    
    test_data = loader(data_root, train=False, download=True,
                       transform=transforms.Compose([transforms.ToTensor(), normalize]))
    test_data.mean = torch.tensor(mean)
    test_data.std = torch.tensor(std)
    # set data_max and data_min to be None if no clip
    data_max = torch.reshape((1. - test_data.mean) / test_data.std, (1, -1, 1, 1))
    data_min = torch.reshape((0. - test_data.mean) / test_data.std, (1, -1, 1, 1))
    eps_temp = torch.tensor(eps_temp / std).reshape(1, -1, 1, 1)
    return test_data, data_max, data_min, eps_temp

def load_eran_cifar(data_file='./X_eran_cifar.npy', labels_file='./y_eran_cifar.npy', eps_temp=.3, normalise=True):
        X = np.load(data_file)
        mean = np.array([0.4914, 0.4822, 0.4465]).reshape((1, -1, 1, 1)).astype(np.float32)
        std = np.array([0.2023, 0.1994, 0.201]).reshape((1, -1, 1, 1)).astype(np.float32)
        if normalise:
            X = (X - mean) / std

        labels = np.load(labels_file)
        runnerup = np.copy(labels)
        X = torch.from_numpy(X.astype(np.float32))
        labels = torch.from_numpy(labels.astype(int))
        runnerup = torch.from_numpy(runnerup.astype(int))
        if eps_temp is None: eps_temp = 2. / 255.

        if normalise:
            eps_temp = torch.tensor(eps_temp / std).reshape(1, -1, 1, 1)
            data_max = torch.tensor((1. - mean) / std).reshape(1, -1, 1, 1)
            data_min = torch.tensor((0. - mean) / std).reshape(1, -1, 1, 1)
        else:
            eps_temp = torch.tensor(eps_temp).reshape(1, -1, 1, 1)
            data_max = torch.tensor(1).reshape(1, -1, 1, 1)
            data_min = torch.tensor(0).reshape(1, -1, 1, 1)
        print("############################")
        print("Sampled data loaded. Data already preprocessed!")
        print("Shape:", X.shape, labels.shape, runnerup.shape)
        print("X range:", X.max(), X.min(), X.mean())
        # print("epsilon:", eps_temp)
        # print("max, min:", data_max, data_min)
        print("Note runnerup label is empty here!")
        print("############################")
        
        return X, labels, data_min, data_max, eps_temp


def write_adversarial_robustness_vnnlib(filename, initial_comment, input_domain, ground_truth, n_classes=10):
    """
    Create a vnnlib [http://www.vnnlib.org/] specification for an adversarial robustness property.
    :param filename: filename for vnnlib property (string)
    :param initial_comment: comment for the first line of the vnnlib file (string)
    :param input_domain: tensor of shape (tensor_shape x 2) specifying the lower and upper bounds of the input domain
    :param ground_truth: correct classification class for the input point (int)
    :param n_classes: number of classes for classification (int)
    """

    with open(filename, "w") as f:
        f.write(f"; {initial_comment}\n")

        # Declare input variables.
        f.write("\n")
        linearized_domain = input_domain.view(-1, 2)
        for i in range(linearized_domain.shape[0]):
            f.write(f"(declare-const X_{i} Real)\n")
        f.write("\n")

        # Declare output variables.
        for i in range(n_classes):
            f.write(f"(declare-const Y_{i} Real)\n")
        f.write("\n")

        # Define input constraints.
        f.write(f"; Input constraints:\n")
        for i in range(linearized_domain.shape[0]):
            f.write(f"(assert (<= X_{i} {linearized_domain[i, 1]}))\n")  # UB
            f.write(f"(assert (>= X_{i} {linearized_domain[i, 0]}))\n")  # LB
            f.write("\n")
        f.write("\n")

        # Define output constraints, providing an unnecessary "and" to ease parsing in vnn-comp-21.
        f.write(f"; Output constraints (encoding the conditions for a property counter-example):\n")
        f.write(f"(assert (or\n")
        for i in range(n_classes):
            if i != ground_truth:
                f.write(f"\t(and (<= Y_{ground_truth} Y_{i}))\n")
        f.write(f"))\n")
        f.write("\n")
        
def nested_set(dic, keys, value):
    for key in keys[:-1]:
        dic = dic.setdefault(key, {})
    if keys[-1] == 'prune_after_crown+optimize_disjuncts_separately':
        dic['prune_after_crown'] = value[0]
        dic['optimize_disjuncts_separately'] = value[1]
    else:
        dic[keys[-1]] = value

class NumpyEncoder(json.JSONEncoder):
    def default(self, obj):
        if isinstance(obj, np.float32) or isinstance(obj, np.int64):
            return obj.item()
        if isinstance(obj, np.ndarray):
            return obj.tolist()
        if isinstance(obj, np.bool_):
            return bool(obj)
        return json.JSONEncoder.default(self, obj)
    


def smac_to_abcrown_config(config):
    std_conf = get_abcrown_standard_conf()
    
    print(json.dumps(config, indent=2))
    
    
    for param, value in config.items():
        # print(param, value)
        keys = param.split(":")
        
        nested_set(std_conf, keys, value)
    
    timestamp = time.time()
    # with open(f"./smac_conf_{timestamp}.yaml", "w", encoding='u8') as f:
    #     yaml.dump(std_conf, f)
    
    return std_conf

def abcrown_config_to_smac(config):
    """
    Convert nested config dict to flat dict with ':' separated keys.
    Inverse of smac_to_abcrown_config.
    """
    flat_config = {}
    
    def flatten(d, parent_key=''):
        for k, v in d.items():
            new_key = f"{parent_key}:{k}" if parent_key else k
            if isinstance(v, dict):
                flatten(v, new_key)
            else:
                flat_config[new_key] = v
    
    flatten(config)
    return flat_config

def resolve_pgd_preset(config):
    # map presets to concrete parameter values if present.  when the space was
    # constructed without extensive tuning we only get ``attack:attack_preset``
    # in the SMAC output, so handle that case here.  if tuning was extensive the
    # SMAC output already contains the actual numerical settings and we don't
    # need to modify anything.
    preset = config.get('attack:attack_preset', None)
    if preset is not None:
        if preset in pgd_preset_values:
            for k, v in pgd_preset_values[preset].items():
                key = f"attack:{k}"
                config[key] = v
        # remove preset selector after applying
        config.pop('attack:attack_preset', None)
    
    return config

def instances_to_vnnlib(indices, data, vnnlib_path, experiment_name, eps, eps_temp, data_min, data_max, no_classes):
    vnnlib_list_test = []
    for idx in indices:
        x, ground_truth = data[idx]
        ground_truth = ground_truth.numpy()
        print(f'idx_{idx}_eps_{eps}')
        # Record the results: vnn-lib specification.
        filename = vnnlib_path + f"idx_{idx}-eps{eps}.vnnlib"
        comment = f"Adversarial robustness property for {experiment_name}. l_inf radius: {eps}, " \
                f"Test Image {idx}."
        # ground_truth = np.argmax(ground_truth)
        domain = torch.stack(
            [(x - eps_temp).clamp(data_min, data_max),
            (x + eps_temp).clamp(data_min, data_max)], dim=-1)
        write_adversarial_robustness_vnnlib(filename, comment, domain, ground_truth, n_classes=no_classes)
        vnnlib_list_test.append(filename)
    
    return vnnlib_list_test

def count_onnx_parameters(onnx_model_path):
    model = onnx.load(onnx_model_path)

    total_params = 0

    for initializer in model.graph.initializer:
        # Convert to numpy array
        tensor = onnx.numpy_helper.to_array(initializer)
        total_params += tensor.size

    return total_params

def count_onnx_inputs(onnx_model_path):
    model = onnx.load(onnx_model_path)
    initializer_names = set(init.name for init in model.graph.initializer)  
    total = 0
    for inp in model.graph.input:
        if inp.name in initializer_names:
            continue
        shape = [
            dim.dim_value
            for dim in inp.type.tensor_type.shape.dim
        ]
        total += np.prod(shape)
    return total

def count_onnx_outputs(onnx_model_path):
    model = onnx.load(onnx_model_path)
    total = 0
    for out in model.graph.output:
        shape = [
            dim.dim_value
            for dim in out.type.tensor_type.shape.dim
        ]
        total += np.prod(shape)
    return total


def count_nonlinear_activations(onnx_path):
    model = onnx.load(onnx_path)
    
    nonlinear_ops = {
        'Relu', 'LeakyRelu', 'PRelu', 'Elu', 'Selu', 'Sigmoid', 
        'Tanh', 'Softmax', 'Softplus', 'Softsign', 'HardSigmoid',
        'Swish', 'Mish', 'Gelu', 'HardSwish', 'Clip'
    }
    
    # Create inference session
    session = ort.InferenceSession(onnx_path)
    
    # Get input info and create dummy input
    input_shapes = {}
    feed_dict = {}
    
    for inp in session.get_inputs():
        # Handle dynamic dimensions (replace -1, None, or strings with concrete value)
        shape = []
        for dim in inp.shape:
            if isinstance(dim, str) or dim is None or dim < 0:
                shape.append(1)  # Use 1 for dynamic dimensions
            else:
                shape.append(dim)
        
        input_shapes[inp.name] = shape
        # Create dummy input with the right dtype
        dtype_map = {
            'tensor(float)': np.float32,
            'tensor(int64)': np.int64,
            'tensor(int32)': np.int32,
            'tensor(float16)': np.float16,
        }
        dtype = dtype_map.get(inp.type, np.float32)
        feed_dict[inp.name] = np.random.randn(*shape).astype(dtype)
    
    # Run inference to get intermediate outputs
    # We need to modify the session to output all intermediate tensors
    output_names = [node.output[0] for node in model.graph.node]
    
    try:
        # Run with all intermediate outputs
        session_with_outputs = ort.InferenceSession(
            onnx_path,
            providers=['CPUExecutionProvider']
        )
        
        # Get shapes by running inference
        outputs = session_with_outputs.run(None, feed_dict)
        
        # Build name to shape mapping by re-running with specific outputs
        tensor_shapes = {}
        
        for node in model.graph.node:
            try:
                # Try to get output for this node
                node_session = ort.InferenceSession(onnx_path)
                node_output = node_session.run([node.output[0]], feed_dict)
                tensor_shapes[node.output[0]] = node_output[0].shape
            except:
                pass
        
    except Exception as e:
        print(f"Warning: Could not run full inference: {e}")
        tensor_shapes = {}
    
    # Now count activations with their input shapes
    total_count = 0
    total_elements = 0
    
    print(f"{'Op Type':12} | {'Node Name':35} | {'Shape':30} | Elements")
    print("=" * 105)
    
    for node in model.graph.node:
        if node.op_type in nonlinear_ops:
            total_count += 1
            input_name = node.input[0]
            
            # Try to find shape from our inference results
            shape = None
            
            # Check if input is from previous node's output
            if input_name in tensor_shapes:
                shape = tensor_shapes[input_name]
            # Check if input is a model input
            elif input_name in input_shapes:
                shape = input_shapes[input_name]
            
            if shape is not None:
                num_elements = int(np.prod(shape))
                total_elements += num_elements
                node_name = node.name if node.name else node.output[0]
                print(f"{node.op_type:12} | {node_name[:35]:35} | {str(shape):30} | {num_elements:,}")
            else:
                node_name = node.name if node.name else node.output[0]
                print(f"{node.op_type:12} | {node_name[:35]:35} | {'Unknown':30} | Unknown")
    
    print("=" * 105)
    print(f"Total activation layers: {total_count}")
    print(f"Total elements transformed: {total_elements:,}")
    
    return total_count, total_elements

if __name__ == "__main__":
    print(get_abcrown_standard_conf())