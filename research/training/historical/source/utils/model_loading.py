"""Version-scoped NF4 loading, including the reviewed DAIM bnb 0.42 path.

Heavy libraries are imported only when loading is explicitly requested. The
legacy path consumes an existing, unquantized local safetensors checkpoint;
it cannot fetch a model or disable a library's device-movement protections.
"""
from __future__ import annotations

from importlib.metadata import version
import json
from pathlib import Path, PurePosixPath
import struct


def _safe_shard(root, name):
    if not isinstance(name, str) or not name or "\\" in name:
        raise ValueError("Safetensors shard paths must be nonempty relative POSIX paths.")
    relative = PurePosixPath(name)
    if relative.is_absolute() or any(part in {".", ".."} or ":" in part for part in relative.parts):
        raise ValueError(f"Unsafe safetensors shard path: {name!r}")
    path = (root / name).resolve()
    if not path.is_relative_to(root) or path.suffix != ".safetensors" or not path.is_file():
        raise ValueError(f"Shard must be an existing safetensors file inside the checkpoint: {name!r}")
    return path


def _tensor_headers(path):
    """Read bounded safetensors metadata without loading weight tensors."""
    size = path.stat().st_size
    with path.open("rb") as handle:
        prefix = handle.read(8)
        if len(prefix) != 8:
            raise ValueError(f"Invalid safetensors header: {path.name}")
        length = struct.unpack("<Q", prefix)[0]
        if not 2 <= length <= min(16 * 1024 * 1024, size - 8):
            raise ValueError(f"Invalid or oversized safetensors header: {path.name}")
        header = json.loads(handle.read(length))
    if not isinstance(header, dict):
        raise ValueError("Safetensors header must be an object.")
    tensors = {name: item for name, item in header.items() if name != "__metadata__"}
    if not tensors:
        raise ValueError("Safetensors checkpoint has no tensors.")
    for name, item in tensors.items():
        if not isinstance(name, str) or not isinstance(item, dict):
            raise ValueError("Invalid safetensors tensor metadata.")
        if any(marker in name for marker in ("bitsandbytes__", ".quant_state.", ".quant_map", ".absmax")):
            raise ValueError("Legacy loading requires unquantized safetensors weights.")
        shape, offsets = item.get("shape"), item.get("data_offsets")
        if (not isinstance(shape, list) or any(type(n) is not int or n < 0 for n in shape)
                or not isinstance(offsets, list) or len(offsets) != 2
                or any(type(n) is not int for n in offsets)
                or not 0 <= offsets[0] <= offsets[1] <= size - 8 - length):
            raise ValueError(f"Invalid safetensors tensor bounds: {name}")
        if name.endswith("weight") and item.get("dtype") not in {"F16", "BF16", "F32", "F64"}:
            raise ValueError("Legacy loading requires floating, unquantized weight tensors.")
    return tensors


def _local_checkpoint(source):
    root = Path(source).expanduser().resolve()
    if not root.is_dir():
        raise ValueError("bitsandbytes 0.42.0 requires an existing local unquantized safetensors directory; "
                         "remote downloads are disabled for this compatibility path.")
    config_file = root / "config.json"
    if not config_file.is_file():
        raise ValueError("Local checkpoint requires config.json.")
    config = json.loads(config_file.read_text(encoding="utf-8"))
    if not isinstance(config, dict) or config.get("quantization_config") is not None:
        raise ValueError("Legacy loading requires an unquantized model configuration.")
    single, index = root / "model.safetensors", root / "model.safetensors.index.json"
    if single.is_file() and index.is_file():
        raise ValueError("Ambiguous checkpoint: both single-file and indexed safetensors exist.")
    if single.is_file():
        checkpoint = _safe_shard(root, "model.safetensors")
        return root, checkpoint, _tensor_headers(checkpoint)
    if not index.is_file() or not index.resolve().is_relative_to(root):
        raise ValueError("Local checkpoint requires model.safetensors or its safetensors index; no .bin fallback.")
    document = json.loads(index.read_text(encoding="utf-8"))
    mapping = document.get("weight_map") if isinstance(document, dict) else None
    if (not isinstance(mapping, dict) or not mapping
            or any(not isinstance(k, str) or not k for k in mapping)
            or any(not isinstance(value, str) for value in mapping.values())):
        raise ValueError("Safetensors index requires a nonempty weight_map.")
    shards = {name: _safe_shard(root, name) for name in mapping.values()}
    tensors = {}
    for name, path in shards.items():
        header = _tensor_headers(path)
        if tensors.keys() & header.keys():
            raise ValueError("Duplicate tensor names across safetensors shards.")
        if set(header) != {key for key, shard in mapping.items() if shard == name}:
            raise ValueError("Safetensors index and shard tensor names disagree.")
        tensors.update(header)
    return root, index.resolve(), tensors


def _validate_skeleton(model, tensors):
    expected = model.state_dict()
    parameters = dict(model.named_parameters(remove_duplicate=False))
    present = set(tensors)
    if present - expected.keys():
        raise ValueError(f"Unexpected checkpoint tensor names: {sorted(present - expected.keys())[:3]}")
    for name, tensor in expected.items():
        if name not in present:
            tied_alias = name in parameters and any(
                alias in parameters and parameters[alias] is parameters[name] for alias in present
            )
            if not tied_alias:
                raise ValueError(f"Checkpoint is missing model tensor: {name}")
        elif tuple(tensors[name]["shape"]) != tuple(tensor.shape):
            raise ValueError(f"Unquantized checkpoint shape mismatch: {name}")


def _validate_quantized(model, torch, bnb, device):
    def on_gpu(tensor):
        return tensor.device.type == "cuda" and tensor.device.index == device

    for name, tensor in list(model.named_parameters()) + list(model.named_buffers()):
        if not on_gpu(tensor):
            raise RuntimeError(f"Quantized model tensor is not on cuda:{device}: {name} ({tensor.device})")
    count = 0
    for module in model.modules():
        if not isinstance(module, bnb.nn.Linear4bit):
            continue
        count += 1
        weight = module.weight
        state = getattr(weight, "quant_state", None)
        if (not isinstance(weight, bnb.nn.Params4bit) or weight.dtype != torch.uint8 or not on_gpu(weight)
                or state is None or getattr(state, "quant_type", None) != "nf4"
                or getattr(state, "nested", False) is not True
                or getattr(state, "state2", None) is None
                or tuple(getattr(state, "shape", ()) or ()) != (module.out_features, module.in_features)):
            raise RuntimeError("NF4 double quantization did not produce initialized CUDA Params4bit weights.")
        for current in (state, getattr(state, "state2", None)):
            if current is None:
                continue
            for key in ("absmax", "code", "offset"):
                tensor = getattr(current, key, None)
                if tensor is not None and torch.is_tensor(tensor) and not on_gpu(tensor):
                    raise RuntimeError(f"Quantization-state {key} is not on cuda:{device}.")
        if not torch.is_tensor(getattr(state, "absmax", None)) or not torch.is_tensor(getattr(state, "code", None)):
            raise RuntimeError("NF4 quantization state is incomplete.")
    if not count or not getattr(model, "is_loaded_in_4bit", False):
        raise RuntimeError("Model contains no initialized four-bit layers.")


def load_nf4_model(source, *, dtype, device=0, revision=None, local_files_only=False,
                   trust_remote_code=False, attn_implementation="sdpa"):
    """Load NF4/double-quant weights on one allocated CUDA device.

    bnb 0.42 uses public Accelerate loading plus truthful, version-scoped
    Transformers metadata. Library .to/.cuda guards are never patched.
    """
    if type(device) is not int or device < 0:
        raise ValueError("device must be a nonnegative CUDA device index.")
    from packaging.version import Version
    bnb_version = version("bitsandbytes")
    legacy = bnb_version == "0.42.0"
    if not legacy and Version(bnb_version) < Version("0.43.2"):
        raise RuntimeError("NF4 loader supports bitsandbytes==0.42.0 or >=0.43.2 only.")
    if legacy and (version("transformers") != "4.56.2" or version("accelerate") != "1.10.1"):
        raise RuntimeError("Legacy NF4 loading requires transformers==4.56.2 and accelerate==1.10.1.")
    if legacy and trust_remote_code:
        raise ValueError("Legacy NF4 loading requires trust_remote_code=False; custom remote code is unsupported.")
    if legacy:
        root, checkpoint, tensors = _local_checkpoint(source)
    import torch
    from transformers import AutoConfig, AutoModelForCausalLM, BitsAndBytesConfig
    qconfig = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4",
                                bnb_4bit_compute_dtype=dtype, bnb_4bit_use_double_quant=True)
    if not legacy:
        model = AutoModelForCausalLM.from_pretrained(
            str(source), dtype=dtype, device_map={"": device}, revision=revision,
            local_files_only=local_files_only, trust_remote_code=trust_remote_code,
            attn_implementation=attn_implementation, use_safetensors=True, quantization_config=qconfig,
        )
        model.rlaif_quantization_loader = "transformers.from_pretrained:nf4-double-quant"
        return model
    import bitsandbytes as bnb
    from accelerate import init_empty_weights
    from accelerate.utils import BnbQuantizationConfig, load_and_quantize_model
    from transformers.quantizers import AutoHfQuantizer
    config = AutoConfig.from_pretrained(str(root), local_files_only=True,
                                        trust_remote_code=trust_remote_code, revision=revision)
    with init_empty_weights():
        model = AutoModelForCausalLM.from_config(config, dtype=dtype,
                    trust_remote_code=trust_remote_code, attn_implementation=attn_implementation)
    model.tie_weights()  # Outside the meta context, so tied aliases retain identity.
    _validate_skeleton(model, tensors)
    accelerate_config = BnbQuantizationConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4",
        bnb_4bit_compute_dtype=dtype, bnb_4bit_use_double_quant=True, torch_dtype=dtype)
    model = load_and_quantize_model(model, bnb_quantization_config=accelerate_config,
                                    weights_location=str(checkpoint), device_map={"": device})
    _validate_quantized(model, torch, bnb, device)
    # Recreate HF's actual quantization contract after proving real conversion.
    # preprocess_model would replace already-loaded modules, so it is not called.
    quantizer = AutoHfQuantizer.from_config(qconfig, pre_quantized=False,
                        modules_to_not_convert=accelerate_config.skip_modules)
    model.config.quantization_config = qconfig
    model.config._pre_quantization_dtype = dtype
    model.quantization_method = qconfig.quant_method
    model.is_quantized = True
    model.hf_quantizer = quantizer
    quantizer.postprocess_model(model)
    model.rlaif_quantization_loader = "accelerate.load_and_quantize_model:legacy-bnb-0.42.0-local-safetensors"
    return model
