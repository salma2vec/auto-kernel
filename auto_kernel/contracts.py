"""Bind kernel evidence to input structure, layouts, aliases and runtime context."""
from __future__ import annotations
import hashlib
import json
import math
import platform
import uuid
import torch

_PROCESS_NONCE = uuid.uuid4().hex


def canonical_digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(",", ":"),
                                     allow_nan=False).encode()).hexdigest()


def input_signature(inputs):
    aliases, visited = {}, 0

    def encode(value, depth=0):
        nonlocal visited
        visited += 1
        if depth > 32 or visited > 4096:
            raise ValueError("input structure exceeds the signature budget")
        if isinstance(value, torch.Tensor):
            if value.layout != torch.strided or value.is_quantized:
                raise ValueError("only dense strided tensor contracts are supported")
            storage = value.untyped_storage()
            token = (str(value.device), storage._cdata)
            if token not in aliases:
                aliases[token] = len(aliases)
            return {"kind": "tensor", "shape": list(value.shape), "stride": list(value.stride()),
                    "dtype": str(value.dtype), "device": str(value.device),
                    "offset": value.storage_offset(), "storage_bytes": storage.nbytes(),
                    "alias_group": aliases[token], "requires_grad": value.requires_grad,
                    "conjugate": value.is_conj(), "negative_view": value.is_neg()}
        if type(value) is dict:
            if any(type(key) is not str for key in value):
                raise ValueError("input mapping keys must be strings")
            return {"kind": "dict", "items": [[key, encode(value[key], depth+1)] for key in sorted(value)]}
        if type(value) in (tuple, list):
            return {"kind": type(value).__name__, "items": [encode(v, depth+1) for v in value]}
        if value is None or type(value) in (bool, int, str):
            return {"kind": type(value).__name__, "value": value}
        if type(value) is float and math.isfinite(value):
            return {"kind": "float", "hex": value.hex()}
        raise ValueError("unsupported or nonfinite input metadata")

    return encode(inputs)


def runtime_context():
    """Evidence can be replayed elsewhere; dispatch approval is process-local."""
    return {"torch": torch.__version__, "python": platform.python_version(),
            "machine": platform.machine(), "system": platform.system(),
            "threads": torch.get_num_threads(), "interop_threads": torch.get_num_interop_threads(),
            "grad_enabled": torch.is_grad_enabled(), "process_nonce": _PROCESS_NONCE,
            "context_version": 2, "inference_mode": torch.is_inference_mode_enabled(),
            "autocast": {device: {"enabled": torch.is_autocast_enabled(device),
                                   "dtype": str(torch.get_autocast_dtype(device))}
                         for device in ("cpu", "cuda", "mps", "xpu")},
            "autocast_cache": torch.is_autocast_cache_enabled(),
            "matmul_precision": torch.get_float32_matmul_precision(),
            "cuda_tf32": torch.backends.cuda.matmul.allow_tf32,
            "fp16_reduced_reduction": torch.backends.cuda.matmul.allow_fp16_reduced_precision_reduction,
            "bf16_reduced_reduction": torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction,
            "cudnn_tf32": torch.backends.cudnn.allow_tf32,
            "cudnn_deterministic": torch.backends.cudnn.deterministic,
            "cudnn_benchmark": torch.backends.cudnn.benchmark,
            "deterministic_algorithms": torch.are_deterministic_algorithms_enabled()}


def workload_contract(operator, inputs):
    if type(operator) is not str or not operator or len(operator) > 128:
        raise ValueError("operator must be a nonempty bounded identifier")
    payload = {"schema_version": 1, "operator": operator,
               "inputs": input_signature(inputs), "runtime": runtime_context()}
    return {**payload, "sha256": canonical_digest(payload)}
