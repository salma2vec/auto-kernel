"""Reproducible forward, gradient and mutation checks over declared input cases."""
from __future__ import annotations
import hashlib
import math
import torch
from .contracts import canonical_digest, input_signature, workload_contract


def tensor_leaves(value):
    if isinstance(value, torch.Tensor):
        return [value]
    if type(value) is dict:
        return [t for k in sorted(value) for t in tensor_leaves(value[k])]
    if type(value) in (list, tuple):
        return [t for item in value for t in tensor_leaves(item)]
    return []


def input_digest(inputs):
    hashes = []
    for tensor in tensor_leaves(inputs):
        data = tensor.detach().resolve_conj().resolve_neg().cpu().contiguous().reshape(-1).view(torch.uint8)
        hashes.append(hashlib.sha256(data.numpy().tobytes()).hexdigest())
    return canonical_digest({"signature": input_signature(inputs), "values": hashes})


def _loss(output):
    leaves = tensor_leaves(output)
    if not leaves:
        raise ValueError("gradient checks require tensor outputs")
    result = 0
    for value in leaves:
        weights = ((torch.arange(value.numel(), device=value.device) % 17) + 1).reshape(value.shape)
        result = result + (value.real * weights).sum()
    return result


def verify_cases(reference, candidate, cases, *, operator="kernel", rtol=1e-5, atol=1e-6,
                 check_gradients=True):
    if any(type(t) not in (int, float) or not math.isfinite(t) or t < 0 for t in (rtol, atol)):
        raise ValueError("correctness tolerances must be finite and nonnegative")
    if not cases or len(cases) > 256 or len({name for name, _ in cases}) != len(cases):
        raise ValueError("provide 1..256 uniquely named case factories")
    if not all(type(name) is str and name for name, _ in cases):
        raise ValueError("case names must be nonempty strings")
    records = []
    for name, factory in cases:
        record = {"case": name, "passed": False, "gradient_checked": False}
        try:
            baseline_inputs, candidate_inputs = factory(), factory()
            initial = input_digest(baseline_inputs)
            if input_digest(candidate_inputs) != initial:
                raise ValueError("case factory is not reproducible")
            record.update(contract=workload_contract(operator, candidate_inputs), input_sha256=initial)
            expected, actual = reference(**baseline_inputs), candidate(**candidate_inputs)
            torch.testing.assert_close(actual, expected, rtol=rtol, atol=atol, equal_nan=False)
            if input_digest(baseline_inputs) != initial or input_digest(candidate_inputs) != initial:
                raise ValueError("a pure-forward kernel mutated its inputs")
            left = [t for t in tensor_leaves(baseline_inputs) if t.requires_grad]
            right = [t for t in tensor_leaves(candidate_inputs) if t.requires_grad]
            if check_gradients and left:
                expected_grad = torch.autograd.grad(_loss(expected), left, allow_unused=True)
                actual_grad = torch.autograd.grad(_loss(actual), right, allow_unused=True)
                torch.testing.assert_close(actual_grad, expected_grad, rtol=rtol, atol=atol, equal_nan=False)
                record["gradient_checked"] = True
            record["passed"] = True
        except (AssertionError, ValueError, RuntimeError, TypeError) as error:
            record["error"] = str(error)[:2000]
        records.append(record)
    return {"schema_version": 1, "valid": all(r["passed"] for r in records), "cases": records,
            "rtol": rtol, "atol": atol, "scope": "declared examples and input-mutation contract; not a proof for all tensor values"}
