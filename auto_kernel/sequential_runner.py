"""Trusted local collection with randomized paired order and a frozen protocol."""
from dataclasses import replace
import hashlib
import inspect
from pathlib import Path
import random
import time

from .contracts import canonical_digest, workload_contract
from .correctness_matrix import verify_cases, input_digest, tensor_leaves
from .sequential import GateSpec, SequentialGate, rational
from .timing import synchronize
from .timing_audit import audit_timing
from .workspace import write_json


def callable_source_sha(function):
    if getattr(function, "__closure__", None) or getattr(function, "__self__", None) is not None:
        raise ValueError("use a top-level Python kernel; closure or bound-object state is not part of the source contract")
    filename = inspect.getsourcefile(function)
    if filename is None or not hasattr(function, "__code__"):
        raise ValueError("kernel source must be an inspectable local Python function")
    return canonical_digest({"file_sha": hashlib.sha256(Path(filename).read_bytes()).hexdigest(),
                             "qualname": function.__qualname__, "line": function.__code__.co_firstlineno})


def _measure(function, inputs, repeats, device):
    synchronize(device); before = time.perf_counter_ns()
    for _ in range(repeats):
        function(**inputs)
    synchronize(device)
    return time.perf_counter_ns() - before


def run_sequential_trial(reference, candidate, cases, timed_factory, ledger, *, trial_id,
                         operator="kernel", spec=GateSpec(), order_seed=0, warmup=3, repeats=10,
                         ledger_path=None, rtol=1e-5, atol=1e-6):
    if type(order_seed) is not int or not 0 <= order_seed < 2**32 or type(warmup) is not int or not 0 <= warmup <= 10000 or type(repeats) is not int or not 1 <= repeats <= 10000:
        raise ValueError("invalid measurement protocol counts")
    if spec.max_pairs > 4096:
        raise ValueError("the retained-artifact collector supports at most 4096 pairs")
    checked_cases = list(cases)
    if any(name == "__timed__" for name, _ in checked_cases):
        raise ValueError("__timed__ is reserved for the timed input factory")
    correctness = verify_cases(reference, candidate, checked_cases + [("__timed__", timed_factory)],
                               operator=operator, rtol=rtol, atol=atol)
    if not correctness["valid"]:
        return {"status": "correctness_rejected", "correctness": correctness, "artifact": None, "audit": None}
    inputs = timed_factory(); original = input_digest(inputs)
    contract = workload_contract(operator, inputs)
    timed_case = correctness["cases"][-1]
    if timed_case["input_sha256"] != original or timed_case["contract"] != contract:
        raise ValueError("timed inputs changed after correctness validation")
    devices = {str(t.device) for t in tensor_leaves(inputs)}
    if len(devices) != 1:
        raise ValueError("paired collection requires one tensor device")
    device = next(iter(devices))
    count = len(ledger.to_dict()["allocations"])
    spec = replace(spec, alpha=str(rational(ledger.to_dict()["total_alpha"]) / 2**(count+1)))
    protocol = {"schema_version": 1, "gate": spec.to_dict(), "order_seed": order_seed,
                "warmup": warmup, "repeats": repeats, "input_sha256": original}
    sources = {"reference_sha": callable_source_sha(reference), "candidate_sha": callable_source_sha(candidate)}
    allocation = ledger.reserve(trial_id, **sources, workload_sha=contract["sha256"], protocol_sha=canonical_digest(protocol))
    if ledger_path is not None:
        write_json(Path(ledger_path), ledger.to_dict())
    for _ in range(warmup):
        reference(**inputs); candidate(**inputs)
    if input_digest(inputs) != original:
        raise ValueError("kernel mutated inputs during warmup")
    gate = SequentialGate(spec); rng = random.Random(order_seed); pairs = []
    for index in range(spec.max_pairs):
        order = "AB" if rng.random() < .5 else "BA"
        timing = {}
        for label in order:
            timing[label] = _measure(reference if label == "A" else candidate, inputs, repeats, device)
        pairs.append({"index": index, "order": order, "baseline_ns": timing["A"], "candidate_ns": timing["B"]})
        summary = gate.observe(timing["A"], timing["B"])
        if summary["decision"] == "promote":
            break
    if input_digest(inputs) != original:
        raise ValueError("kernel mutated timed inputs")
    if sources != {"reference_sha": callable_source_sha(reference), "candidate_sha": callable_source_sha(candidate)}:
        raise ValueError("kernel source changed during collection")
    artifact = {"schema_version": 1, "contract": contract, "allocation_sha": allocation["sha256"],
                "protocol": protocol, "pairs": pairs, "summary": gate.snapshot(), "correctness_sha": canonical_digest(correctness)}
    audit = audit_timing(artifact, ledger.to_dict(), correctness)
    if not audit["valid"]:
        raise ValueError("collected evidence failed independent replay: " + audit["reason"])
    return {"status": audit["decision"], "artifact": artifact, "correctness": correctness,
            "ledger": ledger.to_dict(), "audit": audit, "sources": sources}
