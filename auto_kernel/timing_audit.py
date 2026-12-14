"""Replay timing artifacts using exact rational capital, independently of the gate."""
from fractions import Fraction
import math
import random
from .contracts import canonical_digest
from .sequential import GateSpec, rational
from .trial_ledger import verify_ledger


def audit_timing(artifact, ledger, correctness):
    try:
        checked = verify_ledger(ledger)
        if not checked["valid"]:
            raise ValueError(checked["reason"])
        fields = {"schema_version", "contract", "allocation_sha", "protocol", "pairs", "summary", "correctness_sha"}
        if type(artifact) is not dict or set(artifact) != fields or type(artifact["schema_version"]) is not int or artifact["schema_version"] != 1:
            raise ValueError("invalid timing artifact fields")
        allocation = next((r for r in ledger["allocations"] if r["sha256"] == artifact["allocation_sha"]), None)
        if allocation is None:
            raise ValueError("trial was not preallocated in this ledger")
        contract = artifact["contract"]
        if type(contract) is not dict or set(contract) != {"schema_version", "operator", "inputs", "runtime", "sha256"} or contract["schema_version"] != 1:
            raise ValueError("invalid workload contract")
        if contract["sha256"] != canonical_digest({k:v for k,v in contract.items() if k != "sha256"}) or contract["sha256"] != allocation["workload_sha"]:
            raise ValueError("workload contract binding differs")
        protocol = artifact["protocol"]
        if type(protocol) is not dict or set(protocol) != {"schema_version", "gate", "order_seed", "warmup", "repeats", "input_sha256"} or type(protocol["schema_version"]) is not int or protocol["schema_version"] != 1:
            raise ValueError("invalid measurement protocol")
        if canonical_digest(protocol) != allocation["protocol_sha"]:
            raise ValueError("protocol differs from the precommitted trial")
        spec = GateSpec.from_dict(protocol["gate"])
        if rational(spec.alpha) != rational(allocation["alpha"]):
            raise ValueError("gate alpha differs from the allocation")
        if any(type(protocol[k]) is not int or not 0 <= protocol[k] <= 2**32-1 for k in ("order_seed", "warmup", "repeats")) or protocol["repeats"] < 1:
            raise ValueError("invalid measurement counts")
        if canonical_digest(correctness) != artifact["correctness_sha"] or type(correctness) is not dict or correctness.get("valid") is not True:
            raise ValueError("correctness report differs or failed")
        cases = correctness.get("cases")
        if type(cases) is not list or not cases or any(c.get("passed") is not True for c in cases):
            raise ValueError("correctness cases are absent or failed")
        if not any(c.get("contract") == contract and c.get("input_sha256") == protocol["input_sha256"] for c in cases):
            raise ValueError("timed inputs were not present in the bound correctness report")
        pairs = artifact["pairs"]
        if type(pairs) is not list or not 1 <= len(pairs) <= min(spec.max_pairs, 4096):
            raise ValueError("invalid or over-budget timing pairs")
        capitals = [Fraction(1) for _ in spec.bets]
        stakes = list(map(rational, spec.bets)); threshold = rational(spec.minimum_speedup)
        rng = random.Random(protocol["order_seed"]); promoted = None; wins = 0
        for i, pair in enumerate(pairs):
            if type(pair) is not dict or set(pair) != {"index", "order", "baseline_ns", "candidate_ns"} or type(pair["index"]) is not int or pair["index"] != i:
                raise ValueError("pair order, identity or fields differ")
            if pair["order"] != ("AB" if rng.random() < .5 else "BA"):
                raise ValueError("measurement order differs from the precommitted schedule")
            a, b = pair["baseline_ns"], pair["candidate_ns"]
            if any(type(t) is not int or not 0 < t <= 10**18 for t in (a, b)):
                raise ValueError("invalid integer timing")
            win = a * threshold.denominator > b * threshold.numerator
            wins += int(win)
            capitals = [v * (1 + stake * (1 if win else -1)) for v, stake in zip(capitals, stakes)]
            evidence = sum(capitals) / len(capitals)
            if i+1 >= spec.min_pairs and evidence >= 1/rational(spec.alpha) and promoted is None:
                promoted = i+1
        decision = "promote" if promoted is not None else "no_evidence" if len(pairs) == spec.max_pairs else "insufficient"
        expected = {"pairs": len(pairs), "wins": wins, "promoted_at": promoted, "decision": decision}
        summary = artifact["summary"]
        if type(summary) is not dict or set(summary) != {*expected, "log_e"} or any(summary[k] != v or type(summary[k]) is not type(v) for k,v in expected.items()):
            raise ValueError("reported stopping decision differs from exact replay")
        log_e = math.log(evidence.numerator) - math.log(evidence.denominator)
        if type(summary["log_e"]) not in (int, float) or not math.isfinite(summary["log_e"]) or not math.isclose(summary["log_e"], log_e, rel_tol=1e-10, abs_tol=1e-10):
            raise ValueError("reported evidence differs from exact replay")
        return {"valid": True, **expected, "log_e": log_e, "alpha": str(rational(spec.alpha)),
                "scope": "recomputed declared evidence; source execution, timing truth and a complete experiment history require trusted collection"}
    except (ValueError, TypeError, KeyError, AttributeError, OverflowError, StopIteration) as error:
        return {"valid": False, "reason": str(error)}
