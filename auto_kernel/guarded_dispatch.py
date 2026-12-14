"""Process-local, workload-specific selection from independently replayed evidence."""
from copy import deepcopy
from .contracts import workload_contract
from .correctness_matrix import verify_cases
from .sequential_runner import callable_source_sha
from .timing_audit import audit_timing


class GuardedKernel:
    """Recheck declared examples before selecting an approved implementation.

    Input values are not part of the layout key. Approval covers tested
    examples plus the declared layout, never all possible tensor values.
    This guard has Python overhead; raw kernel timing excludes that overhead.
    """
    def __init__(self, reference, candidate, evidence, recheck_cases):
        audit = audit_timing(evidence["artifact"], evidence["ledger"], evidence["correctness"])
        if not audit["valid"] or audit.get("decision") != "promote":
            raise ValueError("candidate lacks independently replayed promotion evidence")
        contract = evidence["artifact"]["contract"]
        allocation = next(r for r in evidence["ledger"]["allocations"] if r["sha256"] == evidence["artifact"]["allocation_sha"])
        if (callable_source_sha(reference) != allocation["reference_sha"] or
            callable_source_sha(candidate) != allocation["candidate_sha"]):
            raise ValueError("current kernel source differs from the tested source")
        original = evidence["correctness"]
        repeated = verify_cases(reference, candidate, recheck_cases, operator=contract["operator"],
                                rtol=original["rtol"], atol=original["atol"])
        identity = lambda c: (c["case"], c["input_sha256"], c["contract"]["sha256"])
        if not repeated["valid"] or set(map(identity, repeated["cases"])) != set(map(identity, original["cases"])):
            raise ValueError("the original correctness cases were not reproduced in this runtime")
        self.reference, self.candidate = reference, candidate
        self._reference_code, self._candidate_code = reference.__code__, candidate.__code__
        self._contract = deepcopy(contract)
        self.last_route = None

    @property
    def contract(self):
        return deepcopy(self._contract)

    def __call__(self, **inputs):
        if self.reference.__code__ is not self._reference_code:
            raise ValueError("trusted baseline changed after registration")
        try:
            key = workload_contract(self._contract["operator"], inputs)
        except (ValueError, TypeError):
            key = None
        if key == self._contract and self.candidate.__code__ is self._candidate_code:
            self.last_route = "candidate"
            return self.candidate(**inputs)
        self.last_route = "baseline"
        return self.reference(**inputs)
