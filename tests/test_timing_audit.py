from copy import deepcopy
import random
import unittest
import torch
from auto_kernel.contracts import canonical_digest, workload_contract
from auto_kernel.correctness_matrix import input_digest
from auto_kernel.sequential import GateSpec, SequentialGate
from auto_kernel.trial_ledger import TrialLedger
from auto_kernel.timing_audit import audit_timing


def artifact_fixture():
    inputs = {"x": torch.arange(3.)}
    contract = workload_contract("square", inputs)
    correctness = {"valid": True, "cases": [{"passed": True, "contract": contract, "input_sha256": input_digest(inputs)}]}
    spec = GateSpec(alpha="1/40", min_pairs=4, max_pairs=32)
    protocol = {"schema_version": 1, "gate": spec.to_dict(), "order_seed": 7, "warmup": 2, "repeats": 3, "input_sha256": input_digest(inputs)}
    ledger = TrialLedger(); allocation = ledger.reserve("test", candidate_sha="1"*64, reference_sha="2"*64,
        workload_sha=contract["sha256"], protocol_sha=canonical_digest(protocol))
    gate = SequentialGate(spec); rng = random.Random(7); pairs = []
    for i in range(32):
        pairs.append({"index": i, "order": "AB" if rng.random() < .5 else "BA", "baseline_ns": 200, "candidate_ns": 100})
        gate.observe(200, 100)
    artifact = {"schema_version": 1, "contract": contract, "allocation_sha": allocation["sha256"], "protocol": protocol,
                "pairs": pairs, "summary": gate.snapshot(), "correctness_sha": canonical_digest(correctness)}
    return artifact, ledger.to_dict(), correctness


class TimingAuditTests(unittest.TestCase):
    def test_independent_exact_replay_accepts_a_valid_trial(self):
        report = audit_timing(*artifact_fixture())
        self.assertTrue(report["valid"], report); self.assertEqual(report["decision"], "promote")

    def test_protocol_order_timing_and_summary_mutations_are_rejected(self):
        a, ledger, correctness = artifact_fixture()
        mutations = [lambda x:x["pairs"].pop(), lambda x:x["pairs"][0].update(candidate_ns=0),
            lambda x:x["pairs"][0].update(order="XX"), lambda x:x["summary"].update(log_e=0),
            lambda x:x["protocol"].update(repeats=4), lambda x:x["contract"].update(operator="other")]
        for mutate in mutations:
            changed = deepcopy(a); mutate(changed)
            self.assertFalse(audit_timing(changed, ledger, correctness)["valid"])
