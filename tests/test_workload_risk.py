from copy import deepcopy
import unittest
from auto_kernel.workload_risk import summarize_workload
from auto_kernel.sequential import GateSpec, SequentialGate
from tests.test_timing_audit import artifact_fixture


def evidence(candidate_ns):
    artifact, ledger, correctness = artifact_fixture()
    gate = SequentialGate(GateSpec.from_dict(artifact["protocol"]["gate"]))
    for pair in artifact["pairs"]:
        pair["candidate_ns"] = candidate_ns
        gate.observe(pair["baseline_ns"], candidate_ns)
    artifact["summary"] = gate.snapshot()
    return {"artifact": artifact, "ledger": ledger, "correctness": correctness}


class WorkloadRiskTests(unittest.TestCase):
    def test_traffic_means_reveal_rare_slowdowns_hidden_by_mean_speedups(self):
        report = summarize_workload({"common": evidence(100), "rare": evidence(2000)}, {"common": "9", "rare": "1"})
        self.assertAlmostEqual(report["traffic_speedup"], 2000/2900)
        self.assertEqual(report["worst_observed_mean_speedup"], .1)
        self.assertGreater(report["selected_traffic_speedup"], 1)

    def test_missing_traffic_never_gets_imputed_as_a_speedup(self):
        report = summarize_workload({"known": evidence(100)}, {"known": "9", "unseen": "1"})
        self.assertEqual(report["status"], "partial"); self.assertEqual(report["covered_traffic_fraction"], "9/10")
        self.assertIsNone(report["traffic_speedup"])
        with self.assertRaises(ValueError): summarize_workload({}, {"x": "-1"})
