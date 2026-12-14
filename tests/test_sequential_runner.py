import unittest
from unittest.mock import patch
import torch
from auto_kernel.sequential import GateSpec
from auto_kernel.sequential_runner import run_sequential_trial
from auto_kernel.trial_ledger import TrialLedger


def reference(x): return x.square()
def candidate(x): return x*x
def bad(x): return x+1
def inputs(): return {"x": torch.arange(8.)}


class SequentialRunnerTests(unittest.TestCase):
    def test_preallocated_collection_stops_on_audited_evidence(self):
        ledger = TrialLedger()
        with patch("auto_kernel.sequential_runner._measure", side_effect=lambda fn,*args:200 if fn is reference else 100):
            result = run_sequential_trial(reference,candidate,[],inputs,ledger,trial_id="candidate",spec=GateSpec(min_pairs=4,max_pairs=40))
        self.assertEqual(result["status"], "promote"); self.assertTrue(result["audit"]["valid"])
        self.assertLess(len(result["artifact"]["pairs"]),40)
        self.assertEqual(len(ledger.to_dict()["allocations"]),1)

    def test_wrong_forward_never_reaches_timing_or_spends_alpha(self):
        ledger = TrialLedger()
        with patch("auto_kernel.sequential_runner._measure") as measure:
            result = run_sequential_trial(reference,bad,[],inputs,ledger,trial_id="bad")
        self.assertEqual(result["status"],"correctness_rejected");measure.assert_not_called()
        self.assertEqual(ledger.to_dict()["allocations"],[])

    def test_unpromising_trial_keeps_every_measurement(self):
        with patch("auto_kernel.sequential_runner._measure",return_value=100):
            result=run_sequential_trial(reference,candidate,[],inputs,TrialLedger(),trial_id="same",spec=GateSpec(min_pairs=4,max_pairs=12))
        self.assertEqual(result["status"],"no_evidence");self.assertEqual(len(result["artifact"]["pairs"]),12)
