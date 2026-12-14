import unittest
from unittest.mock import patch
import torch
from auto_kernel.guarded_dispatch import GuardedKernel
from auto_kernel.sequential import GateSpec
from auto_kernel.sequential_runner import run_sequential_trial
from auto_kernel.trial_ledger import TrialLedger


def reference(x): return x.square()
def candidate(x): return x*x
def different(x): return x+1
def inputs(): return {"x": torch.arange(8.)}


class DispatchTests(unittest.TestCase):
    def evidence(self):
        with patch("auto_kernel.sequential_runner._measure",side_effect=lambda fn,*args:200 if fn is reference else 100):
            return run_sequential_trial(reference,candidate,[],inputs,TrialLedger(),trial_id="approved",spec=GateSpec(min_pairs=4,max_pairs=40))

    def test_unknown_shape_or_runtime_uses_baseline(self):
        guarded=GuardedKernel(reference,candidate,self.evidence(),[("__timed__",inputs)])
        torch.testing.assert_close(guarded(**inputs()),reference(**inputs()));self.assertEqual(guarded.last_route,"candidate")
        guarded(x=torch.arange(9.));self.assertEqual(guarded.last_route,"baseline")
        with torch.no_grad(): guarded(**inputs())
        self.assertEqual(guarded.last_route,"baseline")

    def test_changed_candidate_code_and_incomplete_rechecks_are_not_approved(self):
        evidence=self.evidence()
        with self.assertRaises(ValueError):GuardedKernel(reference,different,evidence,[("__timed__",inputs)])
        with self.assertRaises(ValueError):GuardedKernel(reference,candidate,evidence,[("wrong-name",inputs)])
        guarded=GuardedKernel(reference,candidate,evidence,[("__timed__",inputs)])
        old=candidate.__code__
        try:
            candidate.__code__=different.__code__;guarded(**inputs());self.assertEqual(guarded.last_route,"baseline")
        finally:candidate.__code__=old

    def test_evidence_or_property_mutation_does_not_expand_approval(self):
        evidence=self.evidence()
        guarded=GuardedKernel(reference,candidate,evidence,[("__timed__",inputs)])
        evidence["artifact"]["contract"]["operator"]="changed"
        exposed=guarded.contract;exposed["operator"]="also changed"
        self.assertEqual(guarded.contract["operator"],"kernel")
        guarded(**inputs());self.assertEqual(guarded.last_route,"candidate")

    def test_autocast_and_inference_mode_do_not_reuse_approval(self):
        guarded=GuardedKernel(reference,candidate,self.evidence(),[("__timed__",inputs)])
        with torch.autocast("cpu",dtype=torch.bfloat16):
            guarded(**inputs());self.assertEqual(guarded.last_route,"baseline")
        with torch.no_grad():
            evidence=self.evidence()
            guarded=GuardedKernel(reference,candidate,evidence,[("__timed__",inputs)])
            guarded(**inputs());self.assertEqual(guarded.last_route,"candidate")
            with torch.inference_mode():
                guarded(**inputs());self.assertEqual(guarded.last_route,"baseline")
