from copy import deepcopy
from fractions import Fraction
import unittest
from auto_kernel.trial_ledger import TrialLedger, verify_ledger


class LedgerTests(unittest.TestCase):
    def test_preallocated_trials_share_one_error_budget(self):
        ledger = TrialLedger("1/20")
        for i in range(20):
            record = ledger.reserve(str(i), candidate_sha="1"*64, reference_sha="2"*64, workload_sha="3"*64, protocol_sha="4"*64)
            self.assertEqual(Fraction(record["alpha"]), Fraction(1,20*2**(i+1)))
        report = verify_ledger(ledger.to_dict())
        self.assertTrue(report["valid"]); self.assertLess(Fraction(report["spent_alpha"]), Fraction(1,20))
        resumed = TrialLedger(payload=ledger.to_dict())
        with self.assertRaises(ValueError):
            resumed.reserve("0", candidate_sha="1"*64, reference_sha="2"*64, workload_sha="3"*64, protocol_sha="4"*64)

    def test_tampering_order_and_invalid_digests_are_rejected(self):
        ledger = TrialLedger(); ledger.reserve("trial", candidate_sha="1"*64, reference_sha="2"*64, workload_sha="3"*64, protocol_sha="4"*64)
        for field, value in (("alpha", "1/2"), ("candidate_sha", "4"*64), ("previous_sha", "1"*64)):
            data = ledger.to_dict(); data["allocations"][0][field] = value
            self.assertFalse(verify_ledger(data)["valid"])
        with self.assertRaises(ValueError):
            ledger.reserve("bad", candidate_sha="path", reference_sha="2"*64, workload_sha="3"*64, protocol_sha="4"*64)
