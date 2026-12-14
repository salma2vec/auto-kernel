from fractions import Fraction
import itertools
import math
import unittest
from auto_kernel.sequential import GateSpec, SequentialGate


class SequentialTests(unittest.TestCase):
    def test_near_unit_exact_bet_does_not_round_into_zero_capital(self):
        gate=SequentialGate(GateSpec(bets=("999999999999999999/1000000000000000000",),min_pairs=1,max_pairs=1))
        result=gate.observe(100,100)
        self.assertAlmostEqual(result["log_e"],math.log(1e-18),places=12)
        self.assertEqual(result["decision"],"no_evidence")

    def test_exact_threshold_ties_are_losses_and_wins_accumulate(self):
        gate = SequentialGate(GateSpec(min_pairs=1, max_pairs=40))
        self.assertEqual(gate.observe(105, 100)["wins"], 0)
        for _ in range(39):
            result = gate.observe(200, 100)
        self.assertEqual(result["decision"], "promote")
        self.assertGreaterEqual(result["promoted_at"], 1)

    def test_log_mixture_matches_exact_rational_capital_on_every_short_path(self):
        spec = GateSpec(min_pairs=1)
        for path in itertools.product((0, 1), repeat=7):
            gate = SequentialGate(spec); capitals = [Fraction(1)] * 3
            for win in path:
                gate.observe(200 if win else 100, 100)
                capitals = [v * (1 + Fraction(b) * (1 if win else -1)) for v, b in zip(capitals, spec.bets)]
            self.assertAlmostEqual(math.exp(gate.log_e), float(sum(capitals)/3), places=12)

    def test_bad_timings_and_pair_budget_are_rejected(self):
        gate = SequentialGate(GateSpec(min_pairs=1, max_pairs=1))
        for pair in ((0, 1), (True, 1), (1.0, 1), (1, -1)):
            with self.assertRaises(ValueError): gate.observe(*pair)
        self.assertEqual(gate.observe(100, 100)["decision"], "no_evidence")
        with self.assertRaises(ValueError): gate.observe(100, 100)
