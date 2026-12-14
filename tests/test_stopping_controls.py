from fractions import Fraction
import unittest
from auto_kernel.stopping_controls import fair_coin_crossing
from auto_kernel.correctness_matrix import verify_cases
from auto_kernel.research_kernels import OPERATORS,correctness_cases


class StoppingControlTests(unittest.TestCase):
    def test_optional_stopping_control_and_fixed_test_negative_control(self):
        sequential=fair_coin_crossing();fixed=fair_coin_crossing(method="peek_fixed_sign")
        self.assertLessEqual(Fraction(sequential["crossing_probability"]),Fraction(1,20))
        self.assertGreater(Fraction(fixed["crossing_probability"]),Fraction(1,20))

    def test_real_operator_cases_cover_gradients_and_noncontiguous_layouts(self):
        for operator,(reference,candidate) in OPERATORS.items():
            result=verify_cases(reference,candidate,correctness_cases(operator),operator=operator,rtol=1e-4,atol=1e-5)
            self.assertTrue(result["valid"],result)
            self.assertTrue(any(r["gradient_checked"] for r in result["cases"]))
