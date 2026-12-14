import unittest
import torch
from auto_kernel.correctness_matrix import verify_cases


def reference(x):
    return x.square()


def wrong_gradient(x):
    return x.detach().square() + x * 0


def mutating(x):
    result = x.square(); x.detach().add_(1); return result


def fixture():
    return {"x": torch.arange(12., dtype=torch.float64).reshape(3, 4).T.requires_grad_()}


class CorrectnessMatrixTests(unittest.TestCase):
    def test_noncontiguous_forward_and_gradient_check(self):
        report = verify_cases(reference, reference, [("transpose", fixture)])
        self.assertTrue(report["valid"])
        self.assertTrue(report["cases"][0]["gradient_checked"])

    def test_wrong_backward_and_input_mutation_are_rejected(self):
        for candidate in (wrong_gradient, mutating):
            self.assertFalse(verify_cases(reference, candidate, [("transpose", fixture)])["valid"])

    def test_nondeterministic_case_factory_is_rejected_before_timing(self):
        count = [0]
        def factory():
            count[0] += 1
            return {"x": torch.tensor([float(count[0])])}
        self.assertFalse(verify_cases(reference, reference, [("changing", factory)])["valid"])
