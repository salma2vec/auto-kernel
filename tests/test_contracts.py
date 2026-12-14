import unittest
import torch
from auto_kernel.contracts import workload_contract, input_signature


class ContractTests(unittest.TestCase):
    def test_layout_scalar_and_gradient_context_are_bound(self):
        x = torch.arange(12, dtype=torch.float32).reshape(3, 4)
        a = workload_contract("rms", {"x": x, "eps": 1e-6})
        self.assertEqual(a, workload_contract("rms", {"eps": 1e-6, "x": x.clone()}))
        self.assertNotEqual(a["sha256"], workload_contract("rms", {"x": x, "eps": 1e-5})["sha256"])
        self.assertNotEqual(input_signature(x), input_signature(x.T.contiguous().T))
        with torch.no_grad():
            self.assertNotEqual(a["sha256"], workload_contract("rms", {"x": x, "eps": 1e-6})["sha256"])

    def test_aliases_are_canonical_and_distinguished_from_independent_storage(self):
        a = torch.arange(8.)
        b = a.clone()
        self.assertEqual(input_signature([a, a[2:]]), input_signature([b, b[2:]]))
        self.assertNotEqual(input_signature([a, a]), input_signature([a, a.clone()]))

    def test_unsupported_inputs_and_nonfinite_metadata_fail_closed(self):
        for value in (float("nan"), object(), {3: torch.ones(1)}):
            with self.assertRaises(ValueError):
                input_signature(value)
        cyclic = []; cyclic.append(cyclic)
        with self.assertRaises(ValueError):
            input_signature(cyclic)
