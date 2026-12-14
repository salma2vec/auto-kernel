"""Inspectable candidate kernels and deterministic held-out correctness cases."""
import time
import torch
from kernels import rms_norm, layer_norm, softmax, linear


def native_rms(x, weight, eps=1e-6):
    return torch.nn.functional.rms_norm(x, (x.shape[-1],), weight, eps)


def native_layer(x, weight, bias=None, eps=1e-5):
    return torch.nn.functional.layer_norm(x, (x.shape[-1],), weight, bias, eps)


def native_softmax(x, dim=-1):
    return torch.nn.functional.softmax(x, dim=dim)


def native_linear(x, weight, bias=None):
    return torch.nn.functional.linear(x, weight, bias)


def slow_rms(x, weight, eps=1e-6):
    time.sleep(.0001)
    return rms_norm.kernel_fn(x, weight, eps)


def wrong_rms(x, weight, eps=1e-6):
    return torch.zeros_like(x)


OPERATORS = {
    "rms_norm": (rms_norm.kernel_fn, native_rms),
    "layer_norm": (layer_norm.kernel_fn, native_layer),
    "softmax": (softmax.kernel_fn, native_softmax),
    "linear": (linear.kernel_fn, native_linear),
}


def input_factory(operator, hidden=31, *, seed=0, strided=False, gradients=False, dtype=torch.float32, zeros=False):
    if operator not in OPERATORS or type(hidden) is not int or not 1 <= hidden <= 8192:
        raise ValueError("invalid operator or hidden size")
    def make():
        generator = torch.Generator(device="cpu").manual_seed(seed)
        width = hidden*2 if strided else hidden
        x = torch.randn(4, 8, width, generator=generator, dtype=dtype)
        if strided: x = x[..., ::2]
        if zeros: x.zero_()
        x.requires_grad_(gradients)
        inputs = {"x": x}
        if operator == "softmax":
            inputs["dim"] = -1
        else:
            shape = (hidden//2+1, hidden) if operator == "linear" else (hidden,)
            inputs["weight"] = torch.randn(*shape, generator=generator, dtype=dtype).requires_grad_(gradients)
            if operator in ("linear", "layer_norm"):
                length = shape[0]
                inputs["bias"] = torch.randn(length, generator=generator, dtype=dtype).requires_grad_(gradients)
            if operator != "linear": inputs["eps"] = 1e-6 if operator == "rms_norm" else 1e-5
        return inputs
    return make


def correctness_cases(operator):
    return [("tail31", input_factory(operator,31,seed=7)),
            ("strided65", input_factory(operator,65,seed=11,strided=True)),
            ("float64_gradient17", input_factory(operator,17,seed=19,dtype=torch.float64,gradients=True)),
            ("zeros33", input_factory(operator,33,seed=23,zeros=True))]
