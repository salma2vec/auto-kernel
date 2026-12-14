# auto-kernel

auto-kernel tests whether an operator rewrite is correct and faster inside a measured workload. It profiles a workload, extracts a hot operation, searches a bounded family of substitutions and records the decision to keep or reject each candidate.

The default RMSNorm search tests explicit algebraic changes and native PyTorch operations. Candidate, incumbent and reference timings are interleaved. Promotion requires a practical median speedup and an exact sign-test gate across at least 11 paired repetitions, with alpha divided across a maximum of 100 decisions. Reports retain source hashes, raw timings, correctness checks and rejection reasons.

## Run

Requires Python 3.10+ and PyTorch 2.13+. The CPU path works without accelerator hardware.

```bash
python -m pip install -e .
python prepare.py
python optimize.py --device cpu --seed 42 --repeats 11 --iterations 25 \
  --minimum-speedup 1.05 --output workspace/search-001
python -m unittest -q
```

Each search needs a new output directory. The selected source becomes the active implementation after the search completes. Candidate modules execute as trusted local Python.

## Evidence and scope

The final frozen [timing calibration](docs/search-calibration.md) recorded **0/100 same-code false promotions and 19/20 slowdown detections on each of Apple M1 CPU and MPS**. Earlier failed rules and raw trials remain available.

The [workload study](docs/workload-validation.md) matched an always-native baseline; additional search value remains unproven. These measurements cover synthetic workloads and bounded native substitutions. CUDA performance requires separate hardware validation.

CI runs unit tests and builds the wheel. [Methodology and related work](docs/methodology.md) describe the profiling assumptions and experimental limits.

[MIT license](LICENSE).
