# auto-kernel

Test kernel rewrites against an explicit workload; retain correctness, timing and
selection evidence. The system profiles operators, searches bounded substitutions
and keeps the baseline when a candidate lacks evidence.

The sequential workflow adds tensor-layout contracts, forward + gradient checks,
randomized paired timing, preallocated testing budgets and exact decision replay.
A process-local guard selects an approved implementation only for its recorded
layout and runtime context.

## Run

Python 3.10+ and PyTorch 2.13+. CPU operation needs no accelerator.

```bash
python -m pip install -e .
python -m auto_kernel.sequential_experiment --output workspace/sequential-new
python -m auto_kernel.replay_panel workspace/sequential-new
python -m unittest -q
```

Each collection needs a new directory. The original fixed-repetition search is
available through `optimize.py`:

```bash
python optimize.py --device cpu --seed 42 --repeats 11 --iterations 25 \
  --minimum-speedup 1.05 --output workspace/search-new
```

## Evidence

Two retained CPU panels each selected 2/8 native rewrites, with 0/8 identical-code
and 0/2 deliberate-slowdown promotions. Both selected native linear operations.
Their observed equal-traffic mean improvements were 1.094x and 1.084x over this
repository's explicit implementations. These are small synthetic CPU workloads;
dispatch overhead and CUDA performance are outside those measurements.

[Sequential evidence](docs/SEQUENTIAL_EVIDENCE.md) contains the mathematics,
assumptions, retained results and reproduction commands. The independent audit
recomputes decisions using exact fractions and checks that every declared control
is present. Correctness checks cover finite examples; local candidates are trusted
Python code.

Earlier [timing calibration](docs/search-calibration.md) and
[workload validation](docs/workload-validation.md) remain available, including
failed rules. CI tests Python 3.11/3.12, replays both panels and exercises the
installed wheel outside the checkout.

[MIT license](LICENSE).
