# Sequential kernel evidence

## Research question

Can an adaptive kernel search stop early, retain an auditable error budget and
avoid applying a measured improvement to an untested workload?

The implementation connects three checks: a workload and correctness contract;
an anytime-valid test under a stated conditional null; a process-local dispatch
guard. The fixed-repetition search in `optimize.py` remains a separate workflow.

## Contract and collection

`contracts.py` records tensor shapes, strides, aliases, storage offsets, dtypes,
devices, gradient flags and scalar arguments. Its runtime key includes PyTorch,
thread settings, gradient and inference modes, autocast dtype/enabled flags,
matrix precision, backend determinism flags and a process nonce. Persisted timing artifacts
can be replayed elsewhere; dispatch approval is intentionally local to the
process that collected it.

`correctness_matrix.py` compares forward values and weighted-output gradients,
checks reproducible input factories, and rejects input mutation. The panel covers
odd widths, noncontiguous views, float64 gradients and zero inputs. These are
finite example checks. Their tolerances are recorded; they are not a proof for
every input or a guarantee for a different dtype.

Before timing, `TrialLedger.reserve` binds the candidate and reference source
hashes, input contract and measurement protocol. The collector hashes the actual
input values, checks source stability, randomizes AB/BA order, synchronizes the
device and retains every integer nanosecond observation. Top-level local Python
functions are trusted code. Source hashes do not capture arbitrary global state,
native library internals or a malicious candidate's behavior.

## Test and budget

For pair t, define W_t = 1 when baseline time exceeds 1.05 times candidate time;
otherwise W_t = 0. Ties count against promotion. For each fixed bet b in
{0.1, 0.25, 0.5}, update:

```text
M_b(t) = product_s<=t [1 + b (2 W_s - 1)]
E(t) = mean_b M_b(t)
```

Under the conditional null P(W_t = 1 | past) <= 1/2, E is a nonnegative
supermartingale starting at one. Promotion requires E >= 1/alpha after at least
12 pairs. The collector stops at the first crossing or its declared pair budget.
The gate tests a conditional win probability; it does not provide a confidence
interval for mean latency or an end-to-end speedup.

The i-th trial receives alpha_total / 2^(i+1), for i starting at zero. The sum
within one retained ledger is below alpha_total, even when later candidates are
chosen adaptively. The implementation caps ledgers at 40 trials and artifacts at
4,096 pairs. A new ledger starts a new budget; the implementation does not claim
a portfolio-wide guarantee across undisclosed restarts.

`timing_audit.py` recomputes the capital with exact rational arithmetic without
using the online gate. It verifies the preallocated protocol, random-order
schedule, input binding and reported decision. The online implementation uses
log arithmetic; any decision inconsistent with exact replay is rejected.

Randomized order reduces one source of bias. It does not establish the
conditional null on a thermally unstable or competing workload. Hash chains
provide internal consistency, not authenticated timestamps or proof that a
separate failed experiment was disclosed.

## Retained results

Both runs use CPU PyTorch 2.15.0, one intra-op thread, shape 4 x 8 x H with
H in {31, 128}, 3 warmups and 5 calls per observation. Each has 18 timed trials:
8 native replacements, 8 identical-code controls and 2 deliberate slowdowns.
A wrong-answer RMSNorm control is rejected before spending a timing allocation.
The pair limit is 96; all outcomes remain in the repository.

| Measurement | First collection | Repeat |
| --- | ---: | ---: |
| Native replacements promoted | 2/8 | 2/8 |
| Identical-code controls promoted | 0/8 | 0/8 |
| Deliberate slowdowns promoted | 0/2 | 0/2 |
| Linear H=31 observed mean speedup | 1.395x | 1.381x |
| Linear H=128 observed mean speedup | 1.313x | 1.312x |
| Selected equal-traffic mean speedup | 1.094x | 1.084x |

Only the native linear replacements cross the gate in these collections. RMSNorm,
LayerNorm and softmax do not. Selection uses the baseline for unpromoted workloads.
Traffic results are descriptive arithmetic means over equal declared weights;
they exclude Python guard overhead. The baselines are this repository's explicit
operator implementations, not the best available library implementation.

The first collection overlapped operator-validation tests. The repeat began
after those tests completed. Both used a shared development host without CPU
affinity or isolation. These small CPU results establish an executable study;
they are not CUDA, production-throughput or general false-positive-rate claims.

An exact finite-horizon control enumerates fair-coin prefix mass for 64 looks,
starting at look 12. At alpha=0.05, repeated fixed sign tests cross with probability
0.151652438; the mixture rule crosses with probability 0.019400014. This is a
mathematical calculation under an independent fair-coin model, separate from the
CPU measurements. The fixed-look negative control demonstrates why optional
stopping needs its own analysis.

The retained panels predate the context-v2 precision fields. Their original
contracts remain intact for replay; new collection and dispatch use context v2.
They cannot be activated in a different process through the guard.

## Reproduce and replay

```bash
python -m auto_kernel.replay_panel experiments/sequential-reference
python -m auto_kernel.replay_panel experiments/sequential-repeat
python -m auto_kernel.sequential_experiment --output workspace/sequential-new
python -m auto_kernel.replay_panel workspace/sequential-new
```

`replay_panel` executes no candidate code. It checks all expected controls and
ledger prefixes, recomputes the exact decisions and traffic summaries, and
rejects missing trials, altered aggregates and duplicate JSON keys. It verifies
the declared panel, not the truth of the original clock measurements.

`GuardedKernel` additionally rechecks all original case identities in the current
process. Unknown layouts or runtime contexts use the trusted baseline. Mutated
candidate code loses selection. A changed baseline is an error. All admissible
inputs must still satisfy the caller's semantic assumptions.

CI runs the unit suite, replays both retained panels and builds the wheel on
Python 3.11 and 3.12. It collects and replays a fresh small panel from the installed
wheel outside the checkout. CI checks integrity and correctness; it does not
require a hardware-dependent number of promotions.

## Research context

- [KernelBench (ICML 2025)](https://proceedings.mlr.press/v267/ouyang25a.html)
  motivates evaluating generated kernels on both correctness and measured
  performance. This project uses its own four-operator panel, not a KernelBench score.
- [FlashInfer-Bench (MLSys 2026)](https://proceedings.mlsys.org/paper_files/paper/2026/hash/37e44c4b5321605735be9761f9b758fc-Abstract-Conference.html)
  motivates explicit workload, implementation and evaluation records. This
  repository's guard is a small research implementation, not FlashInfer integration.
- [Ramdas et al., Safe Anytime-Valid Inference (2023)](https://arxiv.org/abs/2210.01948)
  supplies the test-martingale and optional-stopping foundation. The statistical
  method is established; the work here is its implementation and independent
  replay within a workload-specific kernel workflow.
