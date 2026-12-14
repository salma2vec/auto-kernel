"""Fixed-bet mixture e-process for paired timing wins under optional stopping.

Null: conditional on prior pairs, P(candidate beats the predeclared practical
speed threshold) <= 1/2. This is a win-probability claim, not a mean-latency
claim. The hardware measurement process must justify that conditional model.
"""
from dataclasses import dataclass
from fractions import Fraction
import math


def rational(value):
    if type(value) not in (str, int) or len(str(value)) > 128:
        raise ValueError("use an integer or bounded exact rational string")
    try:
        parsed = Fraction(value)
    except (ValueError, ZeroDivisionError) as error:
        raise ValueError("invalid rational") from error
    if abs(parsed.numerator) > 10**18 or parsed.denominator > 10**18:
        raise ValueError("rational exceeds input bounds")
    return parsed


@dataclass(frozen=True)
class GateSpec:
    alpha: str = "1/100"
    minimum_speedup: str = "21/20"
    bets: tuple[str, ...] = ("1/10", "1/4", "1/2")
    min_pairs: int = 12
    max_pairs: int = 256

    def __post_init__(self):
        if not 0 < rational(self.alpha) < 1 or rational(self.minimum_speedup) < 1:
            raise ValueError("alpha must be in (0,1), and minimum_speedup at least one")
        if type(self.bets) is not tuple or not 1 <= len(self.bets) <= 32 or any(not 0 < rational(b) < 1 for b in self.bets):
            raise ValueError("bets must be a nonempty tuple of fractions in (0,1)")
        if type(self.min_pairs) is not int or type(self.max_pairs) is not int or not 1 <= self.min_pairs <= self.max_pairs <= 1000000:
            raise ValueError("invalid pair limits")

    def to_dict(self):
        return {"alpha": str(rational(self.alpha)), "minimum_speedup": str(rational(self.minimum_speedup)),
                "bets": [str(rational(b)) for b in self.bets], "min_pairs": self.min_pairs, "max_pairs": self.max_pairs}

    @classmethod
    def from_dict(cls, data):
        if type(data) is not dict or set(data) != {"alpha", "minimum_speedup", "bets", "min_pairs", "max_pairs"}:
            raise ValueError("invalid gate fields")
        if type(data["bets"]) is not list:
            raise ValueError("bets must be an array")
        return cls(**{**data, "bets": tuple(data["bets"])})


class SequentialGate:
    def __init__(self, spec=GateSpec()):
        self.spec = spec
        self.log_capitals = [0.0] * len(spec.bets)
        self.pairs = self.wins = 0
        self.log_e = 0.0
        self.promoted_at = None

    def observe(self, baseline_ns, candidate_ns):
        if any(type(t) is not int or not 0 < t <= 10**18 for t in (baseline_ns, candidate_ns)):
            raise ValueError("timings must be positive integer nanoseconds")
        if self.pairs >= self.spec.max_pairs:
            raise ValueError("predeclared pair budget exhausted")
        threshold = rational(self.spec.minimum_speedup)
        win = baseline_ns * threshold.denominator > candidate_ns * threshold.numerator
        sign = 1 if win else -1
        def log_factor(b):
            exact = 1 + sign * rational(b)
            return math.log(exact.numerator) - math.log(exact.denominator)
        self.log_capitals = [x + log_factor(b) for x, b in zip(self.log_capitals, self.spec.bets)]
        peak = max(self.log_capitals)
        self.log_e = peak + math.log(math.fsum(math.exp(x-peak) for x in self.log_capitals) / len(self.log_capitals))
        self.pairs += 1; self.wins += int(win)
        if self.pairs >= self.spec.min_pairs and self.log_e >= -math.log(float(rational(self.spec.alpha))) and self.promoted_at is None:
            self.promoted_at = self.pairs
        return self.snapshot()

    def snapshot(self):
        return {"pairs": self.pairs, "wins": self.wins, "log_e": self.log_e,
                "promoted_at": self.promoted_at,
                "decision": "promote" if self.promoted_at is not None else
                            "no_evidence" if self.pairs == self.spec.max_pairs else "insufficient"}
