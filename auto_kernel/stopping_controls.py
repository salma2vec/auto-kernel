"""Exact fair-coin prefix calculations for an e-process and repeated fixed tests."""
from fractions import Fraction
from math import comb
from .sequential import rational


def fair_coin_crossing(horizon=64, alpha="1/20", *, method="mixture", min_pairs=12):
    if type(horizon) is not int or not 1 <= horizon <= 256 or type(min_pairs) is not int or not 1 <= min_pairs <= horizon:
        raise ValueError("invalid finite horizon")
    alpha = rational(alpha)
    if not 0 < alpha < 1 or method not in ("mixture", "peek_fixed_sign"):
        raise ValueError("invalid control method")
    bets = [Fraction(1,10), Fraction(1,4), Fraction(1,2)]
    alive = {0: 1}; absorbed = 0
    for n in range(1, horizon+1):
        successors = {}
        for wins, count in alive.items():
            for next_wins in (wins, wins+1):
                successors[next_wins] = successors.get(next_wins, 0)+count
        alive = {}
        for wins, count in successors.items():
            if method == "mixture":
                evidence = sum((1+b)**wins * (1-b)**(n-wins) for b in bets)/len(bets)
                crossed = evidence >= 1/alpha
            else:
                pvalue = Fraction(sum(comb(n,k) for k in range(wins,n+1)), 2**n)
                crossed = pvalue <= alpha
            if n >= min_pairs and crossed:
                absorbed += count*2**(horizon-n)
            else: alive[wins] = count
    probability = Fraction(absorbed,2**horizon)
    return {"method": method, "horizon": horizon, "min_pairs": min_pairs, "alpha": str(alpha),
            "crossing_probability": str(probability), "probability": float(probability),
            "scope": "exact independent fair-coin prefix calculation, not measured hardware error rates"}
