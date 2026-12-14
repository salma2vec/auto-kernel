"""Traffic-weighted descriptive latency with explicit unsupported-workload mass."""
from fractions import Fraction
import math
from .sequential import rational
from .timing_audit import audit_timing


def summarize_workload(evidence_by_workload, traffic):
    if type(evidence_by_workload) is not dict or type(traffic) is not dict or not traffic:
        raise ValueError("provide evidence and declared traffic weights")
    weights = {name: rational(value) for name, value in traffic.items()}
    if any(type(name) is not str or not name or value < 0 for name, value in weights.items()) or sum(weights.values()) <= 0:
        raise ValueError("traffic weights must be nonnegative with positive total")
    total_weight = sum(weights.values()); missing = Fraction(0)
    baseline_total = candidate_total = approved_total = Fraction(0)
    rows = []
    for name, weight in weights.items():
        if weight == 0:
            continue
        if name not in evidence_by_workload:
            missing += weight; rows.append({"workload": name, "status": "unsupported", "weight": str(weight)})
            continue
        evidence = evidence_by_workload[name]
        audit = audit_timing(evidence["artifact"], evidence["ledger"], evidence["correctness"])
        if not audit["valid"]:
            raise ValueError("invalid workload evidence: " + audit["reason"])
        artifact = evidence["artifact"]; pairs = artifact["pairs"]
        denominator = len(pairs) * artifact["protocol"]["repeats"]
        baseline = Fraction(sum(p["baseline_ns"] for p in pairs), denominator)
        candidate = Fraction(sum(p["candidate_ns"] for p in pairs), denominator)
        selected = candidate if audit["decision"] == "promote" else baseline
        baseline_total += weight * baseline; candidate_total += weight * candidate; approved_total += weight * selected
        rows.append({"workload": name, "status": audit["decision"], "weight": str(weight),
                     "baseline_mean_ns": float(baseline), "candidate_mean_ns": float(candidate),
                     "mean_speedup": float(baseline/candidate), "selected_mean_ns": float(selected),
                     "workload_sha": artifact["contract"]["sha256"]})
    complete = missing == 0
    covered_weight = total_weight - missing
    return {"schema_version": 1, "status": "complete" if complete else "partial", "rows": rows,
            "covered_traffic_fraction": str(covered_weight/total_weight),
            "traffic_speedup": float(baseline_total/candidate_total) if complete else None,
            "selected_traffic_speedup": float(baseline_total/approved_total) if complete else None,
            "worst_observed_mean_speedup": min((r["mean_speedup"] for r in rows if "mean_speedup" in r), default=None),
            "scope": "descriptive arithmetic means under declared traffic; optional-stopping gate tests conditional win probability, not expected latency; dispatch overhead excluded"}
