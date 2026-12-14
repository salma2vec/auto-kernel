"""Audit a complete retained operator panel without executing candidate kernels."""
import argparse
import json
from pathlib import Path

from .stopping_controls import fair_coin_crossing
from .timing_audit import audit_timing
from .trial_ledger import verify_ledger
from .workload_risk import summarize_workload


def _unique_object(pairs):
    result = {}
    for key, value in pairs:
        if key in result:
            raise ValueError("duplicate JSON key")
        result[key] = value
    return result


def _load(path):
    if path.stat().st_size > 2_000_000:
        raise ValueError("panel member exceeds two megabytes")
    def invalid_constant(value):
        raise ValueError("nonfinite JSON constant: " + value)
    return json.loads(path.read_text(), object_pairs_hook=_unique_object,
                      parse_constant=invalid_constant)


def _expected_trials():
    return [(f"{operator}-{hidden}-{variant}", operator, hidden, variant)
            for operator in ("rms_norm", "layer_norm", "softmax", "linear")
            for hidden in (31, 128)
            for variant in (("native", "same_code", "slowdown")
                            if operator == "rms_norm" else ("native", "same_code"))]


def replay_panel(directory):
    """Check declared completeness and recompute every reported decision.

    This verifies a fixed panel schema, including negative controls. It cannot
    authenticate measurements or establish that no separate run was omitted.
    """
    try:
        directory = Path(directory)
        report = _load(directory / "summary.json")
        ledger = _load(directory / "ledger.json")
        check = verify_ledger(ledger)
        if not check["valid"]:
            raise ValueError(check["reason"])
        fields = {"schema_version", "device", "torch", "threads", "trials", "collection_context",
                  "rejected_control", "traffic", "stopping_controls", "counts", "scope"}
        if type(report) is not dict or set(report) != fields or report["schema_version"] != 1:
            raise ValueError("invalid panel summary schema")
        if report["device"] != "cpu" or report["threads"] != 1 or not isinstance(report["collection_context"], str) or not report["collection_context"]:
            raise ValueError("missing or unsupported collection context")
        expected = _expected_trials()
        rows = report["trials"]
        if type(rows) is not list or len(rows) != len(expected) or len(ledger["allocations"]) != len(expected):
            raise ValueError("the declared panel is incomplete")
        selected = {}; decisions = []
        for index, (row, (name, operator, hidden, variant)) in enumerate(zip(rows, expected)):
            bundle = _load(directory / (name + ".json"))
            if set(bundle) != {"status", "artifact", "correctness", "ledger", "audit", "sources"}:
                raise ValueError("invalid collected trial fields")
            allocation = ledger["allocations"][index]
            if allocation["trial_id"] != name or bundle["ledger"] != {**ledger, "allocations": ledger["allocations"][:index+1]}:
                raise ValueError("trial order or ledger prefix differs")
            if bundle["sources"] != {key: allocation[key] for key in ("candidate_sha", "reference_sha")}:
                raise ValueError("source binding differs")
            artifact = bundle["artifact"]
            if artifact["allocation_sha"] != allocation["sha256"] or artifact["contract"]["operator"] != operator:
                raise ValueError("trial identity differs")
            audit = audit_timing(artifact, ledger, bundle["correctness"])
            if not audit["valid"]:
                raise ValueError(name + ": " + audit["reason"])
            if bundle["status"] != audit["decision"] or bundle["audit"] != audit:
                raise ValueError("stored audit or decision differs")
            expected_row = {"trial": name, "operator": operator, "hidden": hidden, "variant": variant,
                            "status": audit["decision"], "pairs": len(artifact["pairs"]),
                            "audit": audit, "correctness": True}
            if row != expected_row:
                raise ValueError("summary row differs from raw evidence")
            decisions.append((variant, audit["decision"]))
            if variant == "native":
                selected[f"{operator}-{hidden}"] = bundle
        counts = {"trials": len(decisions), "promotions": sum(d == "promote" for _, d in decisions),
                  "same_code_promotions": sum(v == "same_code" and d == "promote" for v, d in decisions),
                  "slowdown_promotions": sum(v == "slowdown" and d == "promote" for v, d in decisions)}
        traffic = summarize_workload(selected, {name: "1" for name in selected})
        if report["counts"] != counts or report["traffic"] != traffic:
            raise ValueError("aggregate result differs from raw evidence")
        controls = [fair_coin_crossing(method=m) for m in ("mixture", "peek_fixed_sign")]
        if report["stopping_controls"] != controls:
            raise ValueError("optional-stopping control differs from exact calculation")
        rejected = _load(directory / "wrong-rms.json")
        if (set(rejected) != {"status", "correctness", "artifact", "audit"}
            or rejected["status"] != "correctness_rejected" or rejected["artifact"] is not None
            or rejected["audit"] is not None or rejected["correctness"]["valid"] is not False
            or not any(case["passed"] is False for case in rejected["correctness"]["cases"])
            or report["rejected_control"] != rejected["status"]):
            raise ValueError("wrong-answer control was not rejected")
        return {"valid": True, **counts, "rejected_controls": 1, "spent_alpha": check["spent_alpha"],
                "scope": "complete declared panel and exact decision replay; measurement authenticity requires trusted collection"}
    except (ValueError, TypeError, KeyError, OSError, AttributeError, RecursionError) as error:
        return {"valid": False, "reason": str(error)}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory")
    result = replay_panel(parser.parse_args(argv).directory)
    print(json.dumps(result, sort_keys=True))
    return 0 if result["valid"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
