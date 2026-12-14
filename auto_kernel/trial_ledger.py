"""Preallocate a summable testing budget before observing each candidate."""
from __future__ import annotations
import copy
import re
from .contracts import canonical_digest
from .sequential import rational


_SHA = re.compile(r"[0-9a-f]{64}")


def verify_ledger(payload):
    try:
        if type(payload) is not dict or set(payload) != {"schema_version", "total_alpha", "allocations"} or type(payload["schema_version"]) is not int or payload["schema_version"] != 1:
            raise ValueError("invalid ledger schema")
        total = rational(payload["total_alpha"])
        if not 0 < total < 1 or type(payload["allocations"]) is not list or len(payload["allocations"]) > 40:
            raise ValueError("invalid total alpha or trial count")
        previous = "0" * 64; names = set(); spent = 0
        for index, record in enumerate(payload["allocations"]):
            if type(record) is not dict or set(record) != {"index", "trial_id", "candidate_sha", "reference_sha", "workload_sha", "protocol_sha", "alpha", "previous_sha", "sha256"}:
                raise ValueError("invalid allocation fields")
            if type(record["index"]) is not int or record["index"] != index:
                raise ValueError("allocation sequence differs")
            name = record["trial_id"]
            if type(name) is not str or not name or len(name) > 128 or name in names:
                raise ValueError("invalid or reused trial identifier")
            names.add(name)
            for key in ("candidate_sha", "reference_sha", "workload_sha", "protocol_sha", "sha256"):
                if type(record[key]) is not str or _SHA.fullmatch(record[key]) is None:
                    raise ValueError("invalid evidence digest")
            amount = rational(record["alpha"])
            if amount != total / 2**(index+1):
                raise ValueError("allocation differs from the declared geometric spending schedule")
            if record["previous_sha"] != previous or record["sha256"] != canonical_digest({k:v for k,v in record.items() if k != "sha256"}):
                raise ValueError("allocation hash chain differs")
            previous = record["sha256"]; spent += amount
        return {"valid": True, "trials": len(names), "spent_alpha": str(spent), "remaining_alpha": str(total-spent), "head_sha": previous}
    except (ValueError, TypeError, KeyError) as error:
        return {"valid": False, "reason": str(error)}


class TrialLedger:
    def __init__(self, total_alpha="1/20", *, payload=None):
        self._payload = copy.deepcopy(payload) if payload is not None else {
            "schema_version": 1, "total_alpha": str(rational(total_alpha)), "allocations": []}
        result = verify_ledger(self._payload)
        if not result["valid"]:
            raise ValueError(result["reason"])

    def reserve(self, trial_id, *, candidate_sha, reference_sha, workload_sha, protocol_sha):
        index = len(self._payload["allocations"])
        record = {"index": index, "trial_id": trial_id, "candidate_sha": candidate_sha,
                  "reference_sha": reference_sha, "workload_sha": workload_sha, "protocol_sha": protocol_sha,
                  "alpha": str(rational(self._payload["total_alpha"]) / 2**(index+1)),
                  "previous_sha": verify_ledger(self._payload)["head_sha"]}
        record["sha256"] = canonical_digest(record)
        proposal = self.to_dict(); proposal["allocations"].append(record)
        result = verify_ledger(proposal)
        if not result["valid"]:
            raise ValueError(result["reason"])
        self._payload = proposal
        return copy.deepcopy(record)

    def to_dict(self):
        return copy.deepcopy(self._payload)
