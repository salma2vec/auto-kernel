"""Retain CPU operator trials, same-code/slowdown controls and stopping calibration."""
import argparse
import json
from pathlib import Path
import torch
from .research_kernels import OPERATORS, correctness_cases, input_factory, slow_rms, wrong_rms
from .sequential import GateSpec
from .sequential_runner import run_sequential_trial
from .stopping_controls import fair_coin_crossing
from .trial_ledger import TrialLedger
from .workspace import write_json
from .workload_risk import summarize_workload


def run_panel(destination, *, max_pairs=96, context_note="shared development host; no CPU affinity or isolation"):
    destination=Path(destination)
    if destination.exists() and any(destination.iterdir()):
        raise ValueError("use a new or empty output directory to preserve prior outcomes")
    destination.mkdir(parents=True,exist_ok=True)
    previous_threads=torch.get_num_threads();torch.set_num_threads(1)
    ledger=TrialLedger();rows=[];selected={}
    try:
        for operator,(reference,native) in OPERATORS.items():
            for hidden in (31,128):
                timed=input_factory(operator,hidden,seed=101)
                variants=[("native",native),("same_code",reference)]
                if operator=="rms_norm":variants.append(("slowdown",slow_rms))
                for variant,candidate in variants:
                    name=f"{operator}-{hidden}-{variant}"
                    result=run_sequential_trial(reference,candidate,correctness_cases(operator),timed,ledger,
                        trial_id=name,operator=operator,spec=GateSpec(min_pairs=12,max_pairs=max_pairs),
                        order_seed=len(rows),warmup=3,repeats=5,ledger_path=destination/"ledger.json",rtol=1e-4,atol=1e-5)
                    write_json(destination/(name+'.json'),result)
                    row={"trial":name,"operator":operator,"hidden":hidden,"variant":variant,"status":result["status"],
                         "pairs":len(result["artifact"]["pairs"]) if result["artifact"] else 0,
                         "audit":result["audit"],"correctness":result["correctness"]["valid"]}
                    rows.append(row)
                    if variant=="native" and result["artifact"] is not None:selected[f"{operator}-{hidden}"]=result
        rejected=run_sequential_trial(OPERATORS["rms_norm"][0],wrong_rms,correctness_cases("rms_norm"),
            input_factory("rms_norm"),ledger,trial_id="wrong-rms",operator="rms_norm")
        write_json(destination/'wrong-rms.json',rejected)
        traffic=summarize_workload(selected,{name:"1" for name in selected})
        controls=[fair_coin_crossing(method=method) for method in ("mixture","peek_fixed_sign")]
        report={"schema_version":1,"device":"cpu","torch":torch.__version__,"threads":1,"trials":rows,
                "collection_context":context_note,
                "rejected_control":rejected["status"],"traffic":traffic,"stopping_controls":controls,
                "counts":{"trials":len(rows),"promotions":sum(r["status"]=='promote' for r in rows),
                          "same_code_promotions":sum(r["variant"]=='same_code' and r["status"]=='promote' for r in rows),
                          "slowdown_promotions":sum(r["variant"]=='slowdown' and r["status"]=='promote' for r in rows)},
                "scope":"small synthetic CPU shapes and classical native PyTorch candidates; all outcomes retained; no GPU claim"}
        write_json(destination/'summary.json',report);return report
    finally:torch.set_num_threads(previous_threads)


def main(argv=None):
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--output',required=True)
    parser.add_argument('--max-pairs',type=int,default=96)
    parser.add_argument('--context-note',default="shared development host; no CPU affinity or isolation")
    args=parser.parse_args(argv)
    report=run_panel(args.output,max_pairs=args.max_pairs,context_note=args.context_note)
    print(json.dumps({"output":args.output,**report["counts"]}))


if __name__=='__main__':main()
