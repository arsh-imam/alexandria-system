"""Maintainer tool: derive the public inputs from an extracted V3 review kit.
Usage: python3 export_inputs.py /path/to/extracted-kit /path/to/new-directory
The reader workflow uses the shipped inputs and does not require the kit.
"""
import argparse
import csv
import json
import statistics
from collections import Counter, defaultdict
from pathlib import Path

METRICS = ("containment", "f1", "J1", "J2")
REPS = ("R1", "R2", "R3")
NAMES = {"full":"hybrid", "archive_off":"archive-off", "mq_off":"base-query", "native_only":"native-only"}

def lines(path):
    return [json.loads(s) for s in path.read_text().splitlines() if s.strip()]

def dump(path, obj):
    path.write_text(json.dumps(obj, sort_keys=True, separators=(",", ":"), allow_nan=False)+"\n")

def main(kit, out):
    out.mkdir(parents=True, exist_ok=True)
    a = lines(kit/"ext07/04_SLIM_MATRIX/EXT07_SLIM_OUTCOME_MATRIX.jsonl")
    records = lines(kit/"ext08/matrix.jsonl")
    pairs = {(r["manifest_index"],r["replicate"],r["arm"]):r for r in records}
    order = sorted({k[0] for k in pairs})
    assert len(a)==len({r["qid"] for r in a})==len(order)==400
    assert len(pairs)==len(records)==2400
    b = []
    for q in order:
        r = pairs[q,"R1","full"]
        b.append({"source":r["source"],"stratum":r["stratum"],"cells":{
            rep:{arm:pairs[q,rep,arm]["values"] for arm in ("full","native_only")} for rep in REPS}})
    for name,rows,arms in (("ablation",a,("full","archive_off","mq_off")),("deployment",b,("full","native_only"))):
        totals, groups = [], []
        for source in ("PopQA","EntityQuestions"):
            sample=[r for r in rows if r["source"]==source]
            assert len(sample)==200
            for arm in arms:
                for rep in REPS:
                    vals=[r["cells"][rep][arm] for r in sample]
                    totals.append([source,NAMES[arm],rep,len(vals),*[sum(x[m] for x in vals) for m in METRICS]])
        # Preserve the two original protocols' within-stratum order and sorted group order.
        for stratum in sorted({r["stratum"] for r in rows}):
            group=[r for r in rows if r["stratum"]==stratum]
            assert len({r["source"] for r in group})==1
            g={"source":group[0]["source"],"stratum":stratum,"effects":{}}
            for arm in arms[1:]:
                g["effects"][NAMES[arm]]=[
                    [sum(r["cells"][rep]["full"][m] for rep in REPS)/3 -
                     sum(r["cells"][rep][arm][m] for rep in REPS)/3 for m in METRICS] for r in group]
            groups.append(g)
        dump(out/(name+".json"),{"metrics":METRICS,"arm_totals":totals,"groups":groups})
    resource={"runs":[],"delay_s":{},"arm_wall_s":{}}
    process=json.loads((kit/"ext08/process_level_inputs.json").read_text())
    disk=process["disk_inventory"]
    resource["bytes"]={s:disk[s]["bytes"] for s in ("native_archives","generator","reranker","aux_fast_index","aux_embedder")}
    for arm in ("full","native_only"):
        resource["arm_wall_s"][NAMES[arm]]=sorted(r["resource"]["wall_s"] for r in records if r["arm"]==arm)
        for rep in REPS:
            rr=[r["resource"] for r in records if (r["arm"],r["replicate"])==(arm,rep)]
            assert len(rr)==400
            cell=next(r for r in process["sampler_cells"] if (r["arm"],r["replicate"])==(arm,rep))
            resource["runs"].append(dict(arm=NAMES[arm],rep=rep,n=len(rr),
                peak_pss_kib=cell["arm_complete_resource_sampler"]["pss_kib_max"],
                totals={k:sum(r[k] for r in rr) for k in ("native_search_calls","reranker_pairs","process_majflt_delta","engine_search_s","wall_s")}))
    for rep in REPS:
        resource["delay_s"][rep]=sorted(pairs[q,rep,"full"]["resource"]["wall_s"]-
            pairs[q,rep,"native_only"]["resource"]["wall_s"] for q in order)
    # Only cross-tab counts, not question, response or judgement records.
    flag=lambda q,r,arm:int(pairs[q,r,arm]["values"]["containment"])
    resource["containment_pairs"]=dict(Counter(str(flag(q,r,"full"))+str(flag(q,r,"native_only")) for q in order for r in REPS))
    resource["discordant_questions"]=sum(any(flag(q,r,"full")!=flag(q,r,"native_only") for r in REPS) for q in order)
    dump(out/"device.json",resource)
    with (kit/"ext06/EXT06_OUTCOME_MATRIX_SLIM.csv").open() as f:
        historical=list(csv.DictReader(f))
    dump(out/"earlier.json",{"n_questions":len(historical),"n_replicates":3,"containment_positive":{
         NAMES[arm]:sum(int(float(r[rep+"_"+arm+"_C"])) for r in historical for rep in REPS)
         for arm in ("full","archive_off","mq_off")}})
if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("kit",type=Path); parser.add_argument("out",type=Path)
    args=parser.parse_args(); main(args.kit,args.out)
