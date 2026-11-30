#!/usr/bin/env python3
"""Regenerate the public aggregate counts from the authorized D14.9 handoff.

No private records, identifiers, or text are written. Default: compare only.
"""
import argparse
import csv
import hashlib
import io
import json
from pathlib import Path
import zipfile

HERE=Path(__file__).resolve().parent
def sha(b): return hashlib.sha256(b).hexdigest()
def require(ok,msg):
    if not ok: raise ValueError(msg)
def rows(z,name):
    return list(csv.DictReader(io.StringIO(z.read(name).decode())))
def check_members(z):
    for name,h in json.loads(z.read("SHA256SUMS.json")).items():
        require(sha(z.read(name))==h,"Member identity: "+name)

def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("handoff",type=Path)
    ap.add_argument("--output",type=Path,help="optional new aggregate-only JSON file; refuses overwrite")
    args=ap.parse_args()
    expected=json.loads((HERE/"counts.json").read_text())
    p=expected["provenance"]
    require(sha(args.handoff.read_bytes())==p["final_handoff_zip"],"Private handoff identity")
    d={"schema":1,"provenance":p,"stages":expected["stages"],"categories":expected["categories"],
       "zones":expected["zones"],"exclusive_columns":expected["exclusive_columns"]}
    with zipfile.ZipFile(args.handoff) as h:
        check_members(h)
        a=h.read("ALEXANDRIA_D149_ARCHIVED_DIAGNOSTICS_V1.zip")
        b=h.read("ALEXANDRIA_D149_DEEP_ARCHIVAL_ANALYSIS_V1.zip")
        c=h.read("D149_FINAL_DIAGNOSTIC_CROSSCHECK_V1.json")
        require(sha(a)==p["archived_diagnostics_zip"] and sha(b)==p["deep_archival_zip"] and sha(c)==p["crosscheck_json"],"Inner provenance")
        cross=json.loads(c)
        require(cross["status"]=="PASS","Archived cross-check")
        with zipfile.ZipFile(io.BytesIO(a)) as z:
            check_members(z)
            f=rows(z,"ext08_exposure_funnel.csv")
            zones=rows(z,"ext08_gate_transitions.csv")
            audit=json.loads(z.read("raw_score_verification.json"))
            require(all(r["pass"] for r in audit),"Raw-score audit")
        with zipfile.ZipFile(io.BytesIO(b)) as z:
            check_members(z)
            exclusive=rows(z,"exclusive_nonwiki_exposure.csv")
            rerun=rows(z,"full_rerun_summary.csv")
        correction=rows(h,"candidate_pool_correction_matrix.csv")
        source=json.loads(h.read("candidate_pool_source_evidence.json"))
        require(source["native_retriever_sha256"]==p["native_retriever"] and source["source_hash_present_in_generation_manifest"],"Evaluated source")
        require(source["original_resource_ledger_sha256"]==p["resource_ledger"],"Resource identity")
    sources=("PopQA","EntityQuestions")
    d["funnel"]={}
    d["prompt_by_answer"]={}
    for s in sources:
        d["funnel"][s]={}
        for arm in ("full","native_only"):
            rs={r["stage"]:r for r in f if r["source"]==s and r["arm"]==arm}
            require(set(rs)==set(d["stages"]),"Funnel stages")
            d["funnel"][s][arm]=[[int(rs[t]["positive"]),int(rs[t]["valid"])] for t in d["stages"]]
        by={r["answer_group"]:r for r in cross["groups"] if r["source"]==s}
        d["prompt_by_answer"][s]=[[by[g]["stage_categories"]["prompt"].get(k,0) for k in d["categories"]] for g in d["categories"]]
    zb={(r["full_zone"],r["native_zone"]):int(r["pairs"]) for r in zones if r["source"]=="all" and r["outcome_group"]=="all"}
    d["zone_full_by_native"]=[[zb.get((a,b),0) for b in d["zones"]] for a in d["zones"]]
    d["exclusive"]={}
    for s in ("all",)+sources:
        gs=d["categories"] if s=="all" else d["categories"][:2]
        by={r["answer_group"]:r for r in exclusive if r["source"]==s}
        d["exclusive"][s]={g:[int(by[g][k]) for k in d["exclusive_columns"]] for g in ["all"]+gs}
    rr=next(r for r in rerun if r["source"]=="all")
    d["rerun"]={k:int(v) for k,v in rr.items() if k!="source"}
    bad=[r for r in correction if r["affected"]=="1"]
    full=[r for r in correction if r["arm"]=="full"]
    native=[r for r in correction if r["arm"]=="native_only"]
    require(len(full)==len(native)==1200 and len(bad)==9,"Correction coverage")
    # Sorted stale values by replicate, in descending order; all three sets agree.
    sv=[sorted((int(r["original_candidate_pool"]) for r in bad if r["replicate"]==rep),reverse=True) for rep in ("R1","R2","R3")]
    require(sv[0]==sv[1]==sv[2],"Stale values")
    d["pool"]={"n_per_arm":len(full),"affected_observations":len(bad),"affected_questions":len({r["qid"] for r in bad}),
      "stale_values_per_replicate":sv[0],"full_original_sum":sum(int(r["original_candidate_pool"]) for r in full),
      "native_original_sum":sum(int(r["original_candidate_pool"]) for r in native),
      "affected_observed_reranker_pairs":sum(int(r["observed_reranker_pairs"]) for r in bad),
      "affected_emitted_windows":sum(int(r["observed_archive_windows"]) for r in bad)}
    d["raw_rescore"]=[{"study":r["study"],"records":r["records_verified"],"checks":r["deterministic_values_checked"],
      "record_set":r["record_set_sha256"],"manifest":r["manifest_sha256"],"matrix":r["matrix_sha256"],
      "scorer":r["normalizer_source_sha256"],"mismatch_counts":r["mismatch_counts"]} for r in sorted(audit,key=lambda r:r["study"])]
    if d != expected:
        # Report only aggregate field names and values, never private input rows.
        for k in sorted(set(d) | set(expected)):
            if d.get(k) != expected.get(k):
                print("Aggregate mismatch:", k)
                print("  regenerated:", json.dumps(d.get(k), sort_keys=True))
                print("  published:  ", json.dumps(expected.get(k), sort_keys=True))
        raise ValueError("Export differs from public aggregate snapshot")
    if args.output:
        with args.output.open("x",encoding="utf-8") as f:
            json.dump(d,f,indent=2,sort_keys=True); f.write("\n")
    print("PASS: authorized handoff regenerates all public diagnostic counts; no private rows exported.")

if __name__=="__main__":
    main()
