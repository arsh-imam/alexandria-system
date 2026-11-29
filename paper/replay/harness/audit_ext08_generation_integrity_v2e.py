#!/usr/bin/env python3
"""Post-generation integrity audit for EXT08 V2E; computes no correctness outcomes."""
from __future__ import annotations
import argparse,collections,hashlib,json,re
from pathlib import Path
HERE=Path(__file__).resolve().parent
PROTOCOL="EXT08-NATIVE-ONLY-DEPLOYMENT-V1";REPS=("R1","R2","R3");ARMS=("full","native_only")
def sha(p):
    h=hashlib.sha256()
    with open(p,"rb") as f:
        for b in iter(lambda:f.read(1<<20),b""):h.update(b)
    return h.hexdigest()
def jj(p):return json.load(open(p,encoding="utf-8"))
def jl(p):return [json.loads(x) for x in open(p,encoding="utf-8") if x.strip()]
def rp(d,i,q):return d/("%04d_%s.json"%(i,re.sub(r"[^A-Za-z0-9_.-]+","_",str(q))))
def main():
    ap=argparse.ArgumentParser();ap.add_argument("--manifest",default=str(HERE/"EXT08_GENERATION_MANIFEST_AUTHORIZED_V2E.json"));ap.add_argument("--run-root",default=str(HERE/"ext08_native_comparison_runs_v2b"));a=ap.parse_args();m=jj(a.manifest)
    if m["file_hashes"]["audit_ext08_generation_integrity_v2e.py"]!=sha(__file__):raise RuntimeError("auditor hash")
    core=jl(HERE/"ext_unused_validation_preflight/EXT07_UNUSED_400.jsonl");fails=[];records=[];seed_by=collections.defaultdict(dict);helper_hist=collections.Counter();search_hist=collections.Counter()
    for rep in REPS:
      for arm in ARMS:
        d=Path(a.run_root)/PROTOCOL/rep/arm/"records";comp=Path(a.run_root)/PROTOCOL/rep/arm/"ARM_COMPLETE.json"
        if not comp.is_file():fails.append(f"missing ARM_COMPLETE {rep}/{arm}")
        for i,row in enumerate(core):
            p=rp(d,i,row["qid"])
            if not p.is_file():fails.append("missing "+str(p));continue
            z=jj(p);records.append(z)
            if z.get("status")!="complete" or z.get("protocol_id")!=PROTOCOL or z.get("manifest_index")!=i or str(z.get("qid"))!=str(row["qid"]):fails.append("identity "+str(p))
            tr=(z.get("seed") or {}).get("trace") or [];final=[x for x in tr if x.get("role")=="final_answer"]
            if len(final)!=1 or not final[0].get("completed"):fails.append("final seed trace "+str(p))
            else:seed_by[(str(row["qid"]),rep)][arm]=final[0].get("requested_seed")
            ca=z.get("completion_accounting") or {};helper_hist[int(ca.get("helper_calls",-1))]+=1
            obs=z.get("retrieval_observer") or {};search_hist[len(obs.get("search_calls") or [])]+=1
            if arm=="native_only":
                if obs.get("fast_generators"):fails.append("native fast generator emission "+str(p))
                for sc in obs.get("search_calls") or []:
                    for rr in sc.get("results") or []:
                        if not str(rr.get("origin","")).startswith(("deep","anchor")):fails.append("native non-native origin "+str(p))
        if arm=="native_only" and comp.is_file():
            iso=jj(comp).get("dependency_isolation") or {}
            for key in ("pre_import","post_load","post_answers"):
                if (iso.get(key) or {}).get("pass") is not True:fails.append(f"namespace isolation {rep}/{key}")
                if (iso.get(key) or {}).get("forbidden_fd_map_hits"):fails.append(f"forbidden fd/map {rep}/{key}")
    host=HERE/"EXT08_V2B_HOST_ISOLATION_CHECKS.jsonl";hrows=jl(host) if host.is_file() else []
    if len(hrows)!=6:fails.append(f"host isolation check rows {len(hrows)} != 6")
    ta=(m.get("technical_amendments") or {}).get("post_arm_complete_teardown_06") or {}
    allowed_key=(ta.get("replicate"),ta.get("arm"))
    evidence_file=ta.get("evidence_file");evidence_sha=ta.get("evidence_sha256")
    evidence_ok=False
    if evidence_file and evidence_sha and (HERE/evidence_file).is_file():
        evidence_ok=sha(HERE/evidence_file)==evidence_sha
    if not evidence_ok:fails.append("technical amendment 06 evidence identity")
    allowed_nonzero=0
    for x in hrows:
        if not x.get("host_auxiliary_intact_before") or not x.get("host_auxiliary_intact_after"):
            fails.append(f"host auxiliary integrity {x.get('replicate')}/{x.get('arm')}")
        if x.get("returncode")!=0:
            key=(x.get("replicate"),x.get("arm"))
            comp=Path(a.run_root)/PROTOCOL/str(x.get("replicate"))/str(x.get("arm"))/"ARM_COMPLETE.json"
            if (key==allowed_key and x.get("returncode")==ta.get("original_returncode")
                and evidence_ok and comp.is_file() and jj(comp).get("records")==400):
                allowed_nonzero+=1
            else:
                fails.append(f"cell return code {x.get('replicate')}/{x.get('arm')}")
    if allowed_nonzero!=1:fails.append(f"documented post-completion teardown rows {allowed_nonzero} != 1")
    if len(records)!=2400:fails.append(f"canonical count {len(records)}")
    cross=0
    for k,d in seed_by.items():
        if set(d)!=set(ARMS) or d["full"]!=d["native_only"]:cross+=1
    if cross:fails.append(f"cross-arm seed mismatches {cross}")
    out={"protocol_id":PROTOCOL,"implementation_revision":"2B","pass":not fails,"failures":fails,"canonical_records":len(records),"cross_arm_seed_mismatches":cross,"helper_call_histogram":dict(helper_hist),"search_call_count_histogram":dict(search_hist),"host_isolation_check_rows":len(hrows),"documented_postcomplete_teardown_rows":allowed_nonzero,"correctness_metrics_read_or_computed":False,"judge_labels_read":False}
    p=HERE/"EXT08_GENERATION_INTEGRITY_AUDIT_V2E.json"
    if p.exists():raise RuntimeError("refusing overwrite "+str(p))
    p.write_text(json.dumps(out,indent=2,sort_keys=True)+"\n",encoding="utf-8")
    print("EXT08 V2E GENERATION INTEGRITY AUDIT","PASS" if not fails else "FAIL");print("canonical records:",len(records));print("cross-arm seed mismatches:",cross);print("host isolation rows:",len(hrows));print("documented post-completion teardown rows:",allowed_nonzero);print("failures:",len(fails))
    raise SystemExit(0 if not fails else 2)
if __name__=="__main__":main()
