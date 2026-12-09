#!/usr/bin/env python3
"""Check the compact post-outcome EXT09 archival supplement."""
import argparse, hashlib, json, math, zipfile
from pathlib import Path
HERE=Path(__file__).resolve().parent
def require(ok,msg):
    if not ok: raise ValueError(msg)
def sha(b): return hashlib.sha256(b).hexdigest()
def read(p): return json.loads(p.read_text(encoding="utf-8"))
def verify(d):
    original=read(HERE.parent/"ext09/public_counts.json")
    p=d["provenance"]
    require(p["executed_commit"]==original["executed_commit"] and p["original_report_sha256"]==original["report_sha256"] and p["original_freeze_sha256"]==original["frozen_sha256"],"original study identity")
    require(d["integrity"]==dict(records_verified=2000,answer_bodies_rescored=2000,containment_and_f1_scores=4000,new_model_calls=0,new_retrieval_calls=0,new_judge_calls=0),"audit scope")
    for pop,r in d["ann_recall_at15"].items():
        n=r["questions"]
        require(n==400,"dense denominator")
        for m in ("mean","cls"):
            hits=r[m+"_neighbor_hits"]
            require(type(hits)==int and 0<=hits<=15*n,"neighbor count")
            print(pop,m,"ANN recall@15 %",round(100*hits/(15*n),4))
    c=d["cluster"]
    require(c["draws"]==10000 and c["seed"]==20261208 and c["source_clusters"]=={"PopQA":15,"EntityQuestions":23},"cluster specification")
    require(set(c["containment"])==set(original["contrasts"]),"contrast coverage")
    for key,r in c["containment"].items():
        a,b=key.split("_minus_")
        point=100*(original["arms"][a][2][0]-original["arms"][b][2][0])/400
        require(math.isclose(point,r[0],abs_tol=1e-10),"paired point "+key)
        require(-100<=r[1]<=r[2]<=100 and -100<=r[3]<=r[4]<=100,"range domain "+key)
        print(key,"point / cluster range / leave-one-cluster-out (pp)",r)
    print("PASS: compact archival arithmetic and consistency; archived ranges not independently reconstructed.")
def compare(d,path):
    raw=path.read_bytes()
    p=d["provenance"]
    require(len(raw)==p["paper_handoff"]["bytes"] and sha(raw)==p["paper_handoff"]["sha256"],"handoff ZIP identity")
    with zipfile.ZipFile(path) as z:
        expected={"FINAL_RESULTS.json","ARCHIVAL_RESULTS.json","README_FOR_PAPER_CHAT.txt","PACKAGE_MANIFEST.json"}
        require(len(z.namelist())==len(expected) and set(z.namelist())==expected,"ZIP coverage")
        m=json.loads(z.read("PACKAGE_MANIFEST.json"))
        require(set(m)==expected-{"PACKAGE_MANIFEST.json"},"manifest coverage")
        for name,v in m.items():
            b=z.read(name)
            require(len(b)==v["bytes"] and sha(b)==v["sha256"],"member identity "+name)
        require(sha(z.read("FINAL_RESULTS.json"))==p["original_report_sha256"],"original report identity")
        r=json.loads(z.read("ARCHIVAL_RESULTS.json"))
    require(r["artifact"]==d["analysis"],"archival identity")
    require(all(r["integrity"][k]==v for k,v in d["integrity"].items()),"audit scope")
    require(r["integrity"]["original_report_sha256"]==p["original_report_sha256"] and r["integrity"]["original_freeze_sha256"]==p["original_freeze_sha256"] and r["integrity"]["executed_commit"]==p["executed_commit"],"archive provenance")
    for pop,v in d["ann_recall_at15"].items():
        a=r["ann_recall"][pop]["all"]
        require(a["n"]==v["questions"],"dense population "+pop)
        for m in ("mean","cls"):
            t=a[m]["recall"]["15"]
            require(t["total_neighbor_hits"]==v[m+"_neighbor_hits"] and t["total_exact_neighbors"]==15*v["questions"],"ANN recall "+pop+"/"+m)
            require(math.isclose(t["mean_recall"],t["total_neighbor_hits"]/t["total_exact_neighbors"],abs_tol=1e-12),"ANN ratio")
    c=r["cluster_sensitivity"]
    require(c["draws"]==d["cluster"]["draws"] and c["seed"]==d["cluster"]["seed"],"resampling specification")
    require({k:len(v) for k,v in c["cluster_allocations"].items()}==d["cluster"]["source_clusters"],"cluster counts")
    for k,v in d["cluster"]["containment"].items():
        a=c["contrasts"][k]["containment"]
        actual=[a["original_difference"],*a["cluster_resampling_range"],a["leave_one_cluster_out_min"]["difference"],a["leave_one_cluster_out_max"]["difference"]]
        require(all(abs(100*x-y)<=0.000050001 for x,y in zip(actual,v)),"archived rounded cluster range "+k)
    print("PASS: hash-pinned handoff ZIP, all member identities, headline recall counts and rounded cluster values match.")
if __name__=="__main__":
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--handoff",type=Path)
    args=ap.parse_args()
    d=read(HERE/"counts.json")
    verify(d)
    if args.handoff:compare(d,args.handoff)
