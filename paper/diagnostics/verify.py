#!/usr/bin/env python3
"""Recompute post-outcome diagnostic summaries from public aggregate counts."""
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
PAPER = HERE.parent

def check(ok, message):
    if not ok:
        raise ValueError(message)

def read(path):
    return json.loads(path.read_text(encoding="utf-8"))

def main():
    d = read(HERE / "counts.json")
    deployment = read(PAPER / "data/deployment.json")
    device = read(PAPER / "data/device.json")
    selected = read(PAPER / "passage_sources/selected_sources.json")
    sources = ("PopQA", "EntityQuestions")
    arms = ("full", "native_only")
    groups = ("full_only", "native_only", "both_positive", "both_negative")
    check(d["schema"] == 1 and tuple(d["categories"]) == groups, "schema")
    check(d["stages"] == ["emitted","filtered","selected","prompt","containment"], "stages")
    combined = [[0]*4 for _ in groups]
    print("Source | stage | Full positive/observed | native positive/observed | difference or missing-value bounds (pp)")
    for source in sources:
        a,b = (d["funnel"][source][arm] for arm in arms)
        tab = d["prompt_by_answer"][source]
        check(len(tab)==4 and all(len(row)==4 for row in tab), "cross-tab shape")
        check(all(type(x)==int and x>=0 for row in tab for x in row), "cross-tab counts")
        n = [sum(row) for row in tab]
        p = [sum(row[i] for row in tab) for i in range(4)]
        check(sum(n)==600, "paired denominator")
        check((n[0]+n[2],n[1]+n[2])==(a[4][0],b[4][0]), "answer margins")
        check((p[0]+p[2],p[1]+p[2])==(a[3][0],b[3][0]), "prompt margins")
        for i in range(4):
            for j in range(4):
                combined[i][j]+=tab[i][j]
        for arm,stage_rows in zip(arms,(a,b)):
            name = "hybrid" if arm=="full" else "native-only"
            totals=[r for r in deployment["arm_totals"] if r[0]==source and r[1]==name]
            check(sum(r[3] for r in totals)==600 and sum(r[4] for r in totals)==stage_rows[4][0], "public outcome join")
            check(len(stage_rows)==5 and all(type(x)==int and type(y)==int and 0<=x<=y<=600 for x,y in stage_rows),"stage counts")
            check(all(y==600 for x,y in stage_rows[2:]),"complete selected/prompt/answer coverage")
        for stage,(x,nx),(y,ny) in zip(d["stages"],a,b):
            lo=100*(x-y-(600-ny))/600
            hi=100*(x+600-nx-y)/600
            val=f"{lo:+.2f}" if nx==ny==600 else f"[{lo:+.2f}, {hi:+.2f}]"
            print(f"{source:16} {stage:12} {x}/{nx}  {y}/{ny}  {val}")
    for i,stage in enumerate(d["stages"][:2]):
        x,nx=[sum(d["funnel"][s]["full"][i][j] for s in sources) for j in range(2)]
        y,ny=[sum(d["funnel"][s]["native_only"][i][j] for s in sources) for j in range(2)]
        print(f"Overall {stage} assignment bounds: [{100*(x-y-1200+ny)/1200:+.2f}, {100*(x+1200-nx-y)/1200:+.2f}] pp")
    check([sum(row) for row in combined]==[device["containment_pairs"][k] for k in ("10","01","11","00")],"public paired outcomes")
    print("\nAnswer category | prompt Full-only / native-only / both / neither")
    for name,row in zip(groups,combined):
        print(name, sum(row), "/".join(map(str,row)))
    z=d["zone_full_by_native"]
    check(len(z)==3 and all(len(row)==3 and all(type(x)==int and x>=0 for x in row) for row in z),"zone table")
    check(sum(map(sum,z))==1200,"zone coverage")
    print("\nOperational zones: rows Full, columns native-only")
    for row in z: print(row)
    print("Same zone:",sum(z[i][i] for i in range(3)))
    for scope,rows in d["exclusive"].items():
        for group,(n,nonwiki,exclusive,other_negative) in rows.items():
            expected=1200 if scope=="all" else 600
            if group!="all":
                expected=sum((combined if scope=="all" else d["prompt_by_answer"][scope])[groups.index(group)])
            check(n==expected and 0<=other_negative<=exclusive<=nonwiki<=n,"exclusive coverage")
        print("Exclusive non-Wikipedia:",scope,rows["all"])
    for j in range(4):
        check(sum(d["exclusive"]["all"][g][j] for g in groups)==d["exclusive"]["all"]["all"][j],"exclusive group margins")
        for g in ("all","full_only","native_only"):
            check(sum(d["exclusive"][s][g][j] for s in sources)==d["exclusive"]["all"][g][j],"exclusive source margins")
    for scope in ("all",)+sources:
        tab=combined if scope=="all" else d["prompt_by_answer"][scope]
        for group,values in d["exclusive"][scope].items():
            allowed=sum(row[0] for row in tab) if group=="all" else tab[groups.index(group)][0]
            check(values[3]<=allowed,"exclusive exposure must be Full-only prompt exposure")
    totals={}
    for r in selected["slots"]:
        channel=("native" if r["retrieval_method"]=="native" else
                 "aux_wikipedia" if r["collection"]=="wikipedia" else "aux_other")
        k=(r["arm"],channel)
        totals[k]=totals.get(k,0)+r["count"]
    check(totals=={("full","native"):2385,("full","aux_wikipedia"):969,("full","aux_other"):246,("native_only","native"):3567},"collection total")
    print("Selected collection slots:",totals)
    p=d["pool"]
    stale=sum(p["stale_values_per_replicate"])*3
    n=p["n_per_arm"]
    check(n==1200 and p["affected_observations"]==9 and p["affected_questions"]==3 and stale==306,"correction coverage")
    check(p["affected_observed_reranker_pairs"]==p["affected_emitted_windows"]==0,"empty retrieval")
    native=p["native_original_sum"]-stale
    for name,total in (("hybrid",p["full_original_sum"]),("native-only",native)):
        check(total==sum(r["totals"]["reranker_pairs"] for r in device["runs"] if r["arm"]==name),"observed reranker total")
    print(f"Native candidate-pool mean: original {p['native_original_sum']/n:.6f}, reconstructed {native/n:.6f}, excluding affected {native/(n-9):.6f}")
    check(d["rerun"]["pairs"]==1200 and d["rerun"]["same_requested_seed"]==0 and all(v==1200 for k,v in d["rerun"].items() if k!="same_requested_seed"),"archived rerun summary")
    check(len(d["raw_rescore"])==3 and all(r["checks"]==2*r["records"] and not r["mismatch_counts"] for r in d["raw_rescore"]),"archived rescoring summary")
    check(sum(r["records"] for r in d["raw_rescore"])==9600,"rescoring coverage")
    print("Archived audit reports: 1,200 corresponding Full prompts; 9,600 answers / 19,200 scores checked.")
    print("PASS: public diagnostic aggregate consistency (not raw answer or prompt replay).")

if __name__=="__main__":
    main()
