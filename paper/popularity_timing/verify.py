#!/usr/bin/env python3
"""Public checks and authorized comparison of post-outcome popularity/timing summaries."""
import argparse
import hashlib
import json
import math
from pathlib import Path

HERE=Path(__file__).resolve().parent
PAPER=HERE.parent
ARMS07=("full","archive_off","mq_off")
ARMS08=("full","native_only")
ZONES=("grounded","tentative","unverified")

def read(p): return json.loads(p.read_text(encoding="utf-8"))
def check(ok,msg):
    if not ok: raise ValueError(msg)
def close(a,b): return math.isclose(a,b,rel_tol=1e-10,abs_tol=1e-10)
def equal(a,b,label):
    if isinstance(a,dict):
        check(isinstance(b,dict) and set(a)==set(b),label+" keys")
        for k in a: equal(a[k],b[k],label+"/"+k)
    elif isinstance(a,list):
        check(isinstance(b,list) and len(a)==len(b),label+" length")
        for i,(x,y) in enumerate(zip(a,b)): equal(x,y,label+"/"+str(i))
    elif isinstance(a,(float,int)):
        check(isinstance(b,(float,int)) and close(a,b),label)
    else: check(a==b,label)

def public(d):
    q=d["quartiles"]
    check(len(q)==4 and q[0]["bounds"][0]==109 and q[-1]["bounds"][-1]==1291432,"popularity boundaries")
    check(all(x["bounds"][1]<=y["bounds"][0] for x,y in zip(q,q[1:])),"rank order")
    for study,filename,arms,names in (
        ("EXT07","ablation",ARMS07,("hybrid","archive-off","base-query")),
        ("EXT08","deployment",ARMS08,("hybrid","native-only"))):
        data=read(PAPER/"data"/(filename+".json"))
        check(data["metrics"]==d["metrics"],"metric order")
        for source in ("PopQA","EntityQuestions"):
            for arm,name in zip(arms,names):
                rr=[r for r in data["arm_totals"] if r[0]==source and r[1]==name]
                n=sum(r[3] for r in rr)
                check(n==600,"arm denominator")
                v=[sum(r[i] for r in rr) for i in range(4,8)]
                print(study,source,arm,"containment/F1/J1/J2",*[f"{100*x/n:.4f}" for x in v])
                if source=="PopQA":
                    vals=[r[study][arm] for r in q]
                    for row in vals:
                        check(len(row)==4 and all(type(row[i])==int and 0<=row[i]<=150 for i in (0,2,3)) and 0<=row[1]<=1,"quartile endpoints")
                    equal([sum(x[0] for x in vals),150*sum(x[1] for x in vals),
                           sum(x[2] for x in vals),sum(x[3] for x in vals)],v,"quartile margins")
    diag=read(PAPER/"diagnostics/counts.json")
    for i,arm in enumerate(ARMS08):
        for key,index in (("selected08",2),("prompt08",3)):
            check(sum(r[key][i] for r in q)==diag["funnel"]["PopQA"][arm][index][0],"exposure margin")
    print("Quartile: Full-minus-archive-off, Full-minus-MQ-off, Full-minus-native-only, prompt difference, auxiliary Wikipedia prompt rate")
    for i,r in enumerate(q,1):
        f,a,m=(r["EXT07"][k][0] for k in ARMS07)
        h,n=(r["EXT08"][k][0] for k in ARMS08)
        check(all(0<=x<=150 for k in ("prompt07","prompt08","selected08") for x in r[k]),"exposure counts")
        check(0<=r["aux_wikipedia_prompt"]<=r["prompt08"][0],"aux exposure subset")
        print(i,r["bounds"],*[f"{100*x/150:+.2f}" for x in (f-a,f-m,h-n,r["prompt08"][0]-r["prompt08"][1],r["aux_wikipedia_prompt"])])
    t=d["timing"]
    for j,k in enumerate(t["fields"]):
        p,u,r=(t[s][j] for s in ("paired","upper_tail","remaining"))
        check(p[0]==1200 and u[0]==60 and r[0]==1140 and close(p[1],(u[0]*u[1]+r[0]*r[1])/p[0]),"tail mean "+k)
        if j<6:
            a,b=t["full"][j],t["native_only"][j]
            check(a[0]==b[0]==1200 and close(a[1]-b[1],p[1]),"paired mean "+k)
        print(k,"paired/tail/remaining medians",p[2],u[2],r[2])
    check(close(t["paired"][6][1],t["paired"][0][1]-t["paired"][1][1]-t["paired"][2][1]),"residual")
    for name,n in (("upper_tail_zones",60),("remaining_zones",1140)):
        check(sum(map(sum,t[name]))==n,"zone coverage")
    equal([[t["upper_tail_zones"][i][j]+t["remaining_zones"][i][j] for j in range(3)] for i in range(3)],diag["zone_full_by_native"],"zone margins")
    check(all(-1<=x<=1 for x in t["wall_correlations"].values()),"correlation domain")
    device=read(PAPER/"data/device.json")
    for arm,name in zip(ARMS08,("hybrid","native-only")):
        for i,k in ((0,"wall_s"),(1,"engine_search_s")):
            check(close(sum(r["totals"][k] for r in device["runs"] if r["arm"]==name)/1200,t[arm][i][1]),"device mean")
    for arm,ss in d["retrieval_stage_timings"].items():
        for k,(n,mean,median) in ss.items():
            check(n==(1200 if arm=="full" or k in ("archive_wrapper_sum","observer_search_wall") else 1191) and mean>=0 and median>=0,"stage coverage")
    check(d["single_stream_calls"]==2400 and d["stale_excluded"]==9,"stream/stale coverage")
    s=device["bytes"];wiki=51927559581
    native=s["native_archives"]+s["generator"]+s["reranker"]
    full=native+s["aux_embedder"]+s["aux_fast_index"]
    print("Storage GiB (fixed measured file arithmetic):",*[f"{x/2**30:.6f}" for x in (wiki,s["native_archives"]-wiki,s["generator"],s["reranker"],native,full)])
    print("Hypothetical removal of other registered archives (not evaluated):",*[f"{x/2**30:.6f}" for x in (native-s["native_archives"]+wiki,full-s["native_archives"]+wiki)])
    print("PASS: public margins, arithmetic and archived aggregate consistency; not original-record reconstruction.")

def compare_report(d,path):
    b=path.read_bytes()
    check(hashlib.sha256(b).hexdigest()==d["report_sha256"],"local report identity")
    r=json.loads(b)
    check(r["raw_record_set_sha256"]==d["inputs"]["record_set"],"raw record-set identity")
    check(r["ordinary_single_stream_calls"]==d["single_stream_calls"] and r["stale_stage_dictionaries_excluded"]==d["stale_excluded"],"raw audit coverage")
    for i,(p,q) in enumerate(zip(r["popularity_quartiles"],d["quartiles"]),1):
        check(p["quartile"]==i and p["questions"]==50,"quartile membership count")
        equal([p["min_popularity"],p["max_popularity"]],q["bounds"],"bounds")
        for study,arms in (("EXT07",ARMS07),("EXT08",ARMS08)):
            for arm in arms:
                v=p[study][arm]
                equal([150*v["containment"],v["f1"],150*v["J1"],150*v["J2"]],q[study][arm],"quartile outcome")
        for name,k in (("selected08","selected"),("prompt08","prompt")):
            equal([150*p["EXT08"][a][k] for a in ARMS08],q[name],name)
        equal(150*p["EXT08"]["full"]["aux_wikipedia_prompt"],q["aux_wikipedia_prompt"],"auxiliary Wikipedia prompt")
    check(len(r["popularity_quartiles"])==len(r["EXT07_prompt_quartiles"])==4,"quartile count")
    for i,(p,q) in enumerate(zip(r["EXT07_prompt_quartiles"],d["quartiles"]),1):
        check(p["quartile"]==i,"prompt quartile")
        equal([150*p[a] for a in ARMS07],q["prompt07"],"EXT07 prompt")
    t=d["timing"]
    for scope in ("full","native_only","paired","upper_tail","remaining"):
        equal([[r["timing"][scope][k][col] for col in t["columns"]] for k in t["fields"][:len(t[scope])]],t[scope],scope)
    equal(r["timing"]["wall_correlations"],t["wall_correlations"],"correlations")
    for scope in ("upper_tail","remaining"):
        z=r["timing"][scope]["zones"]
        equal([[z.get(a+"->"+b,0) for b in ZONES] for a in ZONES],t[scope+"_zones"],"zone cross-tab")
    for arm,ss in d["retrieval_stage_timings"].items():
        equal({k:[v[col] for col in t["columns"]] for k,v in r["retrieval_stage_timings"][arm].items()},ss,"retrieval stage")
    print("PASS: public snapshot matches hash-pinned original archival report (aggregate comparison).")

def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--report",type=Path,help="authorized original D1412_FINAL_DIAGNOSTICS_V1.json")
    args=ap.parse_args()
    d=read(HERE/"counts.json")
    public(d)
    if args.report: compare_report(d,args.report)

if __name__=="__main__": main()
