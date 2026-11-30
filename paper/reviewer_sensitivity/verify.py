#!/usr/bin/env python3
"""Post-outcome reviewer sensitivity checks. No models or new experiments."""
import argparse
from collections import Counter, defaultdict
import hashlib
import json
import math
from pathlib import Path
import sqlite3
import statistics as S

HERE = Path(__file__).resolve().parent
PAPER = HERE.parent
SCOPES = ("all", "PopQA", "EntityQuestions")
REPS = ("R1", "R2", "R3")

def check(ok, msg):
    if not ok:
        raise ValueError(msg)

def read(path):
    return json.loads(path.read_text(encoding="utf-8"))

def close(a, b):
    return math.isclose(a, b, rel_tol=1e-10, abs_tol=1e-10)

def hist(values):
    c = Counter(values)
    return [c[k] for k in range(-3, 4)]

def units(x):
    k = round(3*x)
    check(-3 <= k <= 3 and close(3*x, k), "containment vector")
    return k

def sign_tests(h):
    pos, neg = sum(h[4:]), sum(h[:3])
    n = pos+neg
    sign = min(1, 2*sum(math.comb(n,i) for i in range(min(pos,neg)+1))/2**n)
    dist = Counter({0: 1})
    for k,count in zip(range(-3,4),h):
        if k == 0:
            continue
        for _ in range(count):
            nxt = Counter()
            for x,v in dist.items():
                nxt[x+k] += v
                nxt[x-k] += v
            dist = nxt
    observed = abs(sum(k*v for k,v in zip(range(-3,4),h)))
    flip = sum(v for x,v in dist.items() if abs(x)>=observed)/2**n
    return sign, flip

def iid_quantiles(h):
    # Exact empirical resampling distribution via convolution (floating
    # point probabilities). Draw n whole question vectors with replacement,
    # disregarding strata; preserve the three-replicate cluster.
    n = sum(h)
    mass = [1.0]
    weights = [(i,c/n) for i,c in enumerate(h) if c]
    for _ in range(n):
        nxt = [0.0]*(len(mass)+6)
        for j,p in enumerate(mass):
            if p:
                for i,w in weights:
                    nxt[j+i] += p*w
        mass = nxt
    check(close(sum(mass),1),"bootstrap probability mass")
    result=[]
    acc=0.0
    for j,p in enumerate(mass):
        acc+=p
        if len(result)==0 and acc>=.025:
            result.append(j-3*n)
        if len(result)==1 and acc>=.975:
            result.append(j-3*n)
            break
    return result

def public(d):
    dep=read(PAPER/"data/deployment.json")
    abl=read(PAPER/"data/ablation.json")
    print("Exploratory question-level containment sensitivity:")
    for scope in SCOPES:
        h=hist(units(v[0]) for g in dep["groups"]
               if scope=="all" or g["source"]==scope for v in g["effects"]["native-only"])
        expected=d["statistical"][scope]
        check(h==expected["hist"],"question histogram")
        s,f=sign_tests(h)
        check(close(s,expected["sign"]) and close(f,expected["flip"]),"sign tests")
        q=iid_quantiles(h)
        check(q==expected["unstratified_quantiles"],"unstratified quantiles")
        n=sum(h)
        print(scope,n,"higher/lower/tied",sum(h[4:]),sum(h[:3]),h[3],
              f"sign p={s:.6f}, sign-flip p={f:.6f},",
              "unstratified range (pp)",*[round(100*x/(3*n),4) for x in q])
    def means(data,scope,arm):
        rows=[r for r in data["arm_totals"] if r[1]==arm and (scope=="all" or r[0]==scope)]
        n=sum(r[3] for r in rows)
        check(n==(1200 if scope=="all" else 600),"arm denominator")
        return [100*sum(r[i] for r in rows)/n for i in range(4,8)]
    print("Cross-protocol differences (not seed-matched or factorial):")
    for name,table in d["cross_protocol"]["comparisons"].items():
        a,b=("native-only","base-query") if name.startswith("native") else ("hybrid","hybrid")
        for scope in SCOPES:
            r=table[scope]
            h=r["hist"]
            n=400 if scope=="all" else 200
            check(sum(h)==n and all(type(x)==int and x>=0 for x in h),"cross-protocol histogram")
            check(close(100*sum(k*x for k,x in zip(range(-3,4),h))/(3*n),r["points"][0]),"cross-protocol net")
            got=[x-y for x,y in zip(means(dep,scope,a),means(abl,scope,b))]
            check(all(close(x,y) for x,y in zip(got,r["points"])),"cross-protocol public totals")
            print(name,scope,"higher/lower/tied",sum(h[4:]),sum(h[:3]),h[3],
                  "points",*[round(x,4) for x in got])
        check(all(x+y==z for x,y,z in zip(table["PopQA"]["hist"],table["EntityQuestions"]["hist"],table["all"]["hist"])),"cross-protocol source margins")
    s=d["storage"]; n=sum(v[0] for v in s["sources"].values())
    payload=sum(sum(v[1:]) for v in s["sources"].values())
    check(n==2028337 and payload==1927403902,"logical payload totals")
    for source,v in s["sources"].items():
        print(source,v[0],"logical bytes",sum(v[1:]),f"{100*sum(v[1:])/payload:.4f}%")
    aux=s["annoy_bytes"]+s["sqlite_bytes"]+s["embedding_bytes"]
    check(s["native_bytes"]+aux==74674155865,"file totals")
    proxy=(s["annoy_bytes"]+s["sqlite_bytes"])*s["sources"]["wikipedia"][0]/n+s["embedding_bytes"]
    print(f"Measured native / full GiB: {s['native_bytes']/2**30:.6f} / {(s['native_bytes']+aux)/2**30:.6f}")
    print(f"Illustrative passage-proportional scenario (not a measured rebuild): {(s['native_bytes']+proxy)/2**30:.6f} GiB")
    t=d["timing"]
    check(t["tail"][0]+t["remaining"][0]==1200,"tail counts")
    check(all(len(v)==5 and all(-1<=x<=1 for x in v[1:]) for v in t["scopes"].values()),"correlation ranges")
    device=read(PAPER/"data/device.json")
    wall=sorted(v for values in device["delay_s"].values() for v in values)
    check(len(wall)==1200 and close(quantile(wall,.95),t["p95"]),"public paired delay p95")
    print("Archived timing summary (requires original ledger to reproduce correlations):", t["scopes"])
    print("PASS: public sensitivity calculations and archived aggregate consistency.")

def quantile(v,p):
    v=sorted(v)
    i=(len(v)-1)*p
    lo,hi=math.floor(i),math.ceil(i)
    return v[lo]+(v[hi]-v[lo])*(i-lo)

def ranks(v):
    order=sorted(range(len(v)),key=v.__getitem__)
    out=[0.0]*len(v)
    i=0
    while i<len(v):
        j=i+1
        while j<len(v) and v[order[j]]==v[order[i]]:
            j+=1
        for k in order[i:j]:
            out[k]=(i+j+1)/2
        i=j
    return out

def archived(d,root):
    def jl(path,key):
        b=(root/path).read_bytes()
        check(hashlib.sha256(b).hexdigest()==d["provenance"][key],"archived input hash: "+key)
        return [json.loads(x) for x in b.splitlines() if x.strip()]
    directory="ext08_analysis/EXT08-NATIVE-ONLY-ANALYSIS-V1/"
    rr=jl(directory+"EXT08_RESOURCE_LEDGER.jsonl","resource_ledger")
    q=jl("ext_unused_validation_preflight/EXT07_UNUSED_400.jsonl","manifest")
    qb={r["qid"]:r["source"] for r in q}
    check(len(q)==len(qb)==400 and Counter(qb.values())=={"PopQA":200,"EntityQuestions":200},"population")
    rb={(r["qid"],r["replicate"],r["arm"]):r for r in rr}
    check(len(rr)==len(rb)==2400 and set(rb)=={(q,r,a) for q in qb for r in REPS for a in ("full","native_only")},"resource coverage")
    byq=defaultdict(list)
    pairs=[]
    for qid in qb:
        for rep in REPS:
            a,b=(rb[qid,rep,arm] for arm in ("full","native_only"))
            v=[a[k]-b[k] for k in ("process_majflt_delta","engine_search_s","wall_s")]
            byq[qid].append(v)
            pairs.append((rep,v))
    def assoc(v):
        x,y,z=zip(*v)
        return [len(v),S.correlation(x,y),S.correlation(ranks(x),ranks(y)),
                S.correlation(x,z),S.correlation(ranks(x),ranks(z))]
    for scope in ("all",)+REPS+("question_means",):
        v=([list(map(S.mean,zip(*vv))) for vv in byq.values()] if scope=="question_means"
           else [x for rep,x in pairs if scope=="all" or rep==scope])
        check(all(close(a,b) for a,b in zip(assoc(v),d["timing"]["scopes"][scope])),"archived correlation "+scope)
    threshold=quantile([x[2] for _,x in pairs],.95)
    check(close(threshold,d["timing"]["p95"]),"tail threshold")
    for name,condition in (("tail",lambda x:x[2]>=threshold),("remaining",lambda x:x[2]<threshold)):
        v=[x for _,x in pairs if condition(x)]
        check(all(close(a,b) for a,b in zip([len(v)]+list(map(S.median,zip(*v))),d["timing"][name])),"tail medians")
    m07=jl("draft10_support/EXT07_SLIM_OUTCOME_MATRIX.jsonl","ext07_matrix")
    m08=jl(directory+"EXT08_OUTCOME_LEDGER.jsonl","ext08_ledger")
    a={}; b={}
    for row in m07:
        for rep in REPS:
            for arm in ("full","archive_off","mq_off"):
                key=(row["qid"],rep,arm)
                check(key not in a,"duplicate EXT07")
                c=row["cells"][rep][arm]
                a[key]=c.get("values") or c
    for row in m08:
        key=(row["qid"],row["replicate"],row["arm"])
        check(key not in b,"duplicate EXT08")
        b[key]=row["values"]
    check(set(a)=={(q,r,t) for q in qb for r in REPS for t in ("full","archive_off","mq_off")},"EXT07 coverage")
    check(set(b)==set(rb),"EXT08 coverage")
    for name,table in d["cross_protocol"]["comparisons"].items():
        arm8,arm7=("native_only","mq_off") if name.startswith("native") else ("full","full")
        for scope in SCOPES:
            qs=[q for q,s in qb.items() if scope=="all" or s==scope]
            v=[[S.mean(float(b[q,r,arm8][m])-float(a[q,r,arm7][m]) for r in REPS)
                for m in d["cross_protocol"]["metrics"]] for q in qs]
            check(hist(units(x[0]) for x in v)==table[scope]["hist"],"cross-protocol paired histogram")
            check(all(close(100*x,y) for x,y in zip(map(S.mean,zip(*v)),table[scope]["points"])),"cross-protocol paired points")
    print("PASS: authorized frozen ledger/matrix reconstruction of timing and cross-protocol summaries.")

def storage(d,path):
    s=d["storage"]
    check(path.is_file() and path.stat().st_size==s["sqlite_bytes"],"database file size")
    wal=Path(str(path)+"-wal")
    check(not wal.exists() or wal.stat().st_size==0,"nonempty WAL")
    with sqlite3.connect(path.resolve().as_uri()+"?mode=ro&immutable=1",uri=True) as conn:
        conn.execute("PRAGMA query_only=ON")
        check(conn.execute("PRAGMA encoding").fetchone()[0]==s["encoding"],"encoding")
        rows=conn.execute("""SELECT source, COUNT(*),
          SUM(COALESCE(LENGTH(CAST(title AS BLOB)),0)),
          SUM(COALESCE(LENGTH(CAST(text AS BLOB)),0)),
          SUM(COALESCE(LENGTH(CAST(source AS BLOB)),0))
          FROM passages GROUP BY source""").fetchall()
    check({r[0]:list(r[1:]) for r in rows}==s["sources"],"logical source payload")
    print("PASS: read-only logical payload check (size/count identity, not whole-file hash).")

def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--archive-root",type=Path)
    ap.add_argument("--db",type=Path)
    args=ap.parse_args()
    d=read(HERE/"counts.json")
    public(d)
    if args.archive_root: archived(d,args.archive_root)
    if args.db: storage(d,args.db)

if __name__=="__main__": main()
