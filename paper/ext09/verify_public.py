#!/usr/bin/env python3
"""EXT09 public aggregate consistency checks; optional authorized report comparison."""
import argparse
import hashlib
import json
import math
from pathlib import Path

HERE=Path(__file__).resolve().parent
def require(ok,msg):
    if not ok: raise ValueError(msg)
def load(path):return json.loads(path.read_text(encoding="utf-8"))
def close(x,y,tol=1e-10):return abs(x-y)<=tol
def sign(h,l):
    n=h+l
    return min(1.0,2*sum(math.comb(n,i) for i in range(min(h,l)+1))/2**n) if n else 1.0
def check_pair(v,n,a,b):
    h,l,t=v[:3]
    require(all(type(x)==int and x>=0 for x in (h,l,t)) and h+l+t==n,"pair coverage")
    require(h-l==a-b and 0<=a-h==b-l<=t,"paired marginal compatibility")
    return 100*(h-l)/n,sign(h,l)
def margins(rows,cols):
    for i in cols:require(rows[0][i]+rows[1][i]==rows[2][i],"source margins")
def verify(d):
    require(d["denominators"]==[200,200,400],"denominators")
    require(set(d["arm_order"])==set(d["arms"]) and len(d["arm_order"])==5,"arm order")
    for a,rs in d["arms"].items():
        margins(rs,range(3))
        for j in (3,4,6,7,8,9):
            require(close((rs[0][j]+rs[1][j])/2,rs[2][j],.00011),"weighted mean "+a)
        for i,n in enumerate(d["denominators"]):
            x=rs[i]
            require(0<=x[2]<=x[1]<=n and 0<=x[0]<=n and sum(x[10])==n,"arm totals")
            require(x[2]<=x[10][0]+x[10][1],"prompt subset")
            if a=="closed_book":require(x[1]==x[2]==x[6]==x[7]==x[8]==x[9]==0 and x[10][3]==n,"closed book")
        for j in range(4):require(rs[0][10][j]+rs[1][10][j]==rs[2][10][j],"zone margins")
        print(a,"containment/F1",100*rs[2][0]/400,rs[2][3])
    for contrast,ms in d["contrasts"].items():
        a,b=contrast.split("_minus_")
        for metric,rs in ms.items():
            j=("containment","selected_alias","prompt_alias").index(metric)
            margins(rs,range(3))
            for i,n in enumerate(d["denominators"]):
                diff,p=check_pair(rs[i],n,d["arms"][a][i][j],d["arms"][b][i][j])
                require(-100<=rs[i][3]<=rs[i][4]<=100,"range domain")
                if i==2:print(contrast,metric,"difference pp",diff,"archived range",rs[i][3:],"sign p",p)
    for pop,ms in d["dense"].items():
        for m,rs in ms.items():
            margins(rs,range(5))
            for i,n in enumerate(d["denominators"]):
                require(rs[i]==sorted(rs[i]) and all(type(x)==int and 0<=x<=n for x in rs[i]),"dense rank counts")
        for contrast,rs in d["dense_pairs"][pop].items():
            a,b=contrast.split("_minus_");margins(rs,range(3))
            for i,n in enumerate(d["denominators"]):
                diff,p=check_pair(rs[i],n,ms[a][i][-1],ms[b][i][-1])
                require(0<=rs[i][3]<=1,"overlap domain")
                if i==2:print(pop,contrast,"alias@15 difference pp",diff,"sign p",p,"top15 overlap",rs[i][3])
    z=d["pooling_build"]
    require(z["passages"]==2028337 and z["shards"]==math.ceil(z["passages"]/2048),"embedding coverage")
    for m,x in z["indexes"].items():require(x["n"]==z["passages"] and x["trees"]==50 and x["n_jobs"]==1 and x["seed"]==20261203,"matched index")
    for m,x in d["eligibility_summary"].items():require(x["selected"]==200 and x["examined_until_quota"]==200+sum(x["rejected_until_quota"].values()),"selection count")
    # Storage arithmetic, evaluated common components from the prior inventory.
    native=65295369568+1107409472+23854895
    for m,x in z["indexes"].items():
        aux=x["bytes"]+3538796544+133804886
        print(m,"native, hybrid, additional GiB",*[round(v/2**30,6) for v in (native,native+aux,aux)])
    print("PASS: public exact counts, marginal checks and sign tests. Archived ranges/rounded continuous summaries are not independently reconstructed.")
def compare(d,path):
    raw=path.read_bytes()
    require(hashlib.sha256(raw).hexdigest()==d["report_sha256"],"original report hash")
    r=json.loads(raw)
    require(r["verified"]==r["scheduled"]==2000 and r["frozen_sha256"]==d["frozen_sha256"],"report scope")
    for a,rs in d["arms"].items():
        for i,s in enumerate(d["sources"]):
            n=d["denominators"][i];v=r["arms"][a][s];x=rs[i]
            for j,k in enumerate(("containment","selected_alias","prompt_alias")):
                require(v[k]["n"]==n and close(v[k]["mean"]*n,x[j]),"binary report "+a+s+k)
            for j,k,stat,scale in ((3,"f1","mean",100),(4,"wall_s","mean",1),(5,"wall_s","median",1),(6,"search_s","mean",1),(7,"rr_pairs","mean",1),(8,"native_fulltext_calls","mean",1),(9,"native_title_calls","mean",1)):
                require(v[k]["n"]==n and close(v[k][stat]*scale,x[j],.000050001),"rounded report "+a+s+k+stat)
            require([v["zones"].get(k,0) for k in ("grounded","tentative","unverified","direct")]==x[10],"zone report")
    for c,ms in d["contrasts"].items():
        for k,rs in ms.items():
            for i,s in enumerate(d["sources"]):
                x=rs[i];v=r["contrasts"][c][k][s]
                require([v[j] for j in ("higher","lower","tied")]==x[:3],f"contrast counts {c}/{k}/{s}")
                require(all(close(100*a,b) for a,b in zip(v["empirical_range"],x[3:])),f"archived range {c}/{k}/{s}: report={[100*a for a in v['empirical_range']]} snapshot={x[3:]}")
                require(close(v["exact_sign_p_unadjusted"],sign(*x[:2])),f"sign p {c}/{k}/{s}")
    for pop,ms in d["dense"].items():
        for m,rs in ms.items():
            for i,s in enumerate(d["sources"]):
                v=r["dense"][pop][s][m]
                require(all(close(v[f"alias_at_{k}"]*d["denominators"][i],x) for k,x in zip(d["dense_k"],rs[i])),f"dense report {pop}/{m}/{s}")
        for c,rs in d["dense_pairs"][pop].items():
            for i,s in enumerate(d["sources"]):
                v=r["dense"][pop][s][c];x=rs[i]
                require([v[k] for k in ("higher","lower","tied")]==x[:3] and close(v["mean_top15_overlap"],x[3]),f"dense paired report {pop}/{c}/{s}")
    require(r["pooling_build"]==d["pooling_build"],"pooling report")
    for s,v in d["eligibility_summary"].items():
        require(all(r["eligibility_summary"][s][k]==x for k,x in v.items()),"eligibility report")
    print("PASS: public snapshot matches hash-pinned original report (selected fields; rounded continuous values).")
if __name__=="__main__":
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--report",type=Path)
    args=ap.parse_args();d=load(HERE/"public_counts.json");verify(d)
    if args.report:compare(d,args.report)
