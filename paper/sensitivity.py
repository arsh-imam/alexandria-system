#!/usr/bin/env python3
"""Reproduce post-outcome composition sensitivity (S12, Draft 14.9)."""
import json
from pathlib import Path

HERE=Path(__file__).resolve().parent
def read(p): return json.loads(p.read_text(encoding="utf-8"))
def check(ok,msg):
    if not ok: raise ValueError(msg)

def main():
    spec=read(HERE/"sensitivity.json")
    selected={}
    for study,expected in spec["weighted"].items():
        d=read(HERE/"data"/(study+".json"))
        check(d["metrics"]==["containment","f1","J1","J2"],"endpoint order")
        selected[study]={}
        for source,targets in expected.items():
            alloc=spec["allocation"][source]
            groups=[g for g in d["groups"] if g["source"]==source]
            def key(g):
                k=g["stratum"]
                if study=="deployment":
                    check(k.startswith(source+":"),"source prefix")
                    k=k[len(source)+1:]
                return k
            check(len(groups)==len(alloc) and {key(g) for g in groups}==set(alloc),"stratum join")
            N=sum(x[0] for x in alloc.values())
            check(N=={"PopQA":10418,"EntityQuestions":20678}[source] and sum(x[1] for x in alloc.values())==200,"population totals")
            selected[study][source]={}
            for comp,target in targets.items():
                total=[0.0]*4; weighted=[0.0]*4
                for g in groups:
                    Nh,nh=alloc[key(g)]
                    vec=g["effects"][comp]
                    check(0<nh<=Nh and len(vec)==nh and all(len(v)==4 for v in vec),"allocation / paired vector")
                    for i in range(4):
                        s=sum(v[i] for v in vec)
                        total[i]+=s
                        weighted[i]+=Nh*s/nh
                p=[100*x/200 for x in total]
                w=[100*x/N for x in weighted]
                check(all(abs(a-b)<.005000001 for a,b in zip(w,target)),"weighted target "+study+" "+source+" "+comp)
                selected[study][source][comp]=p
                print(study,source,comp,"selected",*[f"{v:+.2f}" for v in p],"eligible",*[f"{v:+.2f}" for v in w])
    a=selected["deployment"]["PopQA"]["native-only"]
    b=selected["deployment"]["EntityQuestions"]["native-only"]
    for p,want in zip((0,.25,.5,.75,1),spec["mix"]):
        got=[p*x+(1-p)*y for x,y in zip(a,b)]
        check(all(abs(x-y)<.005000001 for x,y in zip(got,want)),"benchmark mix")
        print(f"PopQA share {p:.0%}:",*[f"{v:+.2f}" for v in got])
    print("PASS: all 24 eligible-composition estimates and 20 mixture scenario values.")
    print("Descriptive weighting of observed paired differences, not population confidence intervals.")
if __name__=="__main__": main()
