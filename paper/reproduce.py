#!/usr/bin/env python3
"""Recalculate the article's main numerical comparisons. No network or Pi required."""
import argparse
import json
import math
import random
import statistics
from decimal import Decimal, ROUND_HALF_UP
from pathlib import Path

HERE=Path(__file__).resolve().parent
SCOPES=("all","PopQA","EntityQuestions")
CONTRASTS={"ablation":("archive-off","base-query"),"deployment":("native-only",)}
LABELS={"archive-off":"Add native archive search","base-query":"Add archive queries","native-only":"Hybrid vs. native-only"}

def read(name):
    return json.loads((HERE/name).read_text())

def require(ok, message):
    if not ok: raise ValueError(message)

def two(x):
    return str(Decimal(str(x)).quantize(Decimal("0.01"),rounding=ROUND_HALF_UP))

def quantile(v,p):
    v=sorted(v); i=(len(v)-1)*p; lo=math.floor(i)
    return v[lo]+(i-lo)*(v[math.ceil(i)]-v[lo])

def study(name, expected):
    source=read("data/"+name+".json"); metrics=source["metrics"]
    sums=source["arm_totals"]; groups=source["groups"]; comps=CONTRASTS[name]
    require(len(groups)==40 and metrics==["containment","f1","J1","J2"],"Strata or endpoints")
    require(len(sums)==len({tuple(row[:3]) for row in sums})==6*(1+len(comps)), "Arm/replicate coverage")
    refs={(s,c,m):(p,l,h) for s,c,m,p,l,h in expected}
    ranges={}; rng=random.Random(20261004)
    for scope in SCOPES:
        selected=[g for g in groups if scope=="all" or g["source"]==scope]
        arm_scores={}
        for arm in ("hybrid",)+comps:
            agg=[r for r in sums if r[1]==arm and (scope=="all" or r[0]==scope)]
            n=sum(r[3] for r in agg); require(n==(1200 if scope=="all" else 600),"Arm denominator")
            arm_scores[arm]=[sum(row[4+j] for row in agg)/n for j in range(4)]
            if scope=="all":print(f"  {arm:12}  "+"  ".join(f"{100*v:6.2f}" for v in arm_scores[arm]))
        for comp in comps:
            for j,m in enumerate(metrics):
                # Each draw samples questions, retaining each question's three-replicate contrast.
                strata=[[v[j] for v in g["effects"][comp]] for g in selected]
                n=sum(map(len,strata));require(n==(400 if scope=="all" else 200),"Question denominator")
                point=100*sum(map(sum,strata))/n
                require(abs(point-100*(arm_scores["hybrid"][j]-arm_scores[comp][j]))<1e-8,"Arm and paired means differ")
                # A new RNG per study; a continuous stream across scopes, contrasts and metrics.
                choice=rng.choice
                draws=sorted(100*sum(sum(choice(s) for _ in s) for s in strata)/n for _ in range(10000))
                got=(point,draws[250],draws[9750]); key=(scope,comp,m)
                require(all(abs(a-b)<1e-7 for a,b in zip(got,refs[key])),f"Frozen range mismatch: {name} {key}")
                ranges[key]=got
                if scope=="all" or j==0:
                    print(f"  {scope:16} hybrid minus {comp:11} {m:11} {point:+6.2f}  [{got[1]:+.2f}, {got[2]:+.2f}]")
    require(set(ranges)==set(refs),"Unexpected number of ranges")
    return ranges

def device():
    d=read("data/device.json"); b=d["bytes"]; gib=1024**3
    common=sum(b[k] for k in ("native_archives","generator","reranker"))
    extra=b["aux_fast_index"]+b["aux_embedder"]
    require(extra==8247521930,"Disk inventory")
    print(f"  Required model/data: hybrid {(common+extra)/gib:.2f} GiB; native-only {common/gib:.2f} GiB; difference {extra/gib:.2f} GiB")
    for arm in ("hybrid","native-only"):
        rows=[r for r in d["runs"] if r["arm"]==arm]; n=sum(r["n"] for r in rows)
        require(n==1200 and len(d["arm_wall_s"][arm])==n,"Device sample size")
        pss=[r["peak_pss_kib"]/1024**2 for r in rows]; totals=[sum(r["totals"][k] for r in rows)/n for k in
              ("native_search_calls","reranker_pairs","process_majflt_delta","engine_search_s","wall_s")]
        measurements=[*totals,quantile(d["arm_wall_s"][arm],.95)]
        want={"hybrid":[4.35,58.46,78.55,4.30,22.20,29.87],"native-only":[2.56,23.35,.51,2.13,20.06,28.66]}[arm]
        require(all(abs(x-y)<=.00500001 for x,y in zip(measurements,want)),"Device measurement: "+arm)
        print(f"  {arm}: sampled process PSS maxima {min(pss):.2f}-{max(pss):.2f} GiB; mean searches, reranker pairs, major faults, search s, wall s; p95 wall s: "+", ".join(two(v) for v in measurements))
    curves=d["delay_s"]; all_delays=sum(curves.values(),[])
    medians=[statistics.median(v) for v in curves.values()]
    require(all(len(v)==400 for v in curves.values()) and [round(x,2) for x in medians]==[1.08,3.10,.46],"Run medians")
    require(round(quantile(all_delays,.5),2)==1.47 and round(quantile(all_delays,.95),2)==11.70,"Paired latency")
    print("  Paired delay: replicate medians "+", ".join(f"{v:.2f}" for v in medians)+f" s; pooled median {quantile(all_delays,.5):.2f} s; p95 {quantile(all_delays,.95):.2f} s")
    counts=d["containment_pairs"]
    require(sum(counts.values())==1200 and (counts["10"],counts["01"],d["discordant_questions"])==(66,34,38),"Discordance")
    print("  Hybrid-only / native-only alias positives: 66 / 34 across 38 distinct questions.")
    return curves

def figures(folder, ranges, curves):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.ticker import MultipleLocator
    folder.mkdir(parents=True,exist_ok=True)
    plt.rcParams.update({"pdf.fonttype":42,"axes.spines.top":False,"axes.spines.right":False})
    fig,ax=plt.subplots(figsize=(7.05,2.85),layout="constrained")
    for i,(study,comp) in enumerate((("ablation","archive-off"),("ablation","base-query"),("deployment","native-only"))):
        for j,(source,color,mark) in enumerate((("PopQA","#00736c","o"),("EntityQuestions","#9b4a15","s"))):
            p,lo,hi=ranges[study][source,comp,"containment"]
            ax.errorbar(p,2-i+.13-j*.26,xerr=[[p-lo],[hi-p]],fmt=mark,color=color,capsize=3,label=source if i==0 else None)
    ax.set(yticks=[2,1,0],yticklabels=list(LABELS.values()),xlim=(-7,38),ylim=(-.5,2.55),xlabel="Paired containment difference (percentage points)")
    ax.axvline(0,ls="--",lw=.9,color=".35");ax.grid(axis="x",alpha=.15);ax.spines["left"].set_visible(False)
    ax.legend(ncol=2,loc="upper center",bbox_to_anchor=(.49,1.22),frameon=False)
    fig.savefig(folder/"source_effects.pdf");plt.close(fig)
    plt.rcParams.update({"font.size":8});fig,ax=plt.subplots(figsize=(3.55,2.28));fig.subplots_adjust(left=.16,right=.98,bottom=.22,top=.96)
    ax.axvline(0,color=".43",lw=.7);ax.axhline(50,color=".72",lw=.6,ls=":")
    for (run,v),color,ls in zip(curves.items(),["#006D77","#AA4610","#272643"],["-","--","-."]):
        v=sorted(v);ax.step([-12]+v+[22],[0]+[100*(i+1)/len(v) for i in range(len(v))]+[100],where="post",color=color,ls=ls,lw=1.15,label=run)
    ax.set(xlim=(-12,22),ylim=(0,102),xlabel="Hybrid minus native-only response time (s)",ylabel="Paired questions (%)",yticks=[0,25,50,75,100])
    ax.xaxis.set_major_locator(MultipleLocator(5));ax.tick_params(length=3,pad=2);ax.legend(loc="lower right",frameon=False,fontsize=7.5)
    fig.savefig(folder/"paired_latency.pdf");plt.close(fig)

if __name__=="__main__":
    ap=argparse.ArgumentParser(description=__doc__);ap.add_argument("--figures",type=Path,metavar="DIRECTORY");args=ap.parse_args()
    expected=read("expected_ranges.json"); results={}
    for name in CONTRASTS:
        print(name+" | arm scores: containment %, F1 (0-100), J1 %, J2 %"); results[name]=study(name,expected[name])
    print("Device comparison");curves=device()
    early=read("data/earlier.json");n=early["n_questions"]*early["n_replicates"];c=early["containment_positive"]
    print("Earlier robustness sample (separate): "+", ".join(f"hybrid minus {k}: {100*(c['hybrid']-c[k])/n:+.2f} pp" for k in ("archive-off","base-query")))
    if args.figures:figures(args.figures,results,curves)
    print("PASS: all 36 frozen composition ranges and their point estimates match.")
