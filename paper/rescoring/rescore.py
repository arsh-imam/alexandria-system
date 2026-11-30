#!/usr/bin/env python3
"""Check archived answer scores offline with authorized original inputs."""
import argparse
import ast
import collections
import hashlib
import importlib.util
import json
import math
import re
import string
from pathlib import Path

HERE=Path(__file__).resolve().parent
ROOT=HERE.parent.parent
COMMON_SHA="cd7007585dd2ceaeb96c5d1270823e5d600b9ee1911ec3a790ae8f6a5b5e14fd"

def sha(b): return hashlib.sha256(b).hexdigest()
def check(ok,msg):
    if not ok: raise ValueError(msg)
def verified(p,h):
    b=p.read_bytes()
    check(sha(b)==h,"File identity: "+p.name)
    return b
def jl(b): return [json.loads(x) for x in b.splitlines() if x.strip()]

def common():
    path=ROOT/"evaluation/common.py"
    verified(path,COMMON_SHA)
    spec=importlib.util.spec_from_file_location("frozen_common",path)
    mod=importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod

def containment(c,text,aliases):
    tokens=c.toks(text,True)
    for alias in aliases:
        a=c.toks(alias,True)
        if a and any(tokens[i:i+len(a)]==a for i in range(len(tokens)-len(a)+1)):
            return 1
    return 0

def f1(text,aliases,normalize):
    p=normalize(text).split()
    best=0.0
    for alias in aliases:
        g=normalize(alias).split()
        if p and g:
            k=sum((collections.Counter(p)&collections.Counter(g)).values())
            best=max(best,2*k/(len(p)+len(g)))
    return best

def normalizer(raw):
    tree=ast.parse(raw.decode())
    nodes=[]
    for n in tree.body:
        if isinstance(n,ast.Assign) and any(isinstance(t,ast.Name) and t.id=="_PUNCT" for t in n.targets):
            nodes.append(n)
        elif isinstance(n,ast.FunctionDef) and n.name=="normalize_f1_answer":
            nodes.append(n)
    check(len(nodes)==2,"Frozen normalization definitions")
    env=dict(re=re,string=string,collections=collections)
    exec(compile(ast.Module(body=nodes,type_ignores=[]),"<verified normalization>","exec"),env)
    return env["normalize_f1_answer"]

def self_test(c):
    # Synthetic examples only; do not treat as factual evaluation.
    norm=lambda s:" ".join(re.sub(r"\b(a|an|the)\b"," ","".join(ch for ch in s.lower() if ch not in string.punctuation)).split())
    check(containment(c,"CAFÉ-au-lait",["cafe au lait"])==1,"accent and punctuation")
    check(containment(c,"footballer",["football"])==0,"whole tokens")
    check(containment(c,"new large york",["New York"])==0,"contiguity")
    check(containment(c,"",[""])==0,"empty")
    check(c.strip_footer("Answer.\nSources: example")=="Answer.","footer")
    check(c.strip_footer("Answer.\nNote: answered from model knowledge")=="Answer.","note footer")
    check(f1("the red red blue",["red blue"],norm)==.8,"multiset F1")
    check(f1("a red",["blue","red"],norm)==1,"best alias")
    check(f1("",["red"],norm)==0,"empty F1")
    print("PASS: synthetic scoring arithmetic and frozen matcher tests.")

def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--self-test",action="store_true")
    ap.add_argument("--study",choices=("EXT06","EXT07","EXT08"))
    ap.add_argument("--archive-root",type=Path,help="original alex_eval root, preserving relative record paths")
    ap.add_argument("--manifest",type=Path)
    ap.add_argument("--matrix",type=Path)
    ap.add_argument("--scorer",type=Path)
    args=ap.parse_args()
    c=common()
    if args.self_test:
        self_test(c)
        if not args.study: return
    if not all((args.study,args.archive_root,args.manifest,args.matrix,args.scorer)):
        ap.error("raw check requires --study, --archive-root, --manifest, --matrix and --scorer")
    meta=next(r for r in json.loads((HERE.parent/"diagnostics/counts.json").read_text())["raw_rescore"] if r["study"]==args.study)
    q=jl(verified(args.manifest,meta["manifest"]))
    m=jl(verified(args.matrix,meta["matrix"]))
    norm=normalizer(verified(args.scorer,meta["scorer"]))
    qb={r["qid"]:r for r in q}
    check(len(q)==len(qb)==400,"Frozen questions")
    arms=("full","native_only") if args.study=="EXT08" else ("full","archive_off","mq_off")
    reps=("R1","R2","R3")
    expected={}
    if args.study=="EXT08":
        for r in m:
            k=(r["qid"],r["replicate"],r["arm"])
            check(k not in expected,"Duplicate matrix row")
            expected[k]=r["values"]
    else:
        for r in m:
            for rep in reps:
                for arm in arms:
                    k=(r["qid"],rep,arm)
                    check(k not in expected,"Duplicate matrix row")
                    cell=r["cells"][rep][arm]
                    expected[k]=cell.get("values") or cell
    check(set(expected)=={(qid,rep,arm) for qid in qb for rep in reps for arm in arms},"Matrix pairing")
    sub={"EXT06":"core_replication_runs/EXT06-CORE-ROBUSTNESS-V1",
         "EXT07":"ext07_validation_runs/EXT07-UNUSED-EXTERNAL-VALIDATION-V1",
         "EXT08":"ext08_native_comparison_runs_v2b/EXT08-NATIVE-ONLY-DEPLOYMENT-V1"}[args.study]
    root=args.archive_root.resolve()
    paths=sorted((root/sub).glob("*/*/records/*.json"),key=lambda p:str(p.relative_to(root)))
    check(len(paths)==meta["records"],"Raw record count")
    # Verify byte identities before interpreting archived records.
    digest=hashlib.sha256()
    for p in paths:
        digest.update(str(p.relative_to(root)).encode()+b"\0"+sha(p.read_bytes()).encode()+b"\n")
    check(digest.hexdigest()==meta["record_set"],"Original record-set identity")
    seen=set()
    mismatches=collections.Counter()
    for p in paths:
        r=json.loads(p.read_bytes())
        k=(r["qid"],r["replicate"],r["config"])
        check(k in expected and k not in seen,"Raw record key")
        seen.add(k)
        ref=qb[k[0]]
        aliases=ref["answers"]
        check(r["question"].strip()==ref["question"].strip(),"Question identity")
        recorded=r.get("accepted_aliases")
        if recorded is None: recorded=(r.get("manifest_item") or {}).get("answers")
        if recorded is not None: check(recorded==aliases,"Alias identity")
        a=r["answer"]
        body=a["body" if args.study=="EXT08" else "substantive_body"]
        check(sha(a["full"].encode())==a["full_sha256"] and sha(body.encode())==a["body_sha256"],"Answer identity")
        v=expected[k]
        if c.strip_footer(a["full"])!=body: mismatches["footer_extraction"]+=1
        if containment(c,body,aliases)!=v["containment"]: mismatches["containment"]+=1
        if not math.isclose(f1(body,aliases,norm),float(v["f1"]),rel_tol=1e-12,abs_tol=1e-12): mismatches["f1"]+=1
    check(seen==set(expected),"Complete observation pairing")
    print(json.dumps({"study":args.study,"records":len(seen),"scores":2*len(seen),"mismatches":dict(mismatches)},sort_keys=True))
    check(not mismatches,"Archived score mismatch")
    print("PASS: archived deterministic rescoring. No new inference or factual validation.")

if __name__=="__main__": main()
