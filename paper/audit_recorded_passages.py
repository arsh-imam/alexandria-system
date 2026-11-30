#!/usr/bin/env python3
"""Summarize selected sources in frozen Pi records; optionally prepare an unscored private human audit."""
import argparse
import hashlib
import itertools
import json
import os
import random
import secrets
import sys
import zipfile
from collections import Counter, defaultdict
from pathlib import Path

RUN = "ext08_native_comparison_runs_v2b/EXT08-NATIVE-ONLY-DEPLOYMENT-V1"
LEDGER = "ext08_analysis/EXT08-NATIVE-ONLY-ANALYSIS-V1/EXT08_OUTCOME_LEDGER.jsonl"
LEDGER_HASH = "2de1b1559cdfd85831e2c0b95cc2fcdf0469695f07fc811afc9e07be22d00d54"
RECORDS_HASH = "5eec41f8bc4c5d438b16f163764ad24fb7850c5b3492f22eba8a11179a4c8780"
ARMS = ("full","native_only")
REPS = ("R1","R2","R3")
BENCH = ("PopQA","EntityQuestions")
AUX = {"wikipedia","wikibooks","ifixit","wikivoyage","wikiquote","wikinews","wiktionary"}
CATS = {(1,0):"hybrid_only",(0,1):"native_only",(1,1):"both_positive",(0,0):"both_negative"}
def need(ok,msg):
    if not ok: raise ValueError(msg)
def sha(b): return hashlib.sha256(b).hexdigest()
def labels(root):
    p = root/LEDGER
    if p.is_file(): b=p.read_bytes()
    else:
        with zipfile.ZipFile(root/"EXT08_PRIVATE_REANALYSIS_INPUTS_V1.zip") as z:
            members=[n for n in z.namelist() if Path(n).name==Path(LEDGER).name]
            need(len(members)==1,"expected one original outcome ledger"); b=z.read(members[0])
    need(sha(b)==LEDGER_HASH,"outcome ledger hash mismatch")
    out={}
    for line in b.splitlines():
        if not line.strip():continue
        r=json.loads(line); k=(r["qid"],r["replicate"],r["arm"]); v=r["values"]["containment"]
        need(k not in out and v in (0,1) and r["source"] in BENCH,"unexpected outcome record")
        out[k]=(r["source"],int(v))
    qs={k[0] for k in out}
    need(len(qs)==400 and set(out)==set(itertools.product(qs,REPS,ARMS)),"incomplete outcome matrix")
    strata={}
    for q,r in itertools.product(sorted(qs),REPS):
        a,b=(out[q,r,arm] for arm in ARMS)
        need(a[0]==b[0],"benchmark disagreement"); strata[q,r]=(a[0],CATS[a[1],b[1]])
    need(Counter(cat for _,cat in strata.values())=={"hybrid_only":66,"native_only":34,"both_positive":459,"both_negative":641},"discordance counts differ")
    return strata
def sample(strata,seed):
    rng=random.Random(seed); by=defaultdict(list)
    for k,sc in sorted(strata.items()):by[sc].append(k)
    picked={}
    for (_,cat),pool in sorted(by.items()):
        keep=pool if cat in ("hybrid_only","native_only") else rng.sample(pool,10)
        for k in keep:picked[k]=(len(keep),len(pool))
    keys=sorted(picked);rng.shuffle(keys)
    return {k:("P%03d"%(i+1), ARMS[rng.randrange(2)], *picked[k]) for i,k in enumerate(keys)}
def tag(slot):
    if not isinstance(slot,dict):return ("missing","missing")
    o=slot.get("origin"); s=slot.get("source")
    if o in ("title","bm25","vector"):
        s=s.strip().casefold() if isinstance(s,str) else ""
        return ("aux_"+o,s if s in AUX else "other_or_unmapped" if s else "missing")
    if isinstance(o,str) and o.startswith("deep:"):
        return ("native","wikipedia" if o=="deep:wikipedia" else "other_native")
    return ("unknown_origin","unknown")
def rows(c,fields):
    return [dict(zip(fields,k),count=v) for k,v in sorted(c.items())]
def run(root,output,audit=None):
    strata=labels(root)
    seed=secrets.randbits(128) if audit else None
    chosen=sample(strata,seed) if audit else {}; review=defaultdict(dict)
    files=sorted((root/RUN).glob("*/*/records/*.json"),key=lambda p:p.relative_to(root).as_posix())
    need(len(files)==2400,"expected all 2,400 canonical records")
    tally=Counter(); obs=Counter(); seen=set(); stream=hashlib.sha256()
    for p in files:
        b=p.read_bytes();stream.update(p.relative_to(root).as_posix().encode()+b"\0"+sha(b).encode()+b"\n")
        r=json.loads(b);q,rep,arm=r['qid'],r['replicate'],r['config'];sc=strata[q,rep]
        need((q,rep,arm) not in seen and arm in ARMS and r['status']=='complete' and r['source']==sc[0],"unexpected record identity")
        seen.add((q,rep,arm));calls=(r.get("retrieval_observer") or {}).get("search_calls") or []
        results=calls[0].get("results") if len(calls)==1 else None
        obs[(*sc,arm,"observed" if isinstance(results,list) else "missing")]+=1
        if isinstance(results,list):
            for slot in results:tally[(*sc,arm,*tag(slot))]+=1
        if (q,rep) in chosen:
            body=r["answer"]["body"]
            need(sha(body.encode())==r["answer"]["body_sha256"],"answer body hash mismatch")
            review[q,rep][arm]=(r["question"],body,r["prompt"]["messages"],r["accepted_aliases"])
    need(stream.hexdigest()==RECORDS_HASH and len(seen)==2400,"original record-set digest mismatch")
    fields=["benchmark","containment_category","arm"]
    summary={"generation_record_set_sha256":RECORDS_HASH,"outcome_ledger_sha256":LEDGER_HASH,
        "unit":"one selected slot; the same passage can occur more than once; counts do not establish answer support",
        "availability":rows(obs,fields+["selected_list_status"]),"slots":rows(tally,fields+["retrieval_method","collection"])}
    if audit and audit.exists():raise FileExistsError("private audit destination must be new")
    if output.exists():raise FileExistsError("summary already exists; choose a new output file")
    if audit: write_audit(audit,review,chosen,strata,seed)
    with output.open("x",encoding="utf-8") as f:json.dump(summary,f,indent=2);f.write("\n")
    print(f"Checked 2,400 original records; wrote aggregate counts to {output}. No inference or judging.")
def write_audit(path,review,chosen,strata,seed):
    need(len(chosen)==len(review)==140,"expected 140 audit pairs")
    phases=[[],[],[]];key=[]
    for k,(pid,first,nh,Nh) in sorted(chosen.items(),key=lambda kv:kv[1][0]):
        second=next(a for a in ARMS if a!=first);a,b=(review[k][arm] for arm in (first,second))
        need(a[0]==b[0] and a[3]==b[3],"question/reference mismatch")
        phases[0].append(dict(pair=pid,question=a[0],answer_A=a[1],answer_B=b[1]))
        phases[1].append(dict(pair=pid,recorded_prompt_A=a[2],recorded_prompt_B=b[2]))
        phases[2].append(dict(pair=pid,benchmark_aliases=a[3]))
        key.append(dict(pair=pid,qid=k[0],replicate=k[1],A_arm=first,benchmark=strata[k][0],
                        category=strata[k][1],stratum_sample=nh,stratum_total=Nh))
    path.mkdir(mode=0o700)
    for name,data in zip(("1_answers","2_prompts","3_references","PRIVATE_key"),phases+[key]):
        (path/(name+".jsonl")).write_text("".join(json.dumps(x,ensure_ascii=False)+"\n" for x in data),encoding="utf-8")
    (path/"PRIVATE_sampling_seed.txt").write_text(str(seed)+"\n")
    (path/"RUBRIC.txt").write_text(RUBRIC,encoding="utf-8")
    (path/"ratings.csv").write_text("pair,side,fact_status,responsiveness,abstained,contradiction,independent_source_url_or_citation,prompt_support,reference_adequacy,notes\n"+"".join(f"{p['pair']},{side},,,,,,,,\n" for p in phases[0] for side in ("A","B")))
    print("Prepared private, unscored materials. Keep the key and sampling seed from both raters.")
RUBRIC="""Use two independent human raters who have not seen the arm assignments or automatic labels.
First give each rater only 1_answers.jsonl, their own copy of ratings.csv and this rubric. Assign each
answer separately: is its central response factually correct, incorrect, or unverifiable? Record direct,
partial or nonresponsive; abstention yes/no; contradiction yes/no; and a dated independent source.
Check time-sensitive and ambiguous questions against the relevant date/sense. Never infer a preferred
answer from length. Mark disagreements or insufficient evidence explicitly. Lock these ratings.
Second, provide 2_prompts.jsonl. Judge support for the answer's central assertion by the text actually in
that arm's prompt: supported, contradicted, insufficient, or not assessable. The prompt may reveal
retrieval cues, so factual ratings must be frozen before this step. Third, provide 3_references.jsonl:
record whether the references include the valid answer, omit a valid alternative, are wrong/ambiguous,
or cannot be assessed. Do not rewrite earlier ratings using the aliases. No model is a human rater.
Keep each original rating and reconcile disagreements with a third assessor or a documented consensus.
Report agreement and a predeclared definition of correctness; do not code unverifiable silently as false.
The sample covers all 100 discordant response pairs, plus 10 random pairs without replacement from each
benchmark × concordance class (40 concordant pairs). Arm orientation and presentation order are randomized.
Sampling is by response pair; questions can repeat. Describe discordant and concordant outcomes separately.
For any overall fixed-set estimate weight the sampled pair differences by stratum population sizes
(or inclusion probabilities), retaining question clusters for uncertainty. A raw mean across 140 pairs
does not estimate the 1,200-pair mean. Preserve the sealed selection key, independent sources and protocol.
Do not submit private prompts, answers or the decoding key as public files without a separate decision.
"""
if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("--root",type=Path,default=Path.cwd(),help="original alex_eval directory");p.add_argument("--output",required=True,type=Path,help="new private aggregate JSON");p.add_argument("--private-human-kit",type=Path,help="optional NEW private directory; contains answers and prompts")
    a=p.parse_args();os.umask(0o077)
    try:run(a.root.resolve(),a.output,a.private_human_kit)
    except (ValueError,KeyError,OSError,zipfile.BadZipFile) as e:sys.exit(f"Stopped: {e}")
