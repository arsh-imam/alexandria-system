"""Offline analysis of all scheduled answers and matched dense retrieval."""
from util import *
from arm import verify_record
import common as C
import string, collections, math
from collections import Counter

def norm_f1(s):
    s="".join(c for c in s.lower() if c not in string.punctuation)
    return re.sub(r"\s+"," ",re.sub(r"\b(a|an|the)\b"," ",s)).strip().split()
def f1(s,aliases):
    x=norm_f1(s);a=Counter(x)
    return max((2*sum((a&Counter(y)).values())/(len(x)+len(y))
                for g in aliases if (y:=norm_f1(g)) and x),default=0.0)
def sign_test(ds):
    h=sum(x>0 for x in ds);l=sum(x<0 for x in ds);n=h+l
    return min(1.0,2*sum(math.comb(n,i) for i in range(min(h,l)+1))/2**n) if n else 1.0
def score(r,q):
    o=r["observer"];aliases=q["answers"];msgs=o["completion_calls"][0]["messages"]
    require(msgs[-1]["role"]=="user" and msgs[-1]["content"]==q["question"].strip(),"final question mismatch")
    require(len(o["completion_calls"])==1,"completion count")
    e=r["engine"];zone=e.get("zone")
    selected=o["search_calls"][0]["results"] if o["search_calls"] else []
    visible=zone in ("grounded","tentative")
    if visible:
        contexts=[m["content"] for m in msgs[1:-1] if m["role"]=="system"]
        require(len(contexts)==1,"visible context missing")
        for p in selected:
            expected=f"[{p['title']}] ({p['source']})\n"+' '.join(p["text"].split()[:120])
            require(expected in contexts[0],"selected passage not in actual prompt")
    else:
        require(not any("Reference notes:\n\n" in m["content"] for m in msgs[1:-1]),"unexpected retrieved prompt")
    if r["arm"]=="closed_book":
        require(not selected and not o["search_calls"] and zone=="direct" and len(msgs)==2,"closed book isolation")
    if r["arm"]=="N_title":
        require(bool(r["title_search"]) and all(x["completed"] and len(x["final_paths"])<=6 and len(x["title_paths"])<=2 and len(x["calls"])<=3 for x in r["title_search"]),"title budget")
    return {"containment":int(C.contains(r["answer_body"],aliases)),
       "f1":f1(r["answer_body"],aliases),
       "selected_alias":int(any(C.contains(p["text"],aliases) for p in selected)),
       "prompt_alias":int(visible and any(C.contains(" ".join(p["text"].split()[:120]),aliases) for p in selected)),
       "wall_s":r["wall_s"],"search_s":e.get("search_time",0),
       "rr_pairs":sum(x["n_pairs"] for x in o["reranker_calls"]),
       "native_fulltext_calls":len(o["native_search_calls"]),
       "native_title_calls":sum(len(x["calls"]) for x in r["title_search"]),
       "input_content_tokens":e.get("input_tokens",0),"output_chunks":e.get("output_tokens",0),
       "zone":zone,"empty_answer":int(not r["answer_body"].strip())}
def contrast(by,qs,a,b,key):
    v={s:[by[a,q["qid"]][key]-by[b,q["qid"]][key] for q in qs if q["source"]==s] for s in ("PopQA","EntityQuestions")}
    out=paired_ranges(v)
    if key in ("containment","selected_alias","prompt_alias"):
        for s,x in out.items():
            x["exact_sign_p_unadjusted"]=sign_test([v0 for k,vv in v.items() if s=="all" or s==k for v0 in vv])
    return out
def main():
    z=read_frozen();fh=digest(WORK/"FROZEN.json");qs=read(WORK/"questions.json")
    require(len(qs)==400 and Counter(q["source"] for q in qs)=={"PopQA":200,"EntityQuestions":200},"sample")
    by={};record_hashes={}
    for a in ARMS:
        d=WORK/"runs/fresh"/a
        require(read(d/"COMPLETE.json")["records"]==400,"incomplete arm "+a)
        require(len(list((d/"records").glob("*.json")))==400,"record file count")
        for i,q in enumerate(qs):
            p=d/"records"/f"{i:04d}.json";r=read(p)
            verify_record(r,q,i,a,"fresh",fh)
            by[a,q["qid"]]=score(r,q);record_hashes[str(p.relative_to(WORK))]=digest(p)
    keys=list(next(iter(by.values())))
    keys.remove("zone")
    result={"protocol":PROTOCOL,"frozen_sha256":fh,"scheduled":2000,"verified":len(by),"arms":{},"contrasts":{},"dense":{}}
    for a in ARMS:
        result["arms"][a]={}
        for s in ("all","PopQA","EntityQuestions"):
            rs=[by[a,q["qid"]] for q in qs if s=="all" or q["source"]==s]
            result["arms"][a][s]={k:summary(r[k] for r in rs) for k in keys}
            result["arms"][a][s]["zones"]=dict(Counter(r["zone"] for r in rs))
    for a,b in (("H_cls","H_mean"),("N_title","N_original"),("H_cls","N_title"),("H_mean","N_original"),*((a,"closed_book") for a in ARMS if a!="closed_book")):
        result["contrasts"][a+"_minus_"+b]={k:contrast(by,qs,a,b,k) for k in ("containment","f1","prompt_alias","selected_alias","rr_pairs","wall_s")}
    dense=read(WORK/"dense_retrieval.json")
    require(dense["frozen_sha256"]==fh and len(dense["rows"])==800,"dense provenance")
    expected=read(WORK/"previous_questions.json")+qs
    require([r["qid"] for r in dense["rows"]]==[q["qid"] for q in expected],"dense question alignment")
    c=db()
    from pooling import alias_rank
    modes=("mean_exact","cls_exact","mean_ann","cls_ann","historical_ann")
    for r,q in zip(dense["rows"],expected):
        require(r["source"]==q["source"],"dense source")
        for mode in modes:
            ids=r["ids"][mode];require(len(ids)==15 and len(set(ids))==15 and all(0<=x<N for x in ids),"dense passage IDs")
            require(r["rank"][mode]==alias_rank(c,ids,q["answers"]),"dense rescoring")
    c.close()
    for pop in ("previous","fresh"):
        result["dense"][pop]={}
        for s in ("all","PopQA","EntityQuestions"):
            rs=[r for r in dense["rows"] if r["population"]==pop and (s=="all" or r["source"]==s)]
            out={"n":len(rs)}
            for mode in modes:
                rank=[r["rank"][mode] for r in rs]
                out[mode]={**{f"alias_at_{k}":statistics.mean(0<x<=k for x in rank) for k in (1,3,5,10,15)},"alias_mrr_at_15":statistics.mean(1/x if x else 0 for x in rank)}
            for a,b in (("cls_exact","mean_exact"),("cls_ann","mean_ann"),("mean_ann","historical_ann")):
                ds=[int(0<r["rank"][a]<=15)-int(0<r["rank"][b]<=15) for r in rs]
                out[a+"_minus_"+b]={"alias_at_15_difference":statistics.mean(ds),"higher":sum(x>0 for x in ds),"lower":sum(x<0 for x in ds),"tied":sum(x==0 for x in ds),
                    "sign_p_unadjusted":sign_test(ds),"mean_top15_overlap":statistics.mean(len(set(r["ids"][a])&set(r["ids"][b]))/15 for r in rs)}
            result["dense"][pop][s]=out
    from pooling import checkpoint,index_path
    shards=[]
    for i in range(0,N,SHARD):
        p=checkpoint(i);m=read(p.with_suffix(".json"))
        require(m["sha256"]==digest(p) and m["start"]==i and m["end"]==min(i+SHARD,N),"embedding checkpoint audit")
        shards.append(m)
    result["pooling_build"]={"passages":N,"shards":len(shards),"weighted_old_mean_cosine":sum((m["end"]-m["start"])*m["old_mean_cosine_mean"] for m in shards)/N,
       "minimum_old_mean_cosine":min(m["old_mean_cosine_min"] for m in shards),"indexes":{a:read(index_path(a).with_suffix(".json")) for a in ("mean","cls")}}
    for a in ("mean","cls"):require(result["pooling_build"]["indexes"][a]["sha256"]==digest(index_path(a)),"built index digest")
    # Confirm all original large files remain unchanged; exact hashes acquired at freeze, not historical cryptographic proof.
    for group in ("artifacts","datasets"):
        for p,info in z["inputs"][group].items():require(digest(p)==info["sha256"],"original input changed "+p)
    for info in z["inputs"]["archives"].values():require(digest(info["path"])==info["sha256"],"archive changed")
    write(WORK/"record_hashes.json",record_hashes)
    result["record_hashes_sha256"]=digest(WORK/"record_hashes.json")
    result["dense_report_sha256"]=digest(WORK/"dense_retrieval.json")
    result["eligibility_summary"]=read(WORK/"eligibility_audit.json")["summary"]
    result["limitations"]=["Alias containment and token F1 are reference agreement only; no independent human or API assessment.",
        "Fresh is relative to preserved earlier eligibility audit and local recognizable-ID scan; no proof of external nonexposure.",
        "One generation per question; paired seeds but no replicate-variance estimate.",
        "Matched mean and CLS passage indices; original mean archive-routing remains; no standard BGE query instruction added because pooling alone is changed.",
        "Title hits replace full-text article slots; realized search/rerank work need not match.",
        "Closed-book direct policy uses original default temperature, while grounded/tentative use original grounded temperature.",
        "Instrumented timing, single arm order, caches uncontrolled; no causal hardware comparison.",
        "Source-balanced empirical resampling ranges, not population CIs; exact sign tests unadjusted, conditional on discordance.",
        "Dense alias exposure is not relevance or factual correctness."]
    write(WORK/"FINAL_RESULTS.json",result)
    for a in ARMS:
        s=result["arms"][a]["all"];log(a,"containment",round(s["containment"]["mean"]*100,3),"F1",round(s["f1"]["mean"]*100,3))
    log("FINAL RESULTS SHA256",digest(WORK/"FINAL_RESULTS.json"))
if __name__=="__main__":main()
