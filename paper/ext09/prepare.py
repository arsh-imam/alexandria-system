"""Validate provenance and freeze a fresh sample before evaluation."""
from util import *
import difflib, glob, importlib.util, unicodedata
from collections import Counter,defaultdict
import common as C

OLD=HISTORY/"ext_unused_validation_preflight"
MANIFEST=OLD/"EXT07_UNUSED_400.jsonl"
REGISTRY=OLD/"EXCLUSION_REGISTRY.jsonl"
OLD_ID="bf197122d3f81bef71f7218d51a536dd0c41b15f9cd799b488f5a49376884783"

def norm(x): return " ".join(C.toks(str(x),True))
def fact(r): return tuple(norm(r[k]) for k in ("subj","prop","obj"))
def eqkey(r): return (r["rel"],tuple(sorted(set(norm(x) for x in r["answers"]))))
def verify_inputs():
    require(DATA.is_dir() and os.path.ismount(DATA.parent),"external SSD not mounted")
    WORK.mkdir(parents=True,exist_ok=True);check_space()
    require(mem_gib()>=5.0,"less than 5 GiB MemAvailable; close the live ALEXANDRIA app and other memory-heavy programs before running")
    require(not (throttle()&1),"active undervoltage")
    subprocess.run([sys.executable,str(REPO/"paper/replay/prepare.py")],check=True)
    pins=read(REPO/"paper/replay/files.json")
    llama=Path(importlib.util.find_spec("llama_cpp").origin).parent/"llama.py"
    require(digest(llama)==pins["llama_py"]["sha256"],"llama.py differs from original experiment")
    require(digest(MANIFEST)==OLD_ID,"original question manifest hash")
    require(digest(REGISTRY)=="4bcec4237770c2b73192f19cc5062ac6a5e02d5418c08b346fff063472bf4d23","prior exclusion registry digest")
    oldhashes={x["path"]:x["sha256"] for x in read(OLD/"SHA256_MANIFEST.json")["files"]}
    require(digest(OLD/"SOURCE_DATASET_IDENTITIES.json")==oldhashes["SOURCE_DATASET_IDENTITIES.json"]=="e30bb3a9800fe0af13621e74e17810a2c018f2a1ccb4cfa18ae869099a519992","prior source identity digest")
    dataset_files=[DATA/"popqa.json"]+sorted((DATA/"entityquestions/dataset/test").glob("*.test.json"))
    identities=read(OLD/"SOURCE_DATASET_IDENTITIES.json")
    source_pins={x["path"]:x["sha256"] for x in [identities["popqa"]]+identities["entityquestions_test"]["files"]}
    ds={}
    for p in dataset_files:
        h=digest(p)
        # Old identity may use MD5 for a source file; retain new SHA-256.
        require(h==source_pins.get(str(p)),
                "cannot reconcile source dataset with earlier identity: "+p.name)
        ds[str(p)]={"size":p.stat().st_size,"sha256":h}
    require(len(dataset_files)==25,"expected 24 EntityQuestions files and PopQA")
    artifacts={}
    for row in csv.DictReader((REPO/"manifests/artifact_hashes.tsv").open(),delimiter="\t"):
        p=Path(row["path"]); require(p.stat().st_size==int(row["size_bytes"]),"artifact size "+p.name)
        log("Hashing",p.name)
        h=digest(p)
        if len(row["sha256"])==64:require(h==row["sha256"],"frozen artifact digest "+p.name)
        artifacts[str(p)]={"size":p.stat().st_size,"sha256":h}
    from archive_registry import ARCHIVES
    arcs={}
    for name,info in ARCHIVES.items():
        hits=sorted(glob.glob(info["pat"]))
        require(bool(hits),"archive missing "+name)
        p=Path(hits[-1]);log("Hashing registered archive",name)
        arcs[name]={"path":str(p),"size":p.stat().st_size,"sha256":digest(p)}
    require(len(arcs)==35 and sum(x["size"] for x in arcs.values())==65295369568,"native archive inventory")
    return {"artifacts":artifacts,"archives":arcs,"datasets":ds,"llama_sha256":digest(llama),
            "prior_registry_sha256":digest(REGISTRY),"prior_source_identities_sha256":digest(OLD/"SOURCE_DATASET_IDENTITIES.json")}

def exposure_scan(known):
    # Increment the preserved earlier audit, conservatively including all
    # recognized IDs in local uncompressed records/manifests/logs.
    # Do not treat the full source datasets or all-row eligibility registry
    # as evidence of evaluation.
    pat=re.compile(rb"(?<![A-Za-z0-9])(?:popqa-\d+|eq-P\d+-\d+)(?![0-9])",re.I)
    by_lower={q.lower():q for q in known}
    exposed=set(); scan=[]; skipped=[]
    skipdirs={".git","venv",".venv","__pycache__","eval_datasets","models","node_modules"}
    skipfiles={"exclusion_registry.jsonl","source_dataset_identities.json","sha256_manifest.json"}
    for d,dirs,files in os.walk(HISTORY.parent,followlinks=False):
        dirs[:]=sorted(x for x in dirs if x not in skipdirs and not x.startswith("."))
        for name in sorted(files):
            p=Path(d)/name
            if p.is_symlink() or name.lower() in skipfiles:continue
            if p.suffix.lower() not in (".json",".jsonl",".csv",".tsv",".log",".txt",".md"):continue
            n=p.stat().st_size
            if n>128*2**20:
                skipped.append({"path":str(p.relative_to(HISTORY.parent)),"size":n,"reason":"over 128 MiB"});continue
            try:
                # Read once, match only recognized canonical dataset IDs.
                b=p.read_bytes()
                ids={by_lower[m.group().decode().lower()] for m in pat.finditer(b) if m.group().decode().lower() in by_lower}
                # A duplicate full-corpus eligibility registry must not mark
                # every source row as historically queried.
                if n==REGISTRY.stat().st_size and hashlib.sha256(b).hexdigest()=="4bcec4237770c2b73192f19cc5062ac6a5e02d5418c08b346fff063472bf4d23":
                    continue
                exposed.update(ids)
                if ids:scan.append({"path":str(p.relative_to(HISTORY.parent)),"sha256":hashlib.sha256(b).hexdigest(),"recognized_ids":len(ids)})
            except (OSError,UnicodeError) as e:
                skipped.append({"path":str(p.relative_to(HISTORY.parent)),"reason":type(e).__name__})
    return exposed,scan,skipped

def select():
    pop=C.load_popqa()
    eq=[r for rel,v in C.load_eq_test().items() for r in v]
    for r in pop:r["source"]="PopQA"
    for r in eq:r["source"]="EntityQuestions"
    allrows=pop+eq; by={r["qid"]:r for r in allrows}
    require(len(pop)==14267 and len(eq)==22075 and len(by)==36342,"source coverage")
    prev=list(rows(MANIFEST))
    require(len(prev)==400 and len({r["qid"] for r in prev})==400,"previous population")
    for r in prev:
        s=by[r["qid"]]
        require(s["source"]==r["source"] and s["question"].strip()==r["question"].strip() and set(s["answers"])==set(r["answers"]),
                "old manifest/source crosswalk mismatch")
    reg=list(rows(REGISTRY))
    # EXT07 registry contains excluded rows ONLY (confirmed on the Pi).
    ids=[str(r["qid"]) for r in reg]
    require(len(reg)==5246 and len(set(ids))==len(ids) and set(ids)<=set(by),"exclusion registry coverage")
    require(all(r["source"]==by[r["qid"]]["source"] and isinstance(r["exclusion_reasons"],list) and r["exclusion_reasons"] for r in reg),"exclusion registry row validity")
    require(Counter(r["source"] for r in reg)=={"PopQA":3849,"EntityQuestions":1397},"exclusion registry margins")
    eligible=set(by)-set(ids)
    require(Counter(by[q]["source"] for q in eligible)=={"PopQA":10418,"EntityQuestions":20678} and all(r["qid"] in eligible for r in prev),"prior eligibility margins")
    exposed,scanned,skipped=exposure_scan(by)
    exposed.update(r["qid"] for r in prev)
    # The older audit already handles pre-freeze duplication. Increment it
    # against all recognized previously exposed eligible rows.
    historical=[by[q] for q in exposed|set(ids)]
    historical_questions={norm(r["question"]) for r in historical}|{norm(q) for q in SMOKE}
    historical_facts={fact(r) for r in historical if r["source"]=="PopQA"}
    hist_eq=defaultdict(list)
    for r in historical:
        if r["source"]=="EntityQuestions":hist_eq[eqkey(r)].append(norm(r["question"]))
    from router import classify_query
    from compute import detect_and_compute
    from model_engine import ModelEngine
    selected=[]; audit={}
    seen_questions=set(historical_questions); seen_facts=set(historical_facts)
    seen_eq=defaultdict(list,{k:list(v) for k,v in hist_eq.items()})
    # Choose source-balanced simple random samples after fixed question-only
    # and duplicate gates. No model, retrieval or outcome-based eligibility.
    for src in ("PopQA","EntityQuestions"):
        candidates=sorted(q for q in eligible if by[q]["source"]==src)
        rng("select-"+src).shuffle(candidates)
        counts=Counter(); chosen=[]
        for q in candidates:
            r=by[q]; text=r["question"].strip(); nt=norm(text)
            if q in exposed:counts["recorded_id"]+=1;continue
            if not r["answers"] or not all(isinstance(a,str) for a in r["answers"]):counts["invalid_aliases"]+=1;continue
            if nt in seen_questions:counts["normalized_question"]+=1;continue
            if src=="PopQA" and fact(r) in seen_facts:counts["same_fact"]+=1;continue
            if src=="EntityQuestions" and any(difflib.SequenceMatcher(None,nt,x).ratio()>=.97 for x in seen_eq[eqkey(r)]):
                counts["near_duplicate"]+=1;continue
            route=classify_query(text)
            if route["skip_retrieval"] or route["compositional"] or route["query_type"]!="general" or route["depth"]!="simple" or len(text.split())>40 or detect_and_compute(text) or ModelEngine._persona_route(None,text):
                counts["outside_single_stream_factual_route"]+=1;continue
            chosen.append(r); seen_questions.add(nt)
            if src=="PopQA":seen_facts.add(fact(r))
            else:seen_eq[eqkey(r)].append(nt)
            if len(chosen)==200:break
        require(len(chosen)==200,"fresh selection insufficient: "+src+" "+str(dict(counts)))
        audit[src]={"initial_prior_eligible":len(candidates),"examined_until_quota":sum(counts.values())+200,
                    "rejected_until_quota":dict(counts),"selected":200,
                    "selected_strata":dict(Counter(r.get("prop",r.get("rel")) for r in chosen))}
        if src=="PopQA":
            audit[src]["selected_s_pop_min"]=min(r["s_pop"] for r in chosen)
            audit[src]["selected_s_pop_max"]=max(r["s_pop"] for r in chosen)
            audit[src]["selected_under_100"]=sum(r["s_pop"]<100 for r in chosen)
        selected.extend(chosen)
    rng("question-order").shuffle(selected)
    require(len({r["qid"] for r in selected})==400 and not ({r["qid"] for r in selected}&exposed),"fresh selection overlap")
    write(WORK/"questions.json",selected);write(WORK/"previous_questions.json",prev)
    write(WORK/"eligibility_audit.json",{"summary":audit,"recorded_ids_in_scope":len(exposed),"scanned_matching_files":scanned,
        "skipped":skipped,"prior_registry_sha256":digest(REGISTRY),
        "scope":"preserved prior audit plus recognizable IDs in uncompressed project files; source data, virtual environments, full eligibility registry excluded",
        "limitations":"Not proof of no external exposure or model pretraining; incremental scan does not unpack archives or detect all unlogged questions; additional question-only route and duplicate gates; sequential quota selection, not a probability-weighted population estimate."})
    log("Fresh selection frozen:",{s:x["selected"] for s,x in audit.items()},"recognized historical IDs",len(exposed))
def main():
    pins=verify_inputs()
    with db() as c:
        require(c.execute("SELECT count(*),min(id),max(id) FROM passages").fetchone()==(N,0,N-1),"passage ID coverage")
    if (WORK/"FROZEN.json").exists():
        z=read_frozen()
        require(z["inputs"]==pins,"runtime/input changed since freeze")
        require(digest(WORK/"eligibility_audit.json")==z["eligibility_audit_sha256"],"audit changed")
        log("Existing frozen protocol verified; resuming without reselection.")
        return
    require(not (WORK/"FROZEN.sha256").exists(),"partial freeze requires inspection")
    select()
    # Source bytes are pinned before any model/benchmark outcome.
    paths=list(HERE.glob("*.py"))+[HERE/"PROTOCOL.md"]
    sources={str(p.relative_to(REPO)):digest(p) for p in sorted(paths)}
    z={"protocol":PROTOCOL,"seed":SEED,"arms":list(ARMS),"replicates":list(REPS),"order":{"R1":rng("arm-order").sample(list(ARMS),len(ARMS))},
       "questions_sha256":digest(WORK/"questions.json"),"previous_questions_sha256":digest(WORK/"previous_questions.json"),
       "eligibility_audit_sha256":digest(WORK/"eligibility_audit.json"),"inputs":pins,"campaign_sources":sources,
       "git_commit":subprocess.check_output(["git","-C",str(REPO),"rev-parse","HEAD"],text=True).strip(),
       "scope":"full-corpus mean/CLS exact and matched Annoy retrieval; 400 new audited questions x 5 arms x 1 rep; no human/API scoring",
       "created_utc":time.strftime("%Y-%m-%dT%H:%M:%SZ",time.gmtime())}
    write(WORK/"FROZEN.json",z)
    (WORK/"FROZEN.sha256").write_text(digest(WORK/"FROZEN.json")+"\n")
    log("FROZEN",digest(WORK/"FROZEN.json"))
if __name__=="__main__":main()
