"""Run one isolated arm. Historical source remains unchanged."""
from util import *
import copy, inspect, textwrap
import common as C
from seed_control_v3 import SeedController,derive_seed,FINAL_ROLE
from replication_observer import ReplicationObserver
from native_only_namespace_ext08_v2b import probe_namespace_isolation
from run_ext08_native_comparison_v2e import proc_snapshot

def check_native():
    r=probe_namespace_isolation()
    require(r["pass"],"native mount namespace failed")
    for name in ("indexes","smoke_indexes","vectors"):
        p=WORK/name
        require(p.is_dir() and not any(p.iterdir()),"campaign auxiliary mask failed "+name)
    mounts={line.split()[4] for line in Path("/proc/self/mountinfo").read_text().splitlines() if len(line.split())>4}
    require(all(str(WORK/name) in mounts for name in ("indexes","smoke_indexes","vectors")),"campaign mask mountpoint missing")
    for line in Path("/proc/self/maps").read_text().splitlines():
        require(not any(str(WORK/name) in line for name in ("indexes","smoke_indexes","vectors")),"campaign auxiliary mapping")
    return r

def install_title(R,trace):
    # Modify only the path union before the original article/window cap.
    original=textwrap.dedent(inspect.getsource(R.Retriever._search_one_archive))
    needle="        paths = paths[:n_articles]"
    require(original.count(needle)==1,"native path intervention point")
    def add_title(self,name,query,archive,paths,n_articles):
        if name!="wikipedia":return paths
        from libzim.suggestion import SuggestionSearcher
        # Capitalized multiword spans, then non-stopword capitalized single tokens.
        # At most three unique question-derived probes; no reference metadata.
        spans=list(self._entity_spans(query))
        spans.extend(m.group() for m in re.finditer(r"\b[A-Z][A-Za-z0-9'.\-]*",query) if m.group().lower() not in R.STOPWORDS)
        spans=list(dict.fromkeys(s.strip() for s in spans if s.strip()))[:3]
        hits=[];calls=[]
        entry={"archive":name,"calls":calls,"original_paths":paths[:n_articles],"completed":False}
        trace.append(entry)
        for span in spans:
            res=SuggestionSearcher(archive).suggest(span)
            vals=list(res.getResults(0,2))
            paths0=[x if isinstance(x,str) else x.path for x in vals]
            calls.append({"query":span,"paths":paths0})
            for p in paths0:
                if p not in hits:hits.append(p)
        title=hits[:min(2,n_articles)]
        union=list(dict.fromkeys(title+paths))[:n_articles]
        entry.update({"title_paths":title,"final_paths":union,"completed":True})
        return union
    R._ext09_title_union=add_title
    code=original.replace(needle,"        paths = _ext09_title_union(self, name, query, entry['archive'], paths, n_articles)\n"+needle)
    exec(compile(code,"<EXT09-title-path-union>","exec"),R.__dict__)
    R.Retriever._search_one_archive=R.__dict__["_search_one_archive"]

def configure(arm,smoke,run_dir):
    native=arm in NATIVE
    if native:
        check_native()
        import native_only_retriever_ext08_v2 as R
        import native_only_model_engine_ext08_v2 as M
    else:
        import retriever as R
        import model_engine as M
        from pooling import index_path
        mode="mean" if arm=="H_mean" else "cls"
        R.ANNOY_FILE=str(index_path(mode,smoke))
        R.RETRIEVAL_CONFIG["use_epistemic_fusion"]=True
    import instrumentation as I
    M.SESSIONS_DIR=str(run_dir/"sessions");I.LOG_FILE=str(run_dir/"engine.jsonl")
    capture=[];titletrace=[]
    orig=I.log_query
    def log_query(r):
        orig(r);capture.append(copy.deepcopy(r))
    I.log_query=log_query
    if arm=="N_title":install_title(R,titletrace)
    eng=M.ModelEngine()
    eng._save_session=lambda:None # private record already stores messages and answer; no production sessions
    # All arms share original ordinary runtime decoding policy, including
    # policy-dependent temperature. Closed-book disables retrieval after load
    # and uses ordinary direct path with default temperature.
    if not native:
        orig_connect=R.sqlite3.connect
        def connect(path,*a,**kw):
            if str(path)==R.DB_FILE:
                return orig_connect(Path(path).resolve().as_uri()+"?mode=ro&immutable=1",*a,uri=True,**kw)
            return orig_connect(path,*a,**kw)
        R.sqlite3.connect=connect
        try:eng.load()
        finally:R.sqlite3.connect=orig_connect
    else:eng.load()
    require(eng.retriever.ready and eng.retriever.registry is not None and len(eng.retriever.registry.entries)==35,"runtime not ready or archive count mismatch")
    if not native:require(eng.retriever.has_fts and eng.retriever.index.get_n_items()==(256 if smoke else N),"hybrid FTS/index coverage")
    if native:
        require(eng.retriever.index is None and eng.retriever.db is None and eng.retriever.embedder is None,"native runtime auxiliary objects")
        check_native()
    else:
        from pooling import dual
        retr=eng.retriever;cache={}
        def embed_one(q):
            v,_=dual(retr.embedder,[q])
            cache["mean"]=v[0,0];cache["cls"]=v[1,0];cache["query"]=q
            return cache["mean"]
        def vector_candidates(qvec,k):
            import numpy as np
            require(np.array_equal(qvec,cache["mean"]),"dense query cache mismatch")
            v=cache["cls"] if arm=="H_cls" else cache["mean"]
            return retr.index.get_nns_by_vector(v.tolist(),k)
        retr.embedder.embed_one=embed_one
        retr._vector_candidates=vector_candidates
    if arm=="closed_book":eng.retriever.ready=False
    return eng,capture,titletrace,dict(R.RETRIEVAL_CONFIG),dict(M.CONFIG)

def verify_record(r,q,i,arm,mode,frozen):
    require(r["protocol"]==PROTOCOL and r["frozen_sha256"]==frozen and r["arm"]==arm and r["mode"]==mode and r["index"]==i and r["qid"]==q["qid"] and r["question"]==q["question"].strip(),"record identity")
    require(r["seed"]==derive_seed(PROTOCOL,q["qid"],"R1",FINAL_ROLE),"record seed")
    require(r["seed_trace"][0]["requested_seed"]==r["seed"],"record seed trace")
    require(not SeedController(None,PROTOCOL).verify_trace(r["seed_trace"],require_final=True),"sampler seed audit")
    require(len(r["seed_trace"])==1 and len(r["observer"]["completion_calls"])==1,"one completion")
    require(len(r["observer"]["search_calls"])==(0 if arm=="closed_book" else 1),"search invariant")
    require(r["answer_body"]==C.strip_footer(r["answer"]),"answer body")
    require(r["answer_sha256"]==hashlib.sha256(r["answer"].encode()).hexdigest(),"answer digest")

def run(arm,smoke=False):
    require(arm in ARMS,"arm")
    f=read_frozen();fh=digest(WORK/"FROZEN.json")
    mode="smoke" if smoke else "fresh"
    qs=[{"qid":"smoke-"+str(i),"question":q} for i,q in enumerate(SMOKE)] if smoke else read(WORK/"questions.json")
    run_dir=WORK/"runs"/mode/arm;rec_dir=run_dir/"records";rec_dir.mkdir(parents=True,exist_ok=True)
    done=0
    for i,q in enumerate(qs):
        p=rec_dir/f"{i:04d}.json"
        if not p.exists():break
        verify_record(read(p),q,i,arm,mode,fh);done+=1
    require(len(list(rec_dir.glob("*.json")))==done,"non-prefix record state")
    if done==len(qs):
        if not (run_dir/"COMPLETE.json").exists():
            write(run_dir/"COMPLETE.json",{"records":len(qs),"frozen_sha256":fh,"native_isolation":check_native() if arm in NATIVE else None})
        log("ARM already complete",mode,arm);return
    require(mem_gib()>=4.5,"insufficient RAM before model load")
    cooldown()
    eng,capture,titletrace,rconf,mconf=configure(arm,smoke,run_dir)
    sc=SeedController(eng.llm,PROTOCOL);sc.install()
    obs=ReplicationObserver(eng);obs.install()
    if arm=="closed_book":
        # Observer is still installed to prove no search and exactly one completion.
        require(not eng.retriever.ready,"closed-book retrieval ready")
    native=arm in NATIVE
    write(run_dir/"configuration.json",{"arm":arm,"retrieval":rconf,"engine":mconf,"native_isolation":check_native() if native else None,"index":None if native else ("smoke" if smoke else arm),"resume_prefix":done})
    try:
        for i in range(done,len(qs)):
            q=qs[i];question=q["question"].strip()
            cooldown();eng.new_conversation();eng.retriever.last_diag={}
            capture.clear();titletrace.clear()
            pre=proc_snapshot(throttle=True);sc.begin_question(q["qid"],"R1");obs.begin_question(q["qid"])
            t=time.perf_counter()
            answer=eng.generate_stream(question,lambda _:None)
            wall=time.perf_counter()-t
            trace=sc.end_question(require_final=True);o=obs.end_question()
            problems=sc.verify_trace(trace,require_final=True)
            require(not problems,"seed problems "+str(problems))
            require(len(trace)==len(capture)==len(o["completion_calls"])==1,"unexpected helper/engine count")
            require(o["completion_calls"][0]["stream"] is True,"nonstream completion")
            require(len(o["search_calls"])==(0 if arm=="closed_book" else 1),"unexpected search count")
            require(trace[0]["max_tokens"]==350,"ordinary generation cap")
            body=C.strip_footer(answer)
            # Empty generated answers are retained and scored zero, not retried.
            post=proc_snapshot(throttle=True)
            require(not (throttle()&1),"active undervoltage")
            if native:check_native()
            # A swallowed title search exception must not silently disable the arm.
            if arm=="N_title":
                require(bool(titletrace) and all(t["completed"] for t in titletrace),"title intervention missing or failed")
            r={"protocol":PROTOCOL,"frozen_sha256":fh,"arm":arm,"mode":mode,"index":i,"qid":q["qid"],"question":question,
               "seed":derive_seed(PROTOCOL,q["qid"],"R1",FINAL_ROLE),"seed_trace":trace,
               "answer":answer,"answer_body":body,"answer_sha256":hashlib.sha256(answer.encode()).hexdigest(),
               "engine":capture[0],"observer":o,"title_search":copy.deepcopy(titletrace),"wall_s":wall,"pre":pre,"post":post}
            verify_record(r,q,i,arm,mode,fh)
            p=rec_dir/f"{i:04d}.json";require(not p.exists(),"record overwrite")
            write(p,r)
            log("ANSWER",mode,arm,i+1,"/",len(qs),"seconds",round(wall,2),"temp",thermal())
        write(run_dir/"COMPLETE.json",{"records":len(qs),"frozen_sha256":fh,"native_isolation":check_native() if native else None})
    finally:
        obs.uninstall();sc.uninstall()

if __name__=="__main__":run(sys.argv[1],len(sys.argv)>2 and sys.argv[2]=="smoke")
