#!/usr/bin/env python3
"""Frozen-manifest-gated EXT08 Full vs genuinely native-only generation runner.

One invocation = one fresh process = one (replicate, arm) cell.
No correctness endpoint is computed here. Native-only must already be
inside the amended private user+mount namespace that bind-masks the auxiliary
index/embedder trees before Python starts. In-process probes verify the mask
before import, after load, and after all answers.
"""
from __future__ import annotations
import argparse, copy, datetime as dt, hashlib, importlib.util, json, math, os
import platform, re, statistics, subprocess, sys, threading, time
from pathlib import Path

PROCESS_T0=time.perf_counter()
HERE=Path(__file__).resolve().parent
ROOT=HERE.parent
if str(ROOT) not in sys.path:sys.path.insert(0,str(ROOT))
if str(HERE) not in sys.path:sys.path.insert(0,str(HERE))

PROTOCOL_ID="EXT08-NATIVE-ONLY-DEPLOYMENT-V1"
ARMS=("full","native_only")
REPS=("R1","R2","R3")
CORE_REL="ext_unused_validation_preflight/EXT07_UNUSED_400.jsonl"

def sha(p):
    h=hashlib.sha256()
    with open(p,"rb") as f:
        for b in iter(lambda:f.read(1<<20),b""):h.update(b)
    return h.hexdigest()
def utc():return dt.datetime.now(dt.timezone.utc).isoformat().replace("+00:00","Z")
def jl(p):
    return [json.loads(x) for x in open(p,encoding="utf-8") if x.strip()]
def jj(p):return json.load(open(p,encoding="utf-8"))
def qtext(r):return str(r["question"]).strip()
def atomic_json(p,o):
    p=Path(p);p.parent.mkdir(parents=True,exist_ok=True);tmp=p.with_name(p.name+".tmp."+str(os.getpid()))
    with open(tmp,"w",encoding="utf-8") as f:
        json.dump(o,f,indent=2,ensure_ascii=False,default=_json_default);f.write("\n");f.flush();os.fsync(f.fileno())
    os.replace(tmp,p)
def append_jsonl(p,o):
    p=Path(p);p.parent.mkdir(parents=True,exist_ok=True)
    with open(p,"a",encoding="utf-8") as f:
        f.write(json.dumps(o,ensure_ascii=False,default=_json_default)+"\n");f.flush();os.fsync(f.fileno())
def _json_default(o):
    try:
        import numpy as np
        if isinstance(o,np.ndarray):return o.tolist()
        if isinstance(o,np.generic):return o.item()
    except Exception:pass
    raise TypeError(type(o).__name__)
def record_path(d,i,qid):
    safe=re.sub(r"[^A-Za-z0-9_.-]+","_",str(qid))
    return Path(d)/("%04d_%s.json"%(i,safe))

def proc_snapshot(throttle=True):
    out={"utc":utc(),"monotonic_s":time.perf_counter()}
    try:
        vals={}
        for line in open("/proc/self/status",encoding="utf-8"):
            if ":" in line:
                k,v=line.split(":",1);vals[k]=v.strip()
        def kib(k):
            m=re.match(r"(\d+)",vals.get(k,""));return int(m.group(1)) if m else None
        out.update({"rss_kib":kib("VmRSS"),"hwm_kib":kib("VmHWM"),"vmswap_kib":kib("VmSwap")})
    except Exception as e:out["status_error"]=f"{type(e).__name__}:{e}"
    try:
        x={}
        for line in open("/proc/self/smaps_rollup",encoding="utf-8",errors="ignore"):
            if ":" in line:
                k,v=line.split(":",1);x[k]=v.strip()
        m=re.match(r"(\d+)",x.get("Pss",""));out["pss_kib"]=int(m.group(1)) if m else None
    except Exception as e:out["pss_kib"]=None;out["smaps_error"]=f"{type(e).__name__}:{e}"
    try:
        mi={}
        for line in open("/proc/meminfo",encoding="utf-8"):
            if ":" in line:
                k,v=line.split(":",1);mi[k]=v.strip()
        def mk(k):
            m=re.match(r"(\d+)",mi.get(k,""));return int(m.group(1)) if m else None
        out["mem_available_kib"]=mk("MemAvailable");out["swap_free_kib"]=mk("SwapFree")
    except Exception as e:out["meminfo_error"]=f"{type(e).__name__}:{e}"
    try:
        txt=open("/proc/self/stat",encoding="utf-8").read();tail=txt[txt.rfind(")")+2:].split()
        out.update({"process_minflt":int(tail[7]),"process_majflt":int(tail[9]),
                    "process_utime_ticks":int(tail[11]),"process_stime_ticks":int(tail[12])})
    except Exception as e:out["procstat_error"]=f"{type(e).__name__}:{e}"
    try:
        want={"pgfault","pgmajfault","pswpin","pswpout"};v={}
        for line in open("/proc/vmstat",encoding="utf-8"):
            p=line.split()
            if len(p)==2 and p[0] in want:v[p[0]]=int(p[1])
        out.update({"system_"+k:v.get(k) for k in want})
    except Exception as e:out["vmstat_error"]=f"{type(e).__name__}:{e}"
    try:
        raw=Path("/sys/class/thermal/thermal_zone0/temp").read_text().strip()
        out["temperature_c"]=float(raw)/1000.0
    except Exception:out["temperature_c"]=None
    freqs=[]
    for i in range(os.cpu_count() or 1):
        try:freqs.append(int(Path(f"/sys/devices/system/cpu/cpu{i}/cpufreq/scaling_cur_freq").read_text().strip()))
        except Exception:pass
    out["cpu_freq_khz_mean"]=sum(freqs)/len(freqs) if freqs else None
    out["cpu_freq_khz_min"]=min(freqs) if freqs else None
    out["cpu_freq_khz_max"]=max(freqs) if freqs else None
    if throttle:
        try:
            p=subprocess.run(["vcgencmd","get_throttled"],capture_output=True,text=True,timeout=2)
            m=re.search(r"(0x[0-9a-fA-F]+)",p.stdout);out["throttled_hex"]=m.group(1) if m else None
        except Exception:out["throttled_hex"]=None
    else:out["throttled_hex"]=None
    return out

class ResourceSampler:
    def __init__(self,path,cadence_s=1.0,throttle_every=5):
        self.path=Path(path);self.cadence=float(cadence_s);self.throttle_every=int(throttle_every)
        self.stop_evt=threading.Event();self.thread=None;self.samples=[];self._fh=None
    def start(self):
        self.path.parent.mkdir(parents=True,exist_ok=True);self._fh=open(self.path,"a",encoding="utf-8")
        def run():
            i=0;next_t=time.monotonic()
            while not self.stop_evt.is_set():
                s=proc_snapshot(throttle=(i%self.throttle_every==0));s["sample_index"]=i
                self.samples.append(s);self._fh.write(json.dumps(s,sort_keys=True)+"\n")
                if i%10==0:self._fh.flush()
                i+=1;next_t+=self.cadence
                self.stop_evt.wait(max(0,next_t-time.monotonic()))
        self.thread=threading.Thread(target=run,name="ext08-resource-sampler",daemon=True);self.thread.start()
    def stop(self):
        # Idempotent teardown. The frozen V2B runner called stop() once before
        # ARM_COMPLETE and again in finally; the second call raised ValueError
        # after a scientifically complete cell. V2E changes teardown only.
        if self.thread:
            self.stop_evt.set();self.thread.join(timeout=5);self.thread=None
        if self._fh is not None:
            if not self._fh.closed:
                self._fh.flush();self._fh.close()
            self._fh=None
    def summary(self):
        ss=self.samples
        def vals(k):return [float(x[k]) for x in ss if x.get(k) is not None]
        def q(v,p):
            if not v:return None
            z=sorted(v);pos=(len(z)-1)*p;lo=int(math.floor(pos));hi=int(math.ceil(pos))
            return z[lo] if lo==hi else z[lo]+(z[hi]-z[lo])*(pos-lo)
        out={"samples":len(ss),"cadence_s":self.cadence,"sampled_not_continuous":True}
        for k in ("rss_kib","pss_kib","temperature_c","cpu_freq_khz_mean"):
            v=vals(k);out[k+"_max"]=max(v) if v else None;out[k+"_median"]=statistics.median(v) if v else None
        v=vals("mem_available_kib");out["mem_available_kib_min"]=min(v) if v else None
        v=[x.get("throttled_hex") for x in ss if x.get("throttled_hex") is not None]
        out["throttled_values"]=sorted(set(v))
        if len(ss)>=2:
            a,b=ss[0],ss[-1]
            for k in ("process_minflt","process_majflt","system_pgfault","system_pgmajfault","system_pswpin","system_pswpout","process_utime_ticks","process_stime_ticks"):
                out[k+"_delta"]=(b.get(k)-a.get(k)) if a.get(k) is not None and b.get(k) is not None else None
        return out

def split_footer(answer):
    import common as C
    raw=str(answer or "");m=C._FOOTER.search(raw);body=C.strip_footer(raw)
    return body,("" if m is None else raw[m.start():]),("no_footer" if m is None else "footer_removed")

def verify_manifest(path):
    m=jj(path)
    if m.get("protocol_id")!=PROTOCOL_ID or not m.get("frozen") or not m.get("benchmark_generation_authorized"):
        raise RuntimeError("invalid/unapproved EXT08 manifest")
    protocol_rel=m.get("protocol_file")
    protocol_sha=m.get("protocol_sha256")
    if not protocol_rel or not protocol_sha:
        raise RuntimeError("manifest lacks frozen protocol identity")
    protocol_path=HERE/protocol_rel
    if not protocol_path.is_file() or sha(protocol_path)!=protocol_sha:
        raise RuntimeError("frozen protocol hash mismatch")
    seed_rel=m["execution"].get("seed_assignment_file")
    seed_sha=m["execution"].get("seed_assignment_sha256")
    if not seed_rel or not (HERE/seed_rel).is_file() or sha(HERE/seed_rel)!=seed_sha:
        raise RuntimeError("frozen seed-assignment identity mismatch")
    disk_rel=m["resource"].get("disk_inventory_file")
    disk_sha=m["resource"].get("disk_inventory_sha256")
    if not disk_rel or not (HERE/disk_rel).is_file() or sha(HERE/disk_rel)!=disk_sha:
        raise RuntimeError("frozen disk-inventory identity mismatch")
    spec=importlib.util.find_spec("llama_cpp")
    if spec is None:raise RuntimeError("llama_cpp missing")
    llama=Path(spec.origin).parent/"llama.py"
    required={
      "run_ext08_native_comparison_v2e.py":HERE/"run_ext08_native_comparison_v2e.py",
      "run_ext08_generation_plan_v2e.py":HERE/"run_ext08_generation_plan_v2e.py",
      "seed_control_v3.py":HERE/"seed_control_v3.py",
      "replication_observer.py":HERE/"replication_observer.py",
      "native_only_retriever_ext08_v2.py":HERE/"native_only_retriever_ext08_v2.py",
      "native_only_model_engine_ext08_v2.py":HERE/"native_only_model_engine_ext08_v2.py",
      "native_only_namespace_ext08_v2b.py":HERE/"native_only_namespace_ext08_v2b.py",
      CORE_REL:HERE/CORE_REL,
      "model_engine.py":ROOT/"model_engine.py","retriever.py":ROOT/"retriever.py",
      "archive_registry.py":ROOT/"archive_registry.py","router.py":ROOT/"router.py",
      "deliberate.py":ROOT/"deliberate.py","common.py":HERE/"common.py",
      "llama_cpp/llama.py":llama,
    }
    fails=[]
    for k,p in required.items():
        want=m["file_hashes"].get(k);got=sha(p) if p.exists() else None
        if got!=want:fails.append(f"{k}: {got} != {want}")
    if fails:raise RuntimeError("manifest hash gate:\n  "+"\n  ".join(fails))
    return m

def verify_prefix(core,records_dir,rep,arm):
    done=[]
    for i,row in enumerate(core):
        p=record_path(records_dir,i,row["qid"])
        if not p.exists():
            for j in range(i+1,len(core)):
                if record_path(records_dir,j,core[j]["qid"]).exists():raise RuntimeError("non-prefix resume state")
            break
        r=jj(p)
        if r.get("status")!="complete" or r.get("protocol_id")!=PROTOCOL_ID or r.get("replicate")!=rep or r.get("config")!=arm or str(r.get("qid"))!=str(row["qid"]):
            raise RuntimeError("existing canonical record mismatch "+str(p))
        done.append(str(row["qid"]))
    return done

def main():
    ap=argparse.ArgumentParser()
    ap.add_argument("--replicate",required=True,choices=REPS);ap.add_argument("--config",required=True,choices=ARMS)
    ap.add_argument("--manifest",default=str(HERE/"EXT08_GENERATION_MANIFEST_AUTHORIZED_V2E.json"))
    ap.add_argument("--out-root",default=str(HERE/"ext08_native_comparison_runs_v2b"))
    args=ap.parse_args();m=verify_manifest(args.manifest)
    if args.config not in m["execution"]["order"][args.replicate]:raise RuntimeError("arm not in frozen order")

    core=jl(HERE/CORE_REL)
    if len(core)!=400 or [str(x["qid"]) for x in core]!=m["population"]["ordered_qids"]:raise RuntimeError("population mismatch")
    run_dir=Path(args.out_root)/PROTOCOL_ID/args.replicate/args.config;records=run_dir/"records";records.mkdir(parents=True,exist_ok=True)
    done=verify_prefix(core,records,args.replicate,args.config)
    if len(done)==400:print("already complete",args.replicate,args.config);return 0

    sampler=ResourceSampler(run_dir/"resource_samples.jsonl",cadence_s=m["resource"]["sample_cadence_s"],
                            throttle_every=m["resource"]["throttle_every_samples"])
    sampler.start()
    import_t0=time.perf_counter()
    isolation=None
    if args.config=="native_only":
        from native_only_namespace_ext08_v2b import probe_namespace_isolation
        scratch=Path("/tmp")/"alex_ext08"/PROTOCOL_ID/args.replicate/args.config/str(os.getpid());scratch.mkdir(parents=True,exist_ok=True)
        isolation={"pre_import":probe_namespace_isolation()}
        if isolation["pre_import"].get("pass") is not True:
            raise RuntimeError("native-only namespace isolation failed before engine import")
        import native_only_retriever_ext08_v2 as R
        import native_only_model_engine_ext08_v2 as ME
    else:
        scratch=Path("/tmp")/"alex_ext08"/PROTOCOL_ID/args.replicate/args.config/str(os.getpid());scratch.mkdir(parents=True,exist_ok=True)
        import retriever as R
        import model_engine as ME
    import instrumentation as INSTR
    from seed_control_v3 import SeedController,derive_seed,FINAL_ROLE
    from replication_observer import ReplicationObserver
    import_elapsed=time.perf_counter()-import_t0

    if args.config=="full":
        R.RETRIEVAL_CONFIG["use_epistemic_fusion"]=True
    expected=m["configuration"]["arms"][args.config]["retrieval_config"]
    if dict(R.RETRIEVAL_CONFIG)!=expected:raise RuntimeError("arm config differs from frozen manifest")
    if dict(ME.CONFIG)!=m["configuration"]["engine_config"]:raise RuntimeError("engine config mismatch")
    ME.SESSIONS_DIR=str(scratch/"sessions");INSTR.LOG_FILE=str(run_dir/"engine_queries.jsonl")

    engine_capture=[];orig_log=INSTR.log_query
    def cap(rec):orig_log(rec);engine_capture.append(copy.deepcopy(rec))
    INSTR.log_query=cap

    eng=ME.ModelEngine();load_t0=time.perf_counter();eng.load();load_elapsed=time.perf_counter()-load_t0
    ready_elapsed=time.perf_counter()-PROCESS_T0
    launch_ns=os.environ.get("EXT08_LAUNCH_MONO_NS")
    launcher_to_ready_s=(time.monotonic_ns()-int(launch_ns))/1e9 if launch_ns else None
    if args.config=="native_only":
        from native_only_namespace_ext08_v2b import probe_namespace_isolation
        isolation["post_load"]=probe_namespace_isolation()
        if isolation["post_load"].get("pass") is not True:
            raise RuntimeError("native-only namespace isolation failed after load")

    sc=SeedController(eng.llm,PROTOCOL_ID);sc.install();obs=ReplicationObserver(eng);obs.install()
    run_meta={"protocol_id":PROTOCOL_ID,"replicate":args.replicate,"config":args.config,"pid":os.getpid(),
              "utc_process_start":utc(),"python":sys.version,"platform":platform.platform(),
              "manifest_sha256":sha(args.manifest),"population_sha256":sha(HERE/CORE_REL),
              "arm_import_elapsed_s":import_elapsed,"engine_load_elapsed_s":load_elapsed,
              "main_entry_to_engine_ready_s":ready_elapsed,"launcher_to_engine_ready_s":launcher_to_ready_s,
              "warmup":"component-internal load warmups only; no benchmark-generation warmup",
              "retrieval_config":dict(R.RETRIEVAL_CONFIG),"engine_config":dict(ME.CONFIG),
              "dependency_isolation":isolation,"resume_completed_prefix":len(done)}
    atomic_json(run_dir/"run_meta.json",run_meta)
    print(f"{args.replicate} {args.config}: {len(done)} done, {400-len(done)} to run; load={load_elapsed:.2f}s",flush=True)

    try:
        for i in range(len(done),400):
            row=core[i];qid=str(row["qid"]);question=qtext(row)
            expected_seed=derive_seed(PROTOCOL_ID,qid,args.replicate,FINAL_ROLE)
            eng.new_conversation();engine_capture[:]=[];pre=proc_snapshot(throttle=True)
            append_jsonl(run_dir/"attempts.jsonl",{"event":"start","utc":utc(),"manifest_index":i,"qid":qid,
                         "replicate":args.replicate,"config":args.config,"expected_final_seed":expected_seed,"resource_pre":pre})
            answer=None;trace=[];odata=None
            sc.begin_question(qid,args.replicate);obs.begin_question(qid);chunks=[];t0=time.perf_counter()
            try:
                answer=eng.generate_stream(question,lambda p:chunks.append(p));wall=time.perf_counter()-t0
                trace=sc.end_question(require_final=True);odata=obs.end_question()
                probs=sc.verify_trace(trace,require_final=True)
                if probs:raise RuntimeError("seed trace: "+" | ".join(probs))
                final=sc.final_entry(trace)
                if final is None or final["requested_seed"]!=expected_seed:raise RuntimeError("final seed mismatch")
                if len(engine_capture)!=1:raise RuntimeError("engine log count "+str(len(engine_capture)))
                calls=odata.get("completion_calls") or []
                if len(calls)!=len(trace):raise RuntimeError("observer/seed completion count mismatch")
                tb={int(x["call_index"]):x for x in trace}
                for c in calls:
                    s=tb[int(c["call_index"])];c["seed_role"]=s["role"];c["requested_seed"]=s["requested_seed"]
                finals=[c for c in calls if c.get("seed_role")==FINAL_ROLE]
                if len(finals)!=1 or finals[0].get("stream") is not True:raise RuntimeError("observer final-answer invariant")
                body,footer,extract=split_footer(answer)
                if not body.strip():raise RuntimeError("empty body")
                post=proc_snapshot(throttle=True);erec=copy.deepcopy(engine_capture[0])
                record={
                  "protocol_id":PROTOCOL_ID,"status":"complete","utc_complete":utc(),
                  "manifest_index":i,"qid":qid,"source":row.get("source"),"replicate":args.replicate,"config":args.config,
                  "question":question,"accepted_aliases":row.get("answers"),
                  "seed":{"expected_final_seed":expected_seed,"trace":trace},
                  "answer":{"full":answer,"body":body,"footer":footer,"footer_status":extract,
                            "full_sha256":hashlib.sha256(answer.encode()).hexdigest(),
                            "body_sha256":hashlib.sha256(body.encode()).hexdigest()},
                  "timing":{"harness_generate_stream_wall_s":wall,
                            "engine_total_s":erec.get("total_time"),"engine_search_s":erec.get("search_time"),
                            "engine_decode_s":erec.get("decode_time"),"time_to_first_visible_s":erec.get("time_to_first_token")},
                  "completion_accounting":{"total_calls":len(trace),
                    "helper_calls":sum(str(x.get("role","")).startswith("helper_") for x in trace),
                    "final_answer_calls":sum(x.get("role")==FINAL_ROLE for x in trace)},
                  "engine_record_raw":erec,"prompt":{"messages":copy.deepcopy(finals[0].get("messages"))},
                  "retrieval_observer":odata,"resource_boundary":{"pre":pre,"post":post},
                }
                p=record_path(records,i,qid)
                if p.exists():raise RuntimeError("refusing overwrite "+str(p))
                atomic_json(p,record)
                append_jsonl(run_dir/"attempts.jsonl",{"event":"complete","utc":utc(),"manifest_index":i,"qid":qid,
                             "record_file":p.name,"record_sha256":sha(p),"wall_s":wall})
                print(f"{args.replicate}/{args.config} {i+1:03d}/400 {qid} {wall:.2f}s",flush=True)
            except Exception as e:
                try:
                    if not trace:trace=sc.end_question(require_final=False)
                except Exception:pass
                try:
                    if odata is None:odata=obs.end_question()
                except Exception:pass
                append_jsonl(run_dir/"attempts.jsonl",{"event":"failure","utc":utc(),"manifest_index":i,"qid":qid,
                             "error":f"{type(e).__name__}: {e}","partial_seed_trace":trace,
                             "partial_engine_records":copy.deepcopy(engine_capture),"resource_post":proc_snapshot(throttle=True)})
                raise
        if args.config=="native_only":
            from native_only_namespace_ext08_v2b import probe_namespace_isolation
            isolation["post_answers"]=probe_namespace_isolation()
            if isolation["post_answers"].get("pass") is not True:
                raise RuntimeError("native-only namespace isolation failed after answers")
        sampler.stop()
        complete={"protocol_id":PROTOCOL_ID,"replicate":args.replicate,"config":args.config,"records":400,
                  "resource_sampler":sampler.summary(),"dependency_isolation":isolation,"utc":utc()}
        atomic_json(run_dir/"ARM_COMPLETE.json",complete)
        print("ARM_COMPLETE",args.replicate,args.config,flush=True)
    finally:
        sampler.stop()
        try:obs.uninstall()
        except Exception:pass
        try:sc.uninstall()
        except Exception:pass
    return 0
if __name__=="__main__":raise SystemExit(main())
