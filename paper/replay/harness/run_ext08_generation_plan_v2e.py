#!/usr/bin/env python3
from __future__ import annotations
import argparse,hashlib,json,os,re,subprocess,sys,time
from pathlib import Path
HERE=Path(__file__).resolve().parent
PROTOCOL="EXT08-NATIVE-ONLY-DEPLOYMENT-V1"
ORDER={"R1":["full","native_only"],"R2":["native_only","full"],"R3":["native_only","full"]}

def sha(p):
    h=hashlib.sha256()
    with open(p,"rb") as f:
        for b in iter(lambda:f.read(1<<20),b""):h.update(b)
    return h.hexdigest()
def append_jsonl(p,o):
    with open(p,"a",encoding="utf-8") as f:
        f.write(json.dumps(o,sort_keys=True)+"\n");f.flush();os.fsync(f.fileno())


def _record_path(records_dir,i,qid):
    safe=re.sub(r"[^A-Za-z0-9_.-]+","_",str(qid))
    return records_dir/("%04d_%s.json"%(i,safe))

def _validate_existing_complete(out_root,rep,arm):
    run_dir=Path(out_root)/PROTOCOL/rep/arm
    comp=run_dir/"ARM_COMPLETE.json"
    if not comp.is_file():
        return False
    c=json.load(open(comp,encoding="utf-8"))
    if (c.get("protocol_id")!=PROTOCOL or c.get("replicate")!=rep
        or c.get("config")!=arm or c.get("records")!=400):
        raise RuntimeError(f"invalid existing ARM_COMPLETE {rep}/{arm}")
    core=[json.loads(x) for x in open(
        HERE/"ext_unused_validation_preflight/EXT07_UNUSED_400.jsonl",
        encoding="utf-8") if x.strip()]
    if len(core)!=400:
        raise RuntimeError("population size changed while validating completed cell")
    records=run_dir/"records"
    for i,row in enumerate(core):
        p=_record_path(records,i,row["qid"])
        if not p.is_file():
            raise RuntimeError(f"ARM_COMPLETE exists but canonical record missing: {p}")
        z=json.load(open(p,encoding="utf-8"))
        if (z.get("status")!="complete" or z.get("protocol_id")!=PROTOCOL
            or z.get("replicate")!=rep or z.get("config")!=arm
            or z.get("manifest_index")!=i or str(z.get("qid"))!=str(row["qid"])):
            raise RuntimeError(f"completed-cell record identity mismatch: {p}")
    return True

def main():
    ap=argparse.ArgumentParser();ap.add_argument("--manifest",default=str(HERE/"EXT08_GENERATION_MANIFEST_AUTHORIZED_V2E.json"));ap.add_argument("--out-root",default=str(HERE/"ext08_native_comparison_runs_v2b"));ap.add_argument("--replicate",choices=("R1","R2","R3","all"),default="all");a=ap.parse_args()
    m=json.load(open(a.manifest,encoding="utf-8"))
    if m.get("protocol_id")!=PROTOCOL or not m.get("benchmark_generation_authorized"):raise SystemExit("generation not authorized")
    if m["execution"]["order"]!=ORDER:raise SystemExit("order mismatch")
    if m["file_hashes"]["run_ext08_generation_plan_v2e.py"]!=sha(__file__):raise SystemExit("plan hash mismatch")
    from native_only_namespace_ext08_v2b import build_namespace_command,host_auxiliary_status,host_status_pass
    checks=HERE/"EXT08_V2B_HOST_ISOLATION_CHECKS.jsonl"
    reps=("R1","R2","R3") if a.replicate=="all" else (a.replicate,)
    env=os.environ.copy();pp=[str(HERE.parent),str(HERE)];inh=env.get("PYTHONPATH","")
    if inh:pp.extend(x for x in inh.split(os.pathsep) if x and x not in pp)
    env["PYTHONPATH"]=os.pathsep.join(pp)
    for rep in reps:
        for arm in ORDER[rep]:
            if _validate_existing_complete(a.out_root,rep,arm):
                print(f"SKIP_EXISTING_COMPLETE {rep} {arm}",flush=True)
                continue
            before=host_auxiliary_status()
            if not host_status_pass(before):raise RuntimeError(f"host auxiliary files missing before {rep}/{arm}: {before}")
            base=[sys.executable,str(HERE/"run_ext08_native_comparison_v2e.py"),"--replicate",rep,"--config",arm,"--manifest",a.manifest,"--out-root",a.out_root]
            if arm=="native_only":
                empty=Path("/tmp")/"alex_ext08_generation_masks"/rep/str(os.getpid());cmd=build_namespace_command(base,empty)
            else:cmd=base
            env["EXT08_LAUNCH_MONO_NS"]=str(time.monotonic_ns())
            print("="*78);print("STARTING FRESH PROCESS:"," ".join(cmd));print("="*78,flush=True)
            rc=subprocess.call(cmd,cwd=HERE,env=env)
            after=host_auxiliary_status()
            append_jsonl(checks,{"replicate":rep,"arm":arm,"returncode":rc,"host_auxiliary_before":before,"host_auxiliary_after":after,"host_auxiliary_intact_before":host_status_pass(before),"host_auxiliary_intact_after":host_status_pass(after)})
            if not host_status_pass(after):raise RuntimeError(f"host auxiliary files changed/missing after {rep}/{arm}: {after}")
            if rc:return rc
    print("ALL EXT08 V2E FROZEN CELLS COMPLETE");return 0
if __name__=="__main__":raise SystemExit(main())
