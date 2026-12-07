#!/usr/bin/env python3
"""Run the focused EXT09 queue once, fail closed, resume from validated checkpoints."""
from util import *
import fcntl, traceback, signal

def stage(name,cmd):
    write(WORK/"STATUS.json",{"state":"RUNNING","stage":name,"pid":os.getpid(),"utc":time.strftime("%Y-%m-%dT%H:%M:%SZ",time.gmtime())})
    log("\n=== STAGE",name,"===")
    subprocess.run(cmd,check=True)
    log("STAGE PASS",name)

def arm_cmd(arm,smoke):
    cmd=[sys.executable,"-u",str(HERE/"arm.py"),arm]+(["smoke"] if smoke else [])
    if arm not in NATIVE:return cmd
    empty=WORK/"empty_mask";empty.mkdir(exist_ok=True)
    require(not any(empty.iterdir()),"empty mask directory not empty")
    targets=[DATA/"index",DATA/"models/embed",WORK/"indexes",WORK/"smoke_indexes",WORK/"vectors"]
    for p in targets[2:]:p.mkdir(exist_ok=True)
    require(all(p.is_dir() for p in targets),"namespace targets missing")
    shell='set -eu\nempty="$1"; host="$2"; shift 2\nfor i in 1 2 3 4 5; do mount --bind "$empty" "$1"; shift; done\nexport EXT08_AUX_NAMESPACE=1 EXT08_HOST_MNT_NS="$host"\nexec "$@"'
    return ["unshare","--user","--map-root-user","--mount","--propagation","private","sh","-c",shell,"ext09-ns",str(empty),os.readlink("/proc/self/ns/mnt"),*map(str,targets),*cmd]

def py(name,*args):return [sys.executable,"-u",str(HERE/name),*args]
def main():
    require(os.path.ismount(DATA.parent),"external SSD not mounted")
    WORK.mkdir(parents=True,exist_ok=True)
    # exFAT advisory lock support can differ; keep the lock on the local root fs.
    lock=HISTORY/".ext09_b_queue.lock"
    with lock.open("a") as f:
        try:fcntl.flock(f,fcntl.LOCK_EX|fcntl.LOCK_NB)
        except BlockingIOError:raise SystemExit("EXT09 queue already running")
        try:
            stage("prepare",py("prepare.py"))
            if (WORK/"FINAL_RESULTS.json").exists() and (WORK/"DONE.json").exists():
                d=read(WORK/"DONE.json")
                require(d["results_sha256"]==digest(WORK/"FINAL_RESULTS.json"),"completion digest")
                log("Already complete",WORK/"FINAL_RESULTS.json");return
            z=read_frozen()
            for mode in ("mean","cls"):stage("smoke-index-"+mode,py("pooling.py","build",mode,"smoke"))
            for a in ARMS:stage("smoke-arm-"+a,arm_cmd(a,True))
            stage("encode-all-passages",py("pooling.py","encode"))
            for mode in ("mean","cls"):stage("build-index-"+mode,py("pooling.py","build",mode))
            stage("matched-dense-retrieval",py("pooling.py","exact"))
            for a in z["order"]["R1"]:stage("fresh-"+a,arm_cmd(a,False))
            stage("final-analysis",py("analyse.py"))
            d={"state":"COMPLETE","results_sha256":digest(WORK/"FINAL_RESULTS.json"),"frozen_sha256":digest(WORK/"FROZEN.json"),"records":2000,"dense_questions":800}
            write(WORK/"DONE.json",d);write(WORK/"STATUS.json",d)
            log("EXT09 COMPLETE",json.dumps(d))
        except BaseException as e:
            try:
                status=read(WORK/"STATUS.json") if (WORK/"STATUS.json").exists() else {}
                write(WORK/"STATUS.json",{"state":"FAILED","stage":status.get("stage"),"error_type":type(e).__name__,"error":str(e),"pid":os.getpid()})
            except Exception:pass
            traceback.print_exc();raise
if __name__=="__main__":main()
