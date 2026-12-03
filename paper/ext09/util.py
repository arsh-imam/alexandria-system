"""EXT09 private campaign helpers; no network or model calls at import."""
import csv, hashlib, json, os, random, re, shutil, statistics, subprocess, sys, time
from pathlib import Path
HERE=Path(__file__).resolve().parent
REPO=HERE.parent.parent
DATA=Path("/media/pi/KINGSTON/local_ai")
HISTORY=Path.home()/"local_ai_project/alex_eval"
WORK=DATA.parent/"ALEXANDRIA_EXT09_V1_PRIVATE"
N=2028337
BATCH=4
SHARD=2048
DIM=384
SEED=20261203
PROTOCOL="EXT09-POOLING-NATIVE-TITLE-FRESH-V1"
ARMS=("H_original","H_mean","H_cls","N_original","N_title","N_expanded","closed_book")
REPS=("R1","R2")
NATIVE=ARMS[3:]
SMOKE=("What is Raspberry Pi?", "Who wrote the novel Pride and Prejudice?")
for p in (REPO/"src",REPO/"evaluation",REPO/"paper/replay/harness"):
    sys.path.insert(0,str(p))
def require(ok,msg):
    if not ok: raise RuntimeError(msg)
def digest(p,method="sha256"):
    h=hashlib.new(method)
    with Path(p).open("rb") as f:
        for b in iter(lambda:f.read(4<<20),b""): h.update(b)
    return h.hexdigest()
def read(p): return json.loads(Path(p).read_text(encoding="utf-8"))
def rows(p):
    with Path(p).open(encoding="utf-8") as f:
        for line in f:
            if line.strip(): yield json.loads(line)
def convert(x):
    if hasattr(x,"tolist"): return x.tolist()
    if hasattr(x,"item"): return x.item()
    raise TypeError(type(x).__name__)
def write(p,obj):
    p=Path(p);p.parent.mkdir(parents=True,exist_ok=True)
    tmp=p.with_name(p.name+".tmp."+str(os.getpid()))
    with tmp.open("w",encoding="utf-8") as f:
        json.dump(obj,f,indent=2,sort_keys=True,ensure_ascii=False,allow_nan=False,default=convert)
        f.write("\n");f.flush();os.fsync(f.fileno())
    os.replace(tmp,p)
def log(*a): print(*a,flush=True)
def read_frozen():
    p=WORK/"FROZEN.json"; h=(WORK/"FROZEN.sha256").read_text().strip()
    require(digest(p)==h,"frozen protocol digest")
    z=read(p)
    require(z["protocol"]==PROTOCOL and z["arms"]==list(ARMS) and z["replicates"]==list(REPS),"protocol identity")
    require(digest(WORK/"questions.json")==z["questions_sha256"],"fresh manifest digest")
    require(digest(WORK/"previous_questions.json")==z["previous_questions_sha256"],"old manifest digest")
    require(all(digest(REPO/k)==v for k,v in z["campaign_sources"].items()),"campaign source identity")
    return z
def thermal():
    return float(Path("/sys/class/thermal/thermal_zone0/temp").read_text())/1000
def throttle():
    s=subprocess.check_output(["vcgencmd","get_throttled"],text=True,timeout=5)
    return int(s.strip().split("=")[-1],16)
def cooldown(limit=72,trigger=78):
    t=thermal(); require(not (throttle()&1),"active undervoltage")
    if t<trigger:return
    log("Cooling outside measured response: ",t)
    for _ in range(60):
        time.sleep(15)
        require(not (throttle()&1),"active undervoltage")
        if thermal()<=limit:return
    raise RuntimeError("cooling threshold not reached in 15 min")
def mem_gib():
    return int(re.search(r"^MemAvailable:\s+(\d+)",Path("/proc/meminfo").read_text(),re.M).group(1))/2**20
def check_space():
    require(shutil.disk_usage(WORK).free>=40*2**30,"at least 40 GiB free on external SSD required")
def db():
    import sqlite3
    p=DATA/"index/passages.db"
    wal=Path(str(p)+"-wal")
    require(not wal.exists() or wal.stat().st_size==0,"database has pending WAL")
    c=sqlite3.connect(p.resolve().as_uri()+"?mode=ro&immutable=1",uri=True)
    c.execute("PRAGMA query_only=ON")
    return c
def summary(xs):
    xs=list(xs)
    return {"n":len(xs),"mean":statistics.mean(xs),"median":statistics.median(xs)} if xs else {"n":0,"mean":None,"median":None}
def rng(tag):
    return random.Random(int.from_bytes(hashlib.blake2b((str(SEED)+"|"+tag).encode(),digest_size=8).digest(),"big"))
def paired_ranges(v):
    # v maps source -> question-level means. Equal 200/200 source weights.
    rr=rng("bootstrap")
    res={}
    for name,groups in (("all",list(v.values())),*((k,[a]) for k,a in v.items())):
        point=statistics.mean(x for g in groups for x in g)
        samples=[]
        n=sum(map(len,groups))
        for _ in range(10000):
            samples.append(sum(sum(rr.choice(g) for _ in g) for g in groups)/n)
        samples.sort()
        res[name]={"n_questions":n,"difference":point,"empirical_range":[samples[250],samples[9750]],
                   "higher":sum(x>1e-12 for g in groups for x in g),"lower":sum(x< -1e-12 for g in groups for x in g),
                   "tied":sum(abs(x)<=1e-12 for g in groups for x in g)}
    return res
