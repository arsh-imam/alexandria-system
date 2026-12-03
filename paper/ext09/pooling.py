"""Checkpointed dual-pooling corpus build and matched retrieval diagnostic."""
from util import *
import numpy as np
from embedder import AlignedEmbedder
from annoy import AnnoyIndex
import common as C

def dual(e,texts):
    enc=e.tok.encode_batch(list(texts))
    ids=np.array([x.ids for x in enc],dtype=np.int64)
    mask=np.array([x.attention_mask for x in enc],dtype=np.int64)
    feeds={"input_ids":ids,"attention_mask":mask}
    if "token_type_ids" in e.input_names:feeds["token_type_ids"]=np.zeros_like(ids)
    h=e.sess.run(None,feeds)[0]
    require(h.shape==(len(texts),128,DIM),"unexpected ONNX output shape")
    v=np.stack([h.mean(axis=1),h[:,0,:]])
    v=(v/np.maximum(np.linalg.norm(v,axis=2,keepdims=True),1e-9)).astype(np.float32)
    require(np.isfinite(v).all(),"nonfinite embeddings")
    require(np.max(np.abs(np.linalg.norm(v,axis=2)-1))<1e-4,"nonunit vectors")
    return v,mask.sum(axis=1)

def checkpoint(i):
    return WORK/"vectors"/f"{i:07d}.npy"

def chunks():
    for i in range(0,N,SHARD):
        p=checkpoint(i)
        m=read(p.with_suffix(".json"))
        require(m["start"]==i and m["end"]==min(i+SHARD,N) and m["sha256"]==digest(p),"embedding checkpoint mismatch "+str(i))
        x=np.load(p,mmap_mode="r",allow_pickle=False)
        require(x.shape==(2,min(SHARD,N-i),DIM) and x.dtype==np.float32,"embedding checkpoint shape")
        yield i,x

def save_arr(p,v):
    p.parent.mkdir(parents=True,exist_ok=True)
    t=p.with_suffix(".tmp")
    with t.open("wb") as f:
        np.save(f,v,allow_pickle=False);f.flush();os.fsync(f.fileno())
    os.replace(t,p)

def encode():
    read_frozen();check_space()
    e=AlignedEmbedder()
    historical=np.load(DATA/"index/vectors.npy",mmap_mode="r",allow_pickle=False)
    require(historical.shape==(N,DIM) and historical.dtype==np.float32,"old vector shape")
    c=db();start=time.monotonic()
    with (DATA/"index/passages.jsonl").open(encoding="utf-8") as f:
        for i in range(0,N,SHARD):
            end=min(i+SHARD,N);p=checkpoint(i);meta=p.with_suffix(".json")
            batch=[json.loads(next(f)) for _ in range(end-i)]
            if meta.exists():
                m=read(meta)
                require(p.exists() and m["start"]==i and m["end"]==end and m["sha256"]==digest(p),"bad checkpoint "+str(i))
                continue
            # Compare all stored passage identities, not just sampled rows.
            dbrows=c.execute("SELECT id,title,text,source FROM passages WHERE id>=? AND id<? ORDER BY id",(i,end)).fetchall()
            require(len(dbrows)==len(batch) and all(row==(i+j,r["title"],r["text"],r["source"]) for j,(r,row) in enumerate(zip(batch,dbrows))),"JSONL/SQLite alignment")
            v=np.empty((2,end-i,DIM),np.float32)
            for j in range(0,len(batch),BATCH):
                if j%128==0:cooldown()
                x,_=dual(e,[r["text"] for r in batch[j:j+BATCH]])
                v[:,j:j+x.shape[1],:]=x
            cos=np.sum(v[0]*historical[i:end],axis=1)
            require(np.isfinite(cos).all(),"old vector cosines nonfinite")
            save_arr(p,v)
            write(meta,{"start":i,"end":end,"sha256":digest(p),"old_mean_cosine_mean":float(cos.mean()),"old_mean_cosine_min":float(cos.min()),"elapsed_s":time.monotonic()-start})
            log("EMBED",end,"/",N,"temp",thermal(),"old mean cosine",round(float(cos.mean()),6))
        require(not f.readline(),"unexpected extra JSONL rows")
    c.close()
    write(WORK/"EMBED_COMPLETE.json",{"passages":N,"shards":len(range(0,N,SHARD)),"poolings":["mean","cls"]})

def index_path(mode,smoke=False):
    return WORK/("smoke_indexes" if smoke else "indexes")/(mode+".ann")
def build(mode,smoke=False):
    read_frozen();check_space();cooldown()
    p=index_path(mode,smoke);m=p.with_suffix(".json")
    n=256 if smoke else N
    if m.exists():
        r=read(m);require(r["sha256"]==digest(p) and r["n"]==n and r["trees"]==50,"index checkpoint")
        log("INDEX already verified",mode,smoke);return
    require(mem_gib()>=4.5,"insufficient RAM before index construction")
    p.parent.mkdir(parents=True,exist_ok=True)
    tmp=p.with_suffix(".partial")
    if tmp.exists():tmp.unlink()
    a=AnnoyIndex(DIM,"angular");a.set_seed(SEED)
    require(a.on_disk_build(str(tmp)) is True,"Annoy on-disk build unavailable")
    if smoke:
        c=db();texts=[r[0] for r in c.execute("SELECT text FROM passages ORDER BY id LIMIT 256")];c.close()
        e=AlignedEmbedder()
        xx=[]
        for j in range(0,n,BATCH):
            v,_=dual(e,texts[j:j+BATCH]);xx.append(v[0 if mode=="mean" else 1])
        vv=np.concatenate(xx)
        for j,x in enumerate(vv):a.add_item(j,x.tolist())
        del e,vv,xx
    else:
        require(read(WORK/"EMBED_COMPLETE.json")["passages"]==N,"embedding incomplete")
        for i,x in chunks():
            for j,v in enumerate(x[0 if mode=="mean" else 1]):a.add_item(i+j,v.tolist())
            if i//SHARD%40==0:cooldown();log("INDEX ADD",mode,i,"/",N)
    require(a.get_n_items()==n,"index item count")
    log("INDEX BUILD",mode,n)
    require(a.build(50,n_jobs=1) is True,"Annoy build failed")
    a.unload();del a
    os.replace(tmp,p)
    a=AnnoyIndex(DIM,"angular");require(a.load(str(p),prefault=False) is True,"index load failed")
    require(a.get_n_items()==n and a.get_n_trees()>=50,"index structure")
    require(0 in a.get_nns_by_item(0,5),"index self-neighbor smoke")
    a.unload()
    write(m,{"n":n,"trees":50,"seed":SEED,"n_jobs":1,"sha256":digest(p),"bytes":p.stat().st_size})
    log("INDEX COMPLETE",mode,p.stat().st_size)

def alias_rank(c,ids,aliases):
    if not ids:return 0
    d={r[0]:r[1] for r in c.execute("SELECT id,text FROM passages WHERE id IN ("+",".join("?" for _ in ids)+")",ids)}
    require(set(d)==set(ids),"retrieval passage coverage")
    for k,p in enumerate(ids,1):
        if C.contains(d[p],aliases):return k
    return 0

def top(s,ids,k):
    # Exact deterministic tie-breaking by ascending passage id.
    if len(s)>k:
        threshold=np.partition(s,len(s)-k)[len(s)-k]
        above=np.flatnonzero(s>threshold)
        tied=np.flatnonzero(s==threshold)
        tied=tied[np.argsort(ids[tied],kind="stable")[:k-len(above)]]
        ix=np.concatenate([above,tied])
    else:ix=np.arange(len(s))
    order=np.lexsort((ids[ix],-s[ix]))
    return s[ix[order]],ids[ix[order]]

def exact():
    z=read_frozen();check_space()
    dest=WORK/"dense_retrieval.json"
    if dest.exists():
        v=read(dest);require(v["frozen_sha256"]==digest(WORK/"FROZEN.json") and len(v["rows"])==800,"dense checkpoint")
        log("DENSE already complete");return
    q=read(WORK/"previous_questions.json")+read(WORK/"questions.json")
    require(len(q)==800 and len({r["qid"] for r in q})==800,"dense query coverage")
    e=AlignedEmbedder();x=[];lens=[]
    for i in range(0,len(q),BATCH):
        a,b=dual(e,[r["question"].strip() for r in q[i:i+BATCH]]);x.append(a);lens.extend(map(int,b))
    queries=np.concatenate(x,axis=1);del e,x
    bests=[[ (np.empty(0,np.float32),np.empty(0,np.int64)) for _ in q] for _ in range(2)]
    for i,x in chunks():
        ids=np.arange(i,i+x.shape[1],dtype=np.int64)
        for mode in range(2):
            s=x[mode]@queries[mode].T
            for j in range(len(q)):
                a,b=top(s[:,j],ids,15);sa,sb=bests[mode][j]
                bests[mode][j]=top(np.r_[sa,a],np.r_[sb,b],15)
        if i//SHARD%20==0:cooldown();log("EXACT",i,"/",N)
    indexes={}
    for name,p in (("mean",index_path("mean")),("cls",index_path("cls")),("historical",DATA/"index/passages.ann")):
        a=AnnoyIndex(DIM,"angular");require(a.load(str(p),prefault=False) is True,"load "+name);require(a.get_n_items()==N,"dense item count")
        indexes[name]=a
    c=db();results=[]
    for i,r in enumerate(q):
        out={"qid":r["qid"],"source":r["source"],"population":"previous" if i<400 else "fresh","query_tokens":lens[i],"s_pop":r.get("s_pop"),"rank":{},"ids":{}}
        for mode,name in enumerate(("mean","cls")):
            exact_ids=bests[mode][i][1].tolist()
            ann_ids=indexes[name].get_nns_by_vector(queries[mode,i].tolist(),15)
            for key,ids in ((name+"_exact",exact_ids),(name+"_ann",ann_ids)):
                require(len(ids)==15 and len(set(ids))==15,"dense result count")
                out["ids"][key]=ids;out["rank"][key]=alias_rank(c,ids,r["answers"])
        ids=indexes["historical"].get_nns_by_vector(queries[0,i].tolist(),15)
        out["ids"]["historical_ann"]=ids;out["rank"]["historical_ann"]=alias_rank(c,ids,r["answers"])
        results.append(out)
    c.close()
    write(dest,{"frozen_sha256":digest(WORK/"FROZEN.json"),"rows":results,"definition":"whole-token alias in stored passage text, not passage relevance; exact cosine scan and matched Annoy default search; historical Annoy diagnostic only"})
    log("DENSE COMPLETE",len(results))

if __name__=="__main__":
    if sys.argv[1]=="encode":encode()
    elif sys.argv[1]=="exact":exact()
    elif sys.argv[1]=="build":build(sys.argv[2],len(sys.argv)>3 and sys.argv[3]=="smoke")
    else:raise RuntimeError("unknown stage")
