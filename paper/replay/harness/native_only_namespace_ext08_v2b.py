"""EXT08 V2B process-private auxiliary isolation via user+mount namespace.

No ALEXANDRIA runtime imports. The launcher uses unshare(1) to enter a fresh
user+mount namespace, then bind-masks the entire auxiliary index and embedder
directories with empty directories before Python starts.
"""
from __future__ import annotations
import os
from pathlib import Path

INDEX_DIR="/media/pi/KINGSTON/local_ai/index"
EMBED_DIR="/media/pi/KINGSTON/local_ai/models/embed"
INDEX_MARKERS=("passages.ann","passages.db")
EMBED_MARKERS=("model.onnx","tokenizer.json")
FORBIDDEN_PREFIXES=(INDEX_DIR,EMBED_DIR)

def _ns_link(pid,name):
    try:return os.readlink(f"/proc/{pid}/ns/{name}")
    except Exception:return None

def _mountpoints():
    rows=[]
    try:
        for line in open("/proc/self/mountinfo",encoding="utf-8",errors="ignore"):
            parts=line.rstrip("\n").split()
            if len(parts)>=5:
                rows.append({"mount_id":parts[0],"parent_id":parts[1],"mountpoint":parts[4],"raw":line.rstrip("\n")})
    except Exception:pass
    return rows

def forbidden_fd_map_hits():
    hits=[]
    try:
        for n in os.listdir("/proc/self/fd"):
            try:t=os.readlink("/proc/self/fd/"+n)
            except Exception:continue
            if any(t.startswith(p) for p in FORBIDDEN_PREFIXES):hits.append({"kind":"fd","target":t})
    except Exception:pass
    try:
        for line in open("/proc/self/maps",encoding="utf-8",errors="ignore"):
            if any(p in line for p in FORBIDDEN_PREFIXES):hits.append({"kind":"map","target":line.strip()})
    except Exception:pass
    return hits

def probe_namespace_isolation():
    mps={r["mountpoint"] for r in _mountpoints()}
    rows=[]
    for target,markers in ((INDEX_DIR,INDEX_MARKERS),(EMBED_DIR,EMBED_MARKERS)):
        p=Path(target)
        try:
            entries=sorted(x.name for x in p.iterdir());err=None
        except Exception as e:
            entries=None;err=f"{type(e).__name__}:{e}"
        marker_vis={m:(p/m).exists() for m in markers}
        rows.append({
            "target":target,"exists":p.is_dir(),"entries":entries,
            "entries_count":None if entries is None else len(entries),
            "marker_visible":marker_vis,"is_mountpoint":target in mps,
            "empty_mask_visible":entries==[],"error":err,
        })
    self_mnt=_ns_link("self","mnt");pid1_mnt=_ns_link("1","mnt")
    recorded_host_mnt=os.environ.get("EXT08_HOST_MNT_NS")
    hits=forbidden_fd_map_hits()
    ok=(os.environ.get("EXT08_AUX_NAMESPACE")=="1"
        and bool(self_mnt and recorded_host_mnt and self_mnt!=recorded_host_mnt)
        and all(r["exists"] and r["is_mountpoint"] and r["empty_mask_visible"] and not any(r["marker_visible"].values()) for r in rows)
        and not hits)
    return {
        "mechanism":"user_mount_namespace_bind_mask",
        "env_marker":os.environ.get("EXT08_AUX_NAMESPACE"),
        "self_mount_namespace":self_mnt,"pid1_mount_namespace":pid1_mnt,
        "recorded_host_mount_namespace":recorded_host_mnt,
        "distinct_from_recorded_host":bool(self_mnt and recorded_host_mnt and self_mnt!=recorded_host_mnt),
        "pid1_namespace_readable":pid1_mnt is not None,
        "targets":rows,"forbidden_fd_map_hits":hits,"pass":ok,
    }

def host_auxiliary_status():
    return {
        "index_dir_exists":Path(INDEX_DIR).is_dir(),
        "index_ann_exists":Path(INDEX_DIR,"passages.ann").is_file(),
        "index_db_exists":Path(INDEX_DIR,"passages.db").is_file(),
        "embed_dir_exists":Path(EMBED_DIR).is_dir(),
        "embed_model_exists":Path(EMBED_DIR,"model.onnx").is_file(),
        "embed_tokenizer_exists":Path(EMBED_DIR,"tokenizer.json").is_file(),
    }

def host_status_pass(s):
    return all(bool(s.get(k)) for k in (
        "index_dir_exists","index_ann_exists","index_db_exists",
        "embed_dir_exists","embed_model_exists","embed_tokenizer_exists"))

def build_namespace_command(base_cmd,empty_root):
    host_mnt=_ns_link("self","mnt")
    if not host_mnt:raise RuntimeError("cannot read launcher mount namespace identity")
    empty_root=Path(empty_root);eidx=empty_root/"index";eemb=empty_root/"embed"
    eidx.mkdir(parents=True,exist_ok=True);eemb.mkdir(parents=True,exist_ok=True)
    shell='''set -eu
EMPTY_INDEX="$1"
EMPTY_EMBED="$2"
INDEX_TARGET="$3"
EMBED_TARGET="$4"
HOST_MNT="$5"
shift 5
mount --bind "$EMPTY_INDEX" "$INDEX_TARGET"
mount --bind "$EMPTY_EMBED" "$EMBED_TARGET"
export EXT08_AUX_NAMESPACE=1
export EXT08_HOST_MNT_NS="$HOST_MNT"
exec "$@"
'''
    return [
        "/usr/bin/unshare","--user","--map-root-user","--mount","--propagation","private",
        "sh","-c",shell,"ext08-ns",str(eidx),str(eemb),INDEX_DIR,EMBED_DIR,host_mnt,
        *[str(x) for x in base_cmd],
    ]
