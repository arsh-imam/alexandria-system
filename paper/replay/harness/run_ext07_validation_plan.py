#!/usr/bin/env python3
"""
Rotation-respecting launcher for frozen EXT07 unused-population validation.

Fresh process per (replicate, arm). The launcher never imports model_engine.
It executes run_core_replication.py as a child process and stops immediately
if any arm exits nonzero. Completed arms are safe to re-invoke because the
child runner verifies and resumes only a contiguous canonical prefix.

Frozen rotation:
  R1: full -> archive_off -> mq_off
  R2: archive_off -> mq_off -> full
  R3: mq_off -> full -> archive_off
"""

from __future__ import annotations
import argparse
import hashlib
import json
import os
import subprocess
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
PROTOCOL_ID = "EXT07-UNUSED-EXTERNAL-VALIDATION-V1"
ROTATION = {
    "R1": ["full", "archive_off", "mq_off"],
    "R2": ["archive_off", "mq_off", "full"],
    "R3": ["mq_off", "full", "archive_off"],
}

def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "--manifest",
        default=os.path.join(HERE, "EXT07_GENERATION_MANIFEST_AUTHORIZED.json"),
    )
    ap.add_argument(
        "--out-root",
        default=os.path.join(HERE, "ext07_validation_runs"),
    )
    ap.add_argument(
        "--replicate",
        choices=["R1", "R2", "R3", "all"],
        default="all",
        help="Run one full replicate rotation or all three in frozen order.",
    )
    args = ap.parse_args()

    if not os.path.exists(args.manifest):
        raise SystemExit("frozen manifest missing; do not run benchmark")
    m = json.load(open(args.manifest, encoding="utf-8"))
    if m.get("protocol_id") != PROTOCOL_ID or not m.get("frozen"):
        raise SystemExit("invalid/unfrozen manifest")
    if m.get("execution", {}).get("rotation") != ROTATION:
        raise SystemExit("rotation in manifest differs from launcher")
    want = m.get("file_hashes", {}).get("run_ext07_validation_plan.py")
    got = sha256(__file__)
    if want != got:
        raise SystemExit(
            "launcher hash differs from frozen manifest: %s != %s" % (got, want)
        )

    reps = ["R1", "R2", "R3"] if args.replicate == "all" else [args.replicate]
    child = os.path.join(HERE, "run_ext07_validation.py")
    for rep in reps:
        for arm in ROTATION[rep]:
            cmd = [
                sys.executable, child,
                "--replicate", rep,
                "--config", arm,
                "--manifest", args.manifest,
                "--out-root", args.out_root,
            ]
            print("=" * 78, flush=True)
            print("STARTING FRESH PROCESS:", " ".join(cmd), flush=True)
            print("=" * 78, flush=True)
            rc = subprocess.call(cmd, cwd=HERE)
            if rc != 0:
                print(
                    "STOP: %s/%s exited %d. Preserve logs; do not skip ahead."
                    % (rep, arm, rc),
                    file=sys.stderr, flush=True,
                )
                return rc
    print("ALL REQUESTED FROZEN ROTATIONS COMPLETE", flush=True)
    return 0

if __name__ == "__main__":
    raise SystemExit(main())
