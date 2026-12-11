#!/usr/bin/env python3
"""Run lightweight reviewer checks, without models or original private inputs."""
from pathlib import Path
import subprocess
import sys

ROOT=Path(__file__).resolve().parent.parent
CHECKS=("paper/reproduce.py","paper/replay/prepare.py",
        "paper/passage_sources/summarize.py","paper/diagnostics/verify.py",
        "paper/sensitivity.py","paper/reviewer_sensitivity/verify.py",
        "paper/popularity_timing/verify.py",
        "paper/ext09/verify_public.py","paper/ext09_archival/verify.py",
        "paper/rescoring/rescore.py --self-test")
def main():
    for entry in CHECKS:
        print("\n=== "+entry+" ===",flush=True)
        subprocess.run([sys.executable,*entry.split()],cwd=ROOT,check=True)
    print("\nPASS: all lightweight reviewer checks. No hardware replay or factual validation.")
if __name__=="__main__":
    main()
