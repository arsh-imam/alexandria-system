#!/usr/bin/env python3
"""Verify study sources or stage a fresh replay directory. Never starts inference."""
import argparse
import hashlib
import json
from pathlib import Path
import shutil
import tempfile

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]

def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--study", choices=["both", "ablation", "deployment"], default="both")
    parser.add_argument("--inputs", type=Path, help="root of authorized generation inputs")
    parser.add_argument("--stage", type=Path, help="new directory for the selected runner(s)")
    args = parser.parse_args()
    if args.stage and not args.inputs:
        parser.error("--stage requires --inputs; source inspection alone needs neither")
    if args.stage and (args.stage.exists() or args.stage.is_symlink()):
        parser.error("--stage must name a new path; existing runs are never updated")
    meta = json.loads((HERE/"files.json").read_text(encoding="utf-8"))
    def selected(entry):
        return args.study == "both" or args.study in entry["studies"]
    sources = [r for r in meta["sources"] if selected(r)]
    inputs = [r for r in meta["generation_inputs"] if selected(r)]
    def check(root, rows, kind):
        for row in rows:
            p = root/row["path"]
            if not p.is_file():
                raise SystemExit(f"Missing {kind}: {p}")
            if digest(p) != row["sha256"]:
                raise SystemExit(f"SHA-256 mismatch ({kind}): {p}")
        print(f"Verified {len(rows)} {kind} files.")
    check(REPO, sources, "manifest-listed Python source")
    if not args.inputs:
        print("Source inspection only. Device, generation inputs and model outputs were not tested.")
        return
    check(args.inputs, inputs, "generation input")
    if args.study in ("both", "deployment"):
        manifest = json.loads((args.inputs / "EXT08_GENERATION_MANIFEST_AUTHORIZED_V2E.json").read_text(encoding="utf-8"))
        seed_file = args.inputs / manifest["execution"]["seed_assignment_file"]
        question_file = args.inputs / "ext_unused_validation_preflight/EXT07_UNUSED_400.jsonl"
        def json_rows(path):
            return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
        qids = [r["qid"] for r in json_rows(question_file)]
        schedule = json_rows(seed_file)
        if len(qids) != 400 or len(set(qids)) != 400 or [r["qid"] for r in schedule] != qids:
            raise SystemExit("Seed schedule disagrees with the frozen question order.")
        count = 0
        for row in schedule:
            for rep in ("R1", "R2", "R3"):
                key = "|".join(("alexandria-seed-v3", manifest["protocol_id"], row["qid"], rep, "final_answer"))
                digest8 = hashlib.blake2b(key.encode("utf-8"), digest_size=8).digest()
                expected = 1 + int.from_bytes(digest8, "big") % (2**32 - 2)
                if row[rep] != expected:
                    raise SystemExit("A scheduled final-answer seed disagrees with its derivation.")
                count += 1
        print(f"Recalculated {count} scheduled final-answer seeds in the original question order.")
    if not args.stage:
        print("Inputs checked. No files copied or generations run.")
        return
    dest = args.stage.absolute()
    if not dest.parent.is_dir():
        parser.error("the parent of --stage must already exist")
    # A throwaway staging area avoids leaving a partial project if a copy fails.
    with tempfile.TemporaryDirectory(prefix=".alexandria-stage-", dir=dest.parent) as temp:
        project = Path(temp)/"project"
        work = project/"alex_eval"
        work.mkdir(parents=True)
        # src/ includes the other runtime imports (e.g., reranker and instrumentation).
        for src in sorted((REPO/"src").glob("*.py")):
            shutil.copy2(src, project/src.name)
        for row in sources:
            p = REPO/row["path"]
            if not row["path"].startswith("src/"):
                shutil.copy2(p, work/p.name)
        for row in inputs:
            rel = row["path"]
            out = work/rel
            out.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(args.inputs/rel, out)
        project.rename(dest)
    print(f"Staged a fresh project at {dest}. No benchmark, judge, or device check was run.")

if __name__ == "__main__":
    main()
