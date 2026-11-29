#!/usr/bin/env python3
"""Check local Python source copies against the two generation manifests.
No network, installations, or benchmark execution. By default print matches only;
--collect saves the matched sources to a private ZIP in the home directory.
The list covers top-level Python sources pinned in the manifests, not the entire
runtime environment or question data. A SHA-256 match verifies file identity only.
"""
import argparse
import hashlib
import os
from pathlib import Path
import stat
import tempfile
import zipfile

# Frozen generation manifest identifiers; keep original filenames for traceability.
EXPECTED = {
    'archive_registry.py': ('e91a2e8132e17c8b846af198c121474b68c2d3d02caad5cec382a475f97f2fce',),
    'audit_ext08_generation_integrity_v2e.py': ('d6aa68448be6561256df51719f4d258de2f0f1c0e83dfc7893c73cc38c785fd1',),
    'common.py': ('cd7007585dd2ceaeb96c5d1270823e5d600b9ee1911ec3a790ae8f6a5b5e14fd',),
    'deliberate.py': ('3a8825117242d1ee54c1f76066ffccd1c7cd81d5b8cbc8d206cc1d8c09ae7c2b',),
    'model_engine.py': ('428d67d6b3a3978a00015e0b83bf5a4bde96ce8f14b9f632e02d2a004af82e03',),
    'native_only_model_engine_ext08_v2.py': ('569d9784f5200462ca69af6675d20f727dd088af58708261fe0046e230662ea3',),
    'native_only_namespace_ext08_v2b.py': ('e814f519f02935d66eeafabd81f4926132872b2fea595926749431ed3f2492b0',),
    'native_only_retriever_ext08_v2.py': ('5f3a9f484678ad56557783faf85c217d872898e9aa4355e467ea3f3d28c453f1',),
    'replication_observer.py': ('0e78ce3f7403561c54bd51caedc082e3dde6b907d4eb29eea76b5a0961c101e3',),
    'retriever.py': ('d7e8c0752687658c2a76df733bfa1f4f415f8d1694d4aefca47bcc9d9e3f48e2',),
    'router.py': ('2281c97e323b1ee1ee24a192a829d020995b08f22193a1d34b5c5e2123c0005d',),
    'run_ext07_validation.py': ('e9114b1149bc161a809993baacd91096cebb293274cb8a5c9712ff1d168f1d4d',),
    'run_ext07_validation_plan.py': ('6133b7273bd5d3b30cdc55207266c6c5e27c94e97bf303fef2e89af1cbab1946',),
    'run_ext08_generation_plan_v2e.py': ('34551ecb50cab3781349769ac9ef6f0acce28bba40c5ae3a1ba5aac79bf37b67',),
    'run_ext08_native_comparison_v2e.py': ('d2606064e004715333e143a69723064e9550e0f89af67ca2608d946c7ee9ec1a',),
    'seed_control_v3.py': ('3c5d85212ae89e754dc5ccbcee12b85d31f31d8ea33296e97c8dc1f00dfe4ce9',),
}

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("roots", type=Path, nargs="*", help="optional project directories to search")
    parser.add_argument("--collect", action="store_true", help="write a ZIP only if a match is found")
    args = parser.parse_args()
    roots = args.roots or [Path.home() / "local_ai_project", Path("/media/pi/KINGSTON/local_ai")]
    skip = {".git", ".cache", ".venv", "venv", "site-packages", "__pycache__", "node_modules"}
    wanted = {(name, digest) for name, digests in EXPECTED.items() for digest in digests}
    found = {}
    errors = []
    for root in roots:
        if not root.is_dir():
            print("Directory not found:", root)
            continue
        for directory, subs, names in os.walk(root, followlinks=False, onerror=errors.append):
            subs[:] = [s for s in subs if s not in skip]
            for name in set(names).intersection(EXPECTED):
                path = Path(directory) / name
                try:
                    info = path.lstat()
                    if not stat.S_ISREG(info.st_mode) or info.st_size > 2_000_000:
                        continue
                    data = path.read_bytes()
                except OSError as exc:
                    errors.append(exc)
                    continue
                key = (name, hashlib.sha256(data).hexdigest())
                if key in wanted:
                    found[key] = data
    print(f"Matched {len(found)} of {len(wanted)} recorded source versions.")
    for name, digest in sorted(wanted - set(found)):
        print("Not found:", name, digest[:12])
    if errors:
        print(f"Skipped {len(errors)} unreadable paths.")
    if args.collect and found:
        with tempfile.NamedTemporaryFile(prefix="alexandria-replay-sources-", suffix=".zip",
                                         dir=Path.home(), delete=False) as stream:
            with zipfile.ZipFile(stream, "w", zipfile.ZIP_DEFLATED) as archive:
                for (name, digest), data in sorted(found.items()):
                    archive.writestr(digest[:12] + "/" + name, data)
        print("Private archive:", stream.name)
    return 0 if set(found) == wanted else 1

if __name__ == "__main__":
    raise SystemExit(main())
