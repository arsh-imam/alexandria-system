#!/usr/bin/env python3
"""
Frozen-manifest-gated runner for one ALEXANDRIA EXT07 unused-population validation arm.

One invocation = one fresh model process = one (replicate, configuration) arm.
No aggregate accuracy is computed during generation. Benchmark execution is
refused unless EXT07_GENERATION_MANIFEST_AUTHORIZED.json exists and the runner,
observer, seed controller, EXT07 manifest, frozen runtime and pinned llama.py all
match the hashes recorded in that manifest.

Resume rule: only a contiguous prefix of canonical per-question records may
exist. A failed/incomplete attempt is preserved in attempts.jsonl and the process
aborts. Re-invocation resumes at the first missing canonical record with the same
item-derived final-answer seed. Valid completed records are never overwritten.
"""

from __future__ import annotations
import argparse
import copy
import datetime as dt
import hashlib
import importlib.util
import json
import os
import platform
import re
import subprocess
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)
if HERE not in sys.path:
    sys.path.insert(0, HERE)

import common as C

PROTOCOL_ID = "EXT07-UNUSED-EXTERNAL-VALIDATION-V1"
ARM_NAMES = ("full", "archive_off", "mq_off")
REPLICATES = ("R1", "R2", "R3")
CORE_REL = "ext_unused_validation_preflight/EXT07_UNUSED_400.jsonl"
def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()

def utc():
    return dt.datetime.now(dt.timezone.utc).isoformat().replace("+00:00", "Z")

def _json_default(obj):
    """Lossless JSON bridge for NumPy diagnostic values only."""
    try:
        import numpy as np
    except Exception:
        np = None
    if np is not None:
        if isinstance(obj, np.ndarray):
            return obj.tolist()
        if isinstance(obj, np.generic):
            return obj.item()
    raise TypeError(
        "Object of type %s is not JSON serializable" % obj.__class__.__name__
    )

def atomic_json(path, obj):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    tmp = path + ".tmp.%d" % os.getpid()
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(obj, f, indent=2, ensure_ascii=False, default=_json_default)
        f.write("\n")
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, path)
    try:
        dfd = os.open(os.path.dirname(path), os.O_DIRECTORY)
        try:
            os.fsync(dfd)
        finally:
            os.close(dfd)
    except Exception:
        pass

def append_jsonl(path, obj):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "a", encoding="utf-8") as f:
        f.write(json.dumps(obj, ensure_ascii=False, default=_json_default) + "\n")
        f.flush()
        os.fsync(f.fileno())

def load_json(path):
    with open(path, encoding="utf-8") as f:
        return json.load(f)

def load_jsonl(path):
    out = []
    with open(path, encoding="utf-8") as f:
        for ln, line in enumerate(f, 1):
            if not line.strip():
                continue
            try:
                out.append(json.loads(line))
            except Exception as exc:
                raise RuntimeError("%s:%d invalid JSON: %s" % (path, ln, exc))
    return out

def qtext(row):
    for k in ("question", "query", "text"):
        v = row.get(k)
        if isinstance(v, str) and v.strip():
            return v.strip()
    raise RuntimeError("manifest item %r has no question/query/text" % row.get("qid"))

def telemetry():
    out = {"utc": utc()}
    for key, cmd in (
        ("temperature_raw", ["vcgencmd", "measure_temp"]),
        ("throttled_raw", ["vcgencmd", "get_throttled"]),
    ):
        try:
            p = subprocess.run(cmd, text=True, capture_output=True, timeout=5)
            out[key] = p.stdout.strip() if p.returncode == 0 else None
            if p.returncode != 0:
                out[key + "_error"] = "rc=%d stderr=%s" % (
                    p.returncode, p.stderr.strip()[:300]
                )
        except Exception as exc:
            out[key] = None
            out[key + "_error"] = "%s: %s" % (
                type(exc).__name__, str(exc)[:300]
            )
    m = re.search(r"temp=([0-9.]+)", out.get("temperature_raw") or "")
    out["temperature_c"] = float(m.group(1)) if m else None
    m = re.search(r"throttled=(0x[0-9a-fA-F]+)", out.get("throttled_raw") or "")
    out["throttled_hex"] = m.group(1) if m else None

    # EXT07 pre-specified passive boundary telemetry. Read-only /proc access;
    # unavailable fields stay null and never affect generation.
    out["mem_available_kib"] = None
    out["mem_free_kib"] = None
    out["process_vm_rss_kib"] = None
    out["process_vm_hwm_kib"] = None
    try:
        vals = {}
        with open("/proc/meminfo", encoding="utf-8") as f:
            for line in f:
                if ":" not in line:
                    continue
                k, v = line.split(":", 1)
                vals[k] = v.strip()
        def _kib(x):
            m2 = re.match(r"([0-9]+)", x or "")
            return int(m2.group(1)) if m2 else None
        out["mem_available_kib"] = _kib(vals.get("MemAvailable"))
        out["mem_free_kib"] = _kib(vals.get("MemFree"))
    except Exception as exc:
        out["meminfo_error"] = "%s: %s" % (type(exc).__name__, str(exc)[:300])
    try:
        vals = {}
        with open("/proc/self/status", encoding="utf-8") as f:
            for line in f:
                if ":" not in line:
                    continue
                k, v = line.split(":", 1)
                vals[k] = v.strip()
        def _kib2(x):
            m2 = re.match(r"([0-9]+)", x or "")
            return int(m2.group(1)) if m2 else None
        out["process_vm_rss_kib"] = _kib2(vals.get("VmRSS"))
        out["process_vm_hwm_kib"] = _kib2(vals.get("VmHWM"))
    except Exception as exc:
        out["proc_status_error"] = "%s: %s" % (type(exc).__name__, str(exc)[:300])
    return out

def split_footer(answer):
    """Use the frozen evaluation scorer's exact footer-removal semantics."""
    if answer is None:
        return "", "", "absent"
    raw = str(answer)
    m = C._FOOTER.search(raw)
    body = C.strip_footer(raw)
    if m is None:
        return body, "", "no_footer"
    return body, raw[m.start():], "footer_removed"

def canonical_sha(obj):
    b = json.dumps(
        obj, ensure_ascii=False, sort_keys=True, separators=(",", ":")
    ).encode("utf-8")
    return hashlib.sha256(b).hexdigest()

def verify_manifest(manifest_path):
    m = load_json(manifest_path)
    if m.get("protocol_id") != PROTOCOL_ID:
        raise RuntimeError("protocol id mismatch")
    if m.get("frozen") is not True:
        raise RuntimeError("manifest is not marked frozen")
    if m.get("benchmark_generation_authorized") is not True:
        raise RuntimeError("manifest does not authorize benchmark generation")

    file_hashes = m.get("file_hashes") or {}

    protocol_name = m.get("protocol_file")
    protocol_sha = m.get("protocol_sha256")
    if not protocol_name or not protocol_sha:
        raise RuntimeError("manifest lacks frozen protocol identity")
    protocol_path = os.path.join(HERE, protocol_name)
    if not os.path.exists(protocol_path):
        raise RuntimeError("frozen protocol file is missing: " + protocol_path)
    if sha256(protocol_path) != protocol_sha:
        raise RuntimeError("frozen protocol hash mismatch")
    if file_hashes.get(protocol_name) != protocol_sha:
        raise RuntimeError("manifest protocol hash fields disagree")

    for amendment in m.get("amendments", []):
        fn = amendment.get("file")
        want = amendment.get("sha256")
        if not fn or not want:
            raise RuntimeError("malformed amendment identity in manifest")
        p = os.path.join(HERE, fn)
        if not os.path.exists(p):
            raise RuntimeError("frozen amendment file is missing: " + p)
        if sha256(p) != want:
            raise RuntimeError("frozen amendment hash mismatch: " + fn)
        if file_hashes.get(fn) != want:
            raise RuntimeError("manifest amendment hash fields disagree: " + fn)
    spec = importlib.util.find_spec("llama_cpp")
    if spec is None:
        raise RuntimeError("llama_cpp not importable")
    actual_llama = os.path.join(os.path.dirname(spec.origin), "llama.py")
    frozen_llama = m.get("llama_py_path")
    if os.path.realpath(actual_llama) != os.path.realpath(frozen_llama):
        raise RuntimeError(
            "imported llama.py path differs from frozen manifest: %s != %s"
            % (actual_llama, frozen_llama)
        )

    required = {
        "run_ext07_validation.py": os.path.join(HERE, "run_ext07_validation.py"),
        "run_ext07_validation_plan.py": os.path.join(HERE, "run_ext07_validation_plan.py"),
        "replication_observer.py": os.path.join(HERE, "replication_observer.py"),
        "seed_control_v3.py": os.path.join(HERE, "seed_control_v3.py"),
        CORE_REL: os.path.join(HERE, CORE_REL),
        "model_engine.py": os.path.join(ROOT, "model_engine.py"),
        "retriever.py": os.path.join(ROOT, "retriever.py"),
        "archive_registry.py": os.path.join(ROOT, "archive_registry.py"),
        "router.py": os.path.join(ROOT, "router.py"),
        "deliberate.py": os.path.join(ROOT, "deliberate.py"),
        "common.py": os.path.join(HERE, "common.py"),
        "llama_cpp/llama.py": actual_llama,
    }
    failures = []
    for key, path in required.items():
        want = file_hashes.get(key)
        if not want:
            failures.append("%s missing from frozen file_hashes" % key)
            continue
        if not os.path.exists(path):
            failures.append("%s missing at %s" % (key, path))
            continue
        got = sha256(path)
        if got != want:
            failures.append("%s hash %s != frozen %s" % (key, got, want))
    if failures:
        raise RuntimeError(
            "frozen-manifest verification failed:\n  " + "\n  ".join(failures)
        )
    return m

def record_path(records_dir, index, qid):
    safe = re.sub(r"[^A-Za-z0-9_.-]+", "_", str(qid))
    return os.path.join(records_dir, "%04d_%s.json" % (index, safe))

def verify_existing_prefix(core, records_dir, protocol_id, replicate, config):
    done = []
    for i, row in enumerate(core):
        p = record_path(records_dir, i, row["qid"])
        if not os.path.exists(p):
            for j in range(i + 1, len(core)):
                lp = record_path(records_dir, j, core[j]["qid"])
                if os.path.exists(lp):
                    raise RuntimeError(
                        "non-prefix resume state: %s exists while %s is missing"
                        % (lp, p)
                    )
            break
        rec = load_json(p)
        if rec.get("status") != "complete":
            raise RuntimeError("existing canonical record is not complete: " + p)
        if rec.get("protocol_id") != protocol_id:
            raise RuntimeError("existing protocol id mismatch: " + p)
        if rec.get("replicate") != replicate or rec.get("config") != config:
            raise RuntimeError("existing arm identity mismatch: " + p)
        if str(rec.get("qid")) != str(row["qid"]):
            raise RuntimeError("existing qid mismatch: " + p)
        if rec.get("manifest_index") != i:
            raise RuntimeError("existing manifest index mismatch: " + p)
        done.append(str(row["qid"]))
    return done

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--replicate", required=True, choices=REPLICATES)
    ap.add_argument("--config", required=True, choices=ARM_NAMES)
    ap.add_argument(
        "--manifest",
        default=os.path.join(HERE, "EXT07_GENERATION_MANIFEST_AUTHORIZED.json"),
    )
    ap.add_argument(
        "--out-root",
        default=os.path.join(HERE, "ext07_validation_runs"),
    )
    args = ap.parse_args()

    manifest = verify_manifest(args.manifest)
    rotation = manifest["execution"]["rotation"]
    if args.config not in rotation[args.replicate]:
        raise RuntimeError("config not present in frozen rotation")

    core_path = os.path.join(HERE, CORE_REL)
    core = load_jsonl(core_path)
    if len(core) != 400 or len({str(x["qid"]) for x in core}) != 400:
        raise RuntimeError("EXT07 manifest row/unique-qid check failed")
    if [str(x["qid"]) for x in core] != manifest["core"]["ordered_qids"]:
        raise RuntimeError("ordered EXT07 qids differ from frozen manifest")

    run_dir = os.path.join(
        args.out_root, PROTOCOL_ID, args.replicate, args.config
    )
    records_dir = os.path.join(run_dir, "records")
    os.makedirs(records_dir, exist_ok=True)
    attempts_path = os.path.join(run_dir, "attempts.jsonl")
    engine_log_path = os.path.join(run_dir, "engine_queries.jsonl")

    done = verify_existing_prefix(
        core, records_dir, PROTOCOL_ID, args.replicate, args.config
    )
    if len(done) == 400:
        print("already complete: %s %s" % (args.replicate, args.config))
        return 0

    import retriever as R
    import model_engine as ME
    import instrumentation as INSTR
    from seed_control_v3 import SeedController, derive_seed, FINAL_ROLE
    from replication_observer import ReplicationObserver

    # Recreate shipped GUI behavior first, then apply exactly one frozen arm config.
    R.RETRIEVAL_CONFIG["use_epistemic_fusion"] = True
    expected_full = manifest["configuration"]["full_retrieval_config"]
    if dict(R.RETRIEVAL_CONFIG) != expected_full:
        raise RuntimeError(
            "base retrieval config differs from frozen full config before arm override"
        )
    if dict(ME.CONFIG) != manifest["configuration"]["engine_config"]:
        raise RuntimeError("engine config differs from frozen protocol")

    expected_arm = manifest["configuration"]["arms"][args.config]["retrieval_config"]
    # Replace all keys from the frozen arm map, then require exact equality.
    for k, v in expected_arm.items():
        R.RETRIEVAL_CONFIG[k] = v
    if dict(R.RETRIEVAL_CONFIG) != expected_arm:
        raise RuntimeError("arm retrieval config does not exactly match frozen config")

    # Isolate evaluation-side sessions and instrumentation from the normal application.
    scratch = os.path.join(
        "/tmp", "alex_ext07_validation", PROTOCOL_ID,
        args.replicate, args.config, str(os.getpid())
    )
    os.makedirs(scratch, exist_ok=True)
    ME.SESSIONS_DIR = os.path.join(scratch, "sessions")
    INSTR.LOG_FILE = engine_log_path

    engine_capture = []
    orig_log = INSTR.log_query
    def capture_log(rec):
        orig_log(rec)
        engine_capture.append(copy.deepcopy(rec))
    INSTR.log_query = capture_log

    meta = {
        "protocol_id": PROTOCOL_ID,
        "replicate": args.replicate,
        "config": args.config,
        "utc_process_start": utc(),
        "pid": os.getpid(),
        "python": sys.version,
        "platform": platform.platform(),
        "manifest_path": os.path.abspath(args.manifest),
        "manifest_sha256": sha256(args.manifest),
        "core_sha256": sha256(core_path),
        "retrieval_config": dict(R.RETRIEVAL_CONFIG),
        "engine_config": dict(ME.CONFIG),
        "resume_completed_prefix": len(done),
        "scratch_sessions": ME.SESSIONS_DIR,
        "resume_policy": (
            "fresh process; no synthetic generation warmup; resume first missing "
            "canonical qid with its item-derived final-answer seed"
        ),
    }
    atomic_json(os.path.join(run_dir, "run_meta.json"), meta)

    print(
        "%s %s: 400 in set, %d done, %d to run"
        % (args.replicate, args.config, len(done), 400 - len(done)),
        flush=True,
    )

    eng = ME.ModelEngine()
    tload = time.perf_counter()
    eng.load()
    print("engine load %.1f s" % (time.perf_counter() - tload), flush=True)

    sc = SeedController(eng.llm, PROTOCOL_ID)
    sc.install()
    obs = ReplicationObserver(eng)
    obs.install()

    try:
        for i in range(len(done), len(core)):
            row = core[i]
            qid = str(row["qid"])
            question = qtext(row)
            expected_seed = derive_seed(
                PROTOCOL_ID, qid, args.replicate, FINAL_ROLE
            )

            eng.new_conversation()
            engine_capture[:] = []
            pre_tel = telemetry()
            append_jsonl(attempts_path, {
                "event": "start",
                "utc": utc(),
                "manifest_index": i,
                "qid": qid,
                "replicate": args.replicate,
                "config": args.config,
                "expected_final_seed": expected_seed,
                "telemetry_pre": pre_tel,
            })

            answer = None
            seed_trace = []
            observer_data = None
            harness_wall = None
            body = None
            footer = None
            extract_status = None

            sc.begin_question(qid, args.replicate)
            obs.begin_question(qid)
            chunks = []
            t0 = time.perf_counter()
            try:
                answer = eng.generate_stream(
                    question, lambda piece: chunks.append(piece)
                )
                harness_wall = time.perf_counter() - t0
                seed_trace = sc.end_question(require_final=True)
                observer_data = obs.end_question()

                seed_problems = sc.verify_trace(
                    seed_trace, require_final=True
                )
                if seed_problems:
                    raise RuntimeError(
                        "seed trace verification: " + " | ".join(seed_problems)
                    )
                final = sc.final_entry(seed_trace)
                if final is None:
                    raise RuntimeError("no unique final-answer seed trace")
                if final["requested_seed"] != expected_seed:
                    raise RuntimeError(
                        "derived final seed mismatch: %r != %r"
                        % (final["requested_seed"], expected_seed)
                    )
                if len(engine_capture) != 1:
                    raise RuntimeError(
                        "expected exactly one engine log record, saw %d"
                        % len(engine_capture)
                    )
                calls = observer_data.get("completion_calls") or []
                if len(calls) != len(seed_trace):
                    raise RuntimeError(
                        "observer/seed completion-call count mismatch: %d != %d"
                        % (len(calls), len(seed_trace))
                    )
                trace_by_index = {
                    int(e["call_index"]): e for e in seed_trace
                }
                for ccall_i in calls:
                    idx = int(ccall_i.get("call_index"))
                    sentry = trace_by_index.get(idx)
                    if sentry is None:
                        raise RuntimeError(
                            "observer completion call has no seed-trace match: %r"
                            % idx
                        )
                    ccall_i["seed_role"] = sentry.get("role")
                    ccall_i["requested_seed"] = sentry.get("requested_seed")
                    ccall_i["seed_trace_call_index"] = sentry.get("call_index")

                final_calls = [
                    c for c in calls if c.get("seed_role") == FINAL_ROLE
                ]
                if len(final_calls) != 1:
                    raise RuntimeError(
                        "expected exactly one observer final_answer call, saw %d"
                        % len(final_calls)
                    )
                ccall = final_calls[0]
                if ccall.get("stream") is not True:
                    raise RuntimeError("final_answer completion was not streaming")

                # EXT06's replay verifier is exact for the single-search Core path.
                # On a compositional request, the unchanged observer retains all raw
                # per-search records but its global stage_replay aggregates emissions
                # across searches and is not a valid per-search count reconstruction.
                # Therefore fail closed on replay errors/mismatches only for one-search
                # questions; multi-search questions preserve the raw search/emission
                # records and explicitly mark replay as not inferentially applicable.
                search_calls = observer_data.get("search_calls") or []
                stage_replay = observer_data.get("stage_replay") or {}
                if len(search_calls) <= 1:
                    if stage_replay.get("error"):
                        raise RuntimeError(
                            "observer stage replay failed: " + stage_replay["error"]
                        )
                    if stage_replay.get(
                        "post_hygiene_matches_diag_pool_size"
                    ) is not True:
                        raise RuntimeError(
                            "observer replay post-hygiene count != retriever pool_size"
                        )
                    observer_data["stage_replay_applicability"] = (
                        "single_search_exact_replay"
                    )
                else:
                    observer_data["stage_replay_applicability"] = (
                        "multi_search_raw_records_only"
                    )
                    observer_data["stage_replay_multi_search_note"] = (
                        "unchanged EXT06 observer global replay aggregates emissions "
                        "across searches; raw per-search records and index ranges are "
                        "preserved, but global replay is not used as a per-search count"
                    )
                    observer_data["branch_activations_applicability"] = (
                        "multi_search_global_reconstruction_not_used"
                    )
                    observer_data["branch_activations_multi_search_note"] = (
                        "unchanged EXT06 branch reconstruction depends on the global "
                        "stage replay; for multi-search questions use raw per-search "
                        "last_diag/search records for descriptive branch analysis"
                    )

                body, footer, extract_status = split_footer(answer)
                if not body:
                    raise RuntimeError("empty substantive answer body")
                post_tel = telemetry()
                eng_rec = copy.deepcopy(engine_capture[0])

                prompt_messages = ccall.get("messages")
                posthoc_body_tokens = None
                posthoc_message_content_tokens = None
                try:
                    posthoc_body_tokens = len(
                        eng.llm.tokenize(body.encode("utf-8"))
                    )
                    posthoc_message_content_tokens = sum(
                        len(eng.llm.tokenize(
                            str(m.get("content", "")).encode("utf-8")
                        ))
                        for m in (prompt_messages or [])
                    )
                except Exception:
                    pass

                record = {
                    "status": "complete",
                    "protocol_id": PROTOCOL_ID,
                    "replicate": args.replicate,
                    "config": args.config,
                    "manifest_index": i,
                    "qid": qid,
                    "question": question,
                    "manifest_item": row,
                    "utc_completed": utc(),
                    "configuration": {
                        "retrieval": dict(R.RETRIEVAL_CONFIG),
                        "engine": dict(ME.CONFIG),
                    },
                    "seed": {
                        "expected_final_seed": expected_seed,
                        "trace": seed_trace,
                    },
                    "answer": {
                        "full": answer,
                        "substantive_body": body,
                        "footer": footer,
                        "extract_status": extract_status,
                        "full_sha256": hashlib.sha256(
                            answer.encode("utf-8")
                        ).hexdigest(),
                        "body_sha256": hashlib.sha256(
                            body.encode("utf-8")
                        ).hexdigest(),
                        "callback_text": "".join(chunks),
                        "callback_sha256": hashlib.sha256(
                            "".join(chunks).encode("utf-8")
                        ).hexdigest(),
                    },
                    "prompt": {
                        "messages": prompt_messages,
                        "messages_sha256": canonical_sha(prompt_messages),
                        "generation_parameters": {
                            "temperature": ccall.get("temperature"),
                            "top_p": ccall.get("top_p"),
                            "repeat_penalty": ccall.get("repeat_penalty"),
                            "max_tokens": ccall.get("max_tokens"),
                            "stream": ccall.get("stream"),
                        },
                    },
                    "retrieval_observer": observer_data,
                    "completion_accounting": {
                        "total_calls": len(calls),
                        "helper_calls": sum(
                            str(e.get("role", "")).startswith("helper_")
                            for e in seed_trace
                        ),
                        "final_answer_calls": sum(
                            e.get("role") == FINAL_ROLE for e in seed_trace
                        ),
                        "roles_in_call_order": [
                            e.get("role")
                            for e in sorted(
                                seed_trace, key=lambda x: x.get("call_index", -1)
                            )
                        ],
                    },
                    "engine_record_raw": eng_rec,
                    "timing": {
                        "harness_generate_stream_wall_s": round(
                            harness_wall, 6
                        ),
                        "engine_total_time_s": eng_rec.get("total_time"),
                        "engine_search_time_s": eng_rec.get("search_time"),
                        "engine_decode_time_s": eng_rec.get("decode_time"),
                        "engine_time_to_first_visible_s": eng_rec.get(
                            "time_to_first_token"
                        ),
                    },
                    "token_accounting": {
                        "engine_output_stream_content_chunk_count": eng_rec.get(
                            "output_tokens"
                        ),
                        "posthoc_substantive_body_llama_token_count": (
                            posthoc_body_tokens
                        ),
                        "posthoc_message_content_llama_token_count_excluding_chat_template": (
                            posthoc_message_content_tokens
                        ),
                        "note": (
                            "engine output_tokens is a content-bearing stream chunk "
                            "count; it is not relabelled as generated model tokens"
                        ),
                    },
                    "telemetry": {
                        "pre": pre_tel,
                        "post": post_tel,
                    },
                    "integrity": {
                        "frozen_manifest_sha256": sha256(args.manifest),
                        "core_manifest_sha256": sha256(core_path),
                    },
                }

                p = record_path(records_dir, i, qid)
                if os.path.exists(p):
                    raise RuntimeError(
                        "refusing to overwrite canonical record " + p
                    )
                atomic_json(p, record)
                append_jsonl(attempts_path, {
                    "event": "complete",
                    "utc": utc(),
                    "manifest_index": i,
                    "qid": qid,
                    "record_file": os.path.basename(p),
                    "record_sha256": sha256(p),
                    "final_seed": expected_seed,
                    "zone": eng_rec.get("zone"),
                    "wall_s": round(harness_wall, 6),
                })
                print(
                    "[%s/%s] %3d/400 %s complete zone=%s wall=%.2fs"
                    % (
                        args.replicate, args.config, i + 1, qid,
                        eng_rec.get("zone"), harness_wall,
                    ),
                    flush=True,
                )
            except Exception as exc:
                # Capture whatever exists from this attempt. Do not selectively
                # retry in-process and do not promote partial data to canonical.
                if not seed_trace:
                    try:
                        if sc.qid is not None:
                            seed_trace = sc.end_question(require_final=False)
                    except Exception:
                        seed_trace = []
                if observer_data is None:
                    try:
                        if obs._active:
                            observer_data = obs.end_question()
                    except Exception:
                        observer_data = None
                partial_body = None
                partial_footer = None
                partial_status = None
                if answer is not None:
                    try:
                        partial_body, partial_footer, partial_status = split_footer(answer)
                    except Exception:
                        pass
                append_jsonl(attempts_path, {
                    "event": "error",
                    "utc": utc(),
                    "manifest_index": i,
                    "qid": qid,
                    "error_type": type(exc).__name__,
                    "error": str(exc),
                    "partial_seed_trace": seed_trace,
                    "partial_observer": observer_data,
                    "partial_answer": answer,
                    "partial_substantive_body": partial_body,
                    "partial_footer": partial_footer,
                    "partial_extract_status": partial_status,
                    "partial_engine_records": copy.deepcopy(engine_capture),
                    "partial_callback_text": "".join(chunks),
                    "elapsed_s": (
                        round(time.perf_counter() - t0, 6)
                        if t0 is not None else None
                    ),
                    "telemetry_post": telemetry(),
                })
                print(
                    "FATAL at %s %s %s: %s: %s"
                    % (
                        args.replicate, args.config, qid,
                        type(exc).__name__, exc,
                    ),
                    file=sys.stderr, flush=True,
                )
                return 2
    finally:
        try:
            obs.uninstall()
        except Exception:
            pass
        try:
            sc.uninstall()
        except Exception:
            pass
        INSTR.log_query = orig_log

    atomic_json(os.path.join(run_dir, "ARM_COMPLETE.json"), {
        "protocol_id": PROTOCOL_ID,
        "replicate": args.replicate,
        "config": args.config,
        "utc_completed": utc(),
        "records": 400,
        "records_dir": records_dir,
        "manifest_sha256": sha256(args.manifest),
    })
    print("ARM COMPLETE:", args.replicate, args.config, flush=True)
    return 0

if __name__ == "__main__":
    raise SystemExit(main())
