#!/usr/bin/env python3
"""
Passive observation layer for the ALEXANDRIA Core robustness replication.

This module never edits production source or the installed llama-cpp package.
It wraps bound methods on one already-loaded engine instance and delegates to
the original methods. It records candidate generation, actual libzim searches,
cross-encoder workload, final retrieval outputs, exact completion messages,
and descriptive rule-branch activations.

The dedup/hygiene replay is diagnostic only. It is computed from the actual
candidate emissions after the real search has completed and never feeds back
into ranking or generation.
"""

from __future__ import annotations
import copy
import hashlib
import importlib
import threading
import time

ENCYC_PREFIXES = (
    "wikipedia", "wikipedia (deep)", "wikipedia medicine",
    "wikiversity", "wikibooks", "wikinews", "wikivoyage",
    "wiktionary", "wikiquote", "ifixit",
)

def _sha_text(s):
    return hashlib.sha256((s or "").encode("utf-8")).hexdigest()

def _cand_snapshot(c):
    text = str(c.get("text", ""))
    out = {
        "title": c.get("title"),
        "source": c.get("source"),
        "origin": c.get("origin"),
        "text_sha256": _sha_text(text),
        "text_chars": len(text),
        "text": text,
    }
    if "logit" in c:
        out["logit"] = c.get("logit")
    if "epi_bonus" in c:
        out["epi_bonus"] = c.get("epi_bonus")
    return out

def _result_snapshot(r):
    text = str(r.get("text", ""))
    return {
        "title": r.get("title"),
        "source": r.get("source"),
        "origin": r.get("origin"),
        "tier": r.get("tier"),
        "score": r.get("score"),
        "logit": r.get("logit"),
        "text_sha256": _sha_text(text),
        "text_chars": len(text),
        "text": text,
    }

class ReplicationObserver:
    def __init__(self, engine):
        self.engine = engine
        self.retr = engine.retriever
        self.llm = engine.llm
        self._installed = False
        self._orig = {}
        self._tls = threading.local()
        self._active = False
        self.qid = None
        self.data = None
        self._zsearch = None

    def _archive_name(self):
        return getattr(self._tls, "archive_name", None)

    def begin_question(self, qid):
        if not self._installed:
            raise RuntimeError("observer not installed")
        if self._active:
            raise RuntimeError("observer question already active")
        self._active = True
        self.qid = str(qid)
        self.data = {
            "qid": self.qid,
            "fast_generators": [],
            "anchor_emissions": [],
            "deep_emissions": [],
            "archive_calls": [],
            "native_search_calls": [],
            "reranker_calls": [],
            "search_calls": [],
            "completion_calls": [],
            "stage_replay": None,
            "branch_activations": None,
        }

    def end_question(self):
        if not self._active:
            raise RuntimeError("observer question not active")
        out = copy.deepcopy(self.data)
        self._active = False
        self.qid = None
        self.data = None
        return out

    def install(self):
        if self._installed:
            return
        r = self.retr

        self._orig["chat"] = self.llm.create_chat_completion
        def chat_wrapper(*args, **kwargs):
            if self._active:
                messages = kwargs.get("messages")
                if messages is None and args:
                    messages = args[0]
                self.data["completion_calls"].append({
                    "call_index": len(self.data["completion_calls"]),
                    "stream": bool(kwargs.get("stream", False)),
                    "temperature": kwargs.get("temperature"),
                    "top_p": kwargs.get("top_p"),
                    "repeat_penalty": kwargs.get("repeat_penalty"),
                    "max_tokens": kwargs.get("max_tokens"),
                    "seed_visible_to_outer_observer": kwargs.get("seed"),
                    "messages": copy.deepcopy(messages),
                })
            return self._orig["chat"](*args, **kwargs)
        self.llm.create_chat_completion = chat_wrapper

        for name in ("_title_candidates", "_bm25_candidates", "_vector_candidates"):
            orig = getattr(r, name)
            self._orig[name] = orig
            def make_fast(nm, fn):
                def wrapped(*args, **kwargs):
                    out = fn(*args, **kwargs)
                    if self._active:
                        self.data["fast_generators"].append({
                            "generator": nm,
                            "query": args[0] if args else kwargs.get("query"),
                            "k": args[1] if len(args) > 1 else kwargs.get("k"),
                            "ids": list(out),
                        })
                    return out
                return wrapped
            setattr(r, name, make_fast(name, orig))

        self._orig["_anchor_candidates"] = r._anchor_candidates
        def anchor_wrapper(*args, **kwargs):
            out = self._orig["_anchor_candidates"](*args, **kwargs)
            if self._active:
                self.data["anchor_emissions"].append({
                    "anchor_titles": copy.deepcopy(
                        args[0] if args else kwargs.get("anchor_titles")
                    ),
                    "candidates": [_cand_snapshot(c) for c in out],
                })
            return out
        r._anchor_candidates = anchor_wrapper

        try:
            import libzim.search as zsearch
        except Exception:
            zsearch = None
        self._zsearch = zsearch
        if zsearch is not None:
            self._orig["zim_Query"] = zsearch.Query
            self._orig["zim_Searcher"] = zsearch.Searcher
            observer = self
            OrigQuery = zsearch.Query
            OrigSearcher = zsearch.Searcher

            class QueryProxy:
                def __init__(self, *a, **kw):
                    self._obj = OrigQuery(*a, **kw)
                    self.query_text = None
                def set_query(self, q):
                    self.query_text = str(q)
                    self._obj.set_query(q)
                    return self
                def __getattr__(self, name):
                    return getattr(self._obj, name)

            class ResultProxy:
                def __init__(self, obj, archive_name, query_text):
                    self._obj = obj
                    self._archive_name = archive_name
                    self._query_text = query_text
                def getResults(self, start, count):
                    vals = list(self._obj.getResults(start, count))
                    if observer._active:
                        observer.data["native_search_calls"].append({
                            "archive": self._archive_name,
                            "query": self._query_text,
                            "start": start,
                            "count_requested": count,
                            "returned_paths": [str(v) for v in vals],
                            "returned_count": len(vals),
                        })
                    return vals
                def __getattr__(self, name):
                    return getattr(self._obj, name)

            class SearcherProxy:
                def __init__(self, *a, **kw):
                    self._obj = OrigSearcher(*a, **kw)
                def search(self, q, *a, **kw):
                    qt = getattr(q, "query_text", None)
                    qo = getattr(q, "_obj", q)
                    res = self._obj.search(qo, *a, **kw)
                    return ResultProxy(res, observer._archive_name(), qt)
                def __getattr__(self, name):
                    return getattr(self._obj, name)

            zsearch.Query = QueryProxy
            zsearch.Searcher = SearcherProxy

        self._orig["_search_one_archive"] = r._search_one_archive
        def archive_wrapper(name, query, n_articles, n_chunks):
            before = len(self.data["native_search_calls"]) if self._active else 0
            prior = self._archive_name()
            self._tls.archive_name = str(name)
            t0 = time.perf_counter()
            try:
                out = self._orig["_search_one_archive"](
                    name, query, n_articles, n_chunks
                )
            finally:
                self._tls.archive_name = prior
            if self._active:
                calls = self.data["native_search_calls"][before:]
                raw_paths = [p for c in calls for p in c["returned_paths"]]
                self.data["archive_calls"].append({
                    "archive": str(name),
                    "query_argument": str(query),
                    "n_articles_cap": n_articles,
                    "n_chunks_cap": n_chunks,
                    "native_queries": [c["query"] for c in calls],
                    "raw_hit_count": len(raw_paths),
                    "unique_raw_article_paths": list(dict.fromkeys(raw_paths)),
                    "unique_raw_article_count": len(set(raw_paths)),
                    "emitted_window_count": len(out),
                    "emitted_candidates": [_cand_snapshot(c) for c in out],
                    "observer_wall_s": round(time.perf_counter() - t0, 6),
                })
            return out
        r._search_one_archive = archive_wrapper

        self._orig["_deep_candidates"] = r._deep_candidates
        def deep_wrapper(*args, **kwargs):
            out, routed = self._orig["_deep_candidates"](*args, **kwargs)
            if self._active:
                self.data["deep_emissions"].append({
                    "query": args[0] if args else kwargs.get("query"),
                    "routed": copy.deepcopy(routed),
                    "candidates": [_cand_snapshot(c) for c in out],
                })
            return out, routed
        r._deep_candidates = deep_wrapper

        self._orig["reranker_score"] = r.reranker.score
        def rerank_wrapper(query, texts, *args, **kwargs):
            out = self._orig["reranker_score"](query, texts, *args, **kwargs)
            if self._active:
                self.data["reranker_calls"].append({
                    "query": str(query),
                    "n_pairs": len(texts),
                    "text_sha256": [_sha_text(str(x)) for x in texts],
                    "logits": [float(x) for x in out],
                })
            return out
        r.reranker.score = rerank_wrapper

        self._orig["search"] = r.search
        def search_wrapper(*args, **kwargs):
            fast0 = len(self.data["fast_generators"]) if self._active else 0
            anch0 = len(self.data["anchor_emissions"]) if self._active else 0
            deep0 = len(self.data["deep_emissions"]) if self._active else 0
            rr0 = len(self.data["reranker_calls"]) if self._active else 0
            t0 = time.perf_counter()
            out = self._orig["search"](*args, **kwargs)
            if self._active:
                results, confidence, search_time = out
                rec = {
                    "query": args[0] if args else kwargs.get("query"),
                    "anchor_titles": copy.deepcopy(kwargs.get("anchor_titles")),
                    "confidence": confidence,
                    "reported_search_time_s": search_time,
                    "observer_wall_s": round(time.perf_counter() - t0, 6),
                    "results": [_result_snapshot(x) for x in results],
                    "last_diag": copy.deepcopy(r.last_diag),
                    "fast_generator_indices": list(
                        range(fast0, len(self.data["fast_generators"]))
                    ),
                    "anchor_emission_indices": list(
                        range(anch0, len(self.data["anchor_emissions"]))
                    ),
                    "deep_emission_indices": list(
                        range(deep0, len(self.data["deep_emissions"]))
                    ),
                    "reranker_call_indices": list(
                        range(rr0, len(self.data["reranker_calls"]))
                    ),
                }
                self.data["search_calls"].append(rec)
                self._make_stage_replay(rec)
                self._make_branch_activations(rec)
            return out
        r.search = search_wrapper

        self._installed = True

    def _resolve_fast_candidates(self):
        by_gen = {}
        for g in self.data["fast_generators"]:
            by_gen[g["generator"]] = g["ids"]
        origin_of = {}
        for nm, origin in (
            ("_title_candidates", "title"),
            ("_bm25_candidates", "bm25"),
            ("_vector_candidates", "vector"),
        ):
            for pid in by_gen.get(nm, []):
                origin_of.setdefault(pid, origin)
        pool_ids = list(origin_of.keys())
        out = []
        if pool_ids:
            qmarks = ",".join("?" * len(pool_ids))
            rows = self.retr.db.execute(
                "SELECT id, title, text, source FROM passages "
                "WHERE id IN (%s)" % qmarks, pool_ids
            ).fetchall()
            meta = {row["id"]: row for row in rows}
            for pid in pool_ids:
                row = meta.get(pid)
                if row is not None:
                    out.append({
                        "id": pid,
                        "title": row["title"],
                        "text": row["text"],
                        "source": row["source"],
                        "origin": origin_of[pid],
                    })
        return out

    def _make_stage_replay(self, search_rec):
        try:
            emitted = self._resolve_fast_candidates()
            for a in self.data["anchor_emissions"]:
                for c in a["candidates"]:
                    emitted.append({
                        "title": c["title"], "text": c["text"],
                        "source": c["source"], "origin": c["origin"],
                    })
            for d in self.data["deep_emissions"]:
                for c in d["candidates"]:
                    emitted.append({
                        "title": c["title"], "text": c["text"],
                        "source": c["source"], "origin": c["origin"],
                    })

            seen = set()
            unique = []
            duplicate_drops = []
            for c in emitted:
                key = (c["title"], c["text"][:80])
                if key in seen:
                    duplicate_drops.append(_cand_snapshot(c))
                else:
                    seen.add(key)
                    unique.append(copy.deepcopy(c))

            pre_hygiene = copy.deepcopy(unique)
            post = []
            hygiene_drops = []
            hygiene_rewrites = []
            mod = importlib.import_module(self.retr.__class__.__module__)
            cfg = mod.RETRIEVAL_CONFIG
            if cfg.get("strip_boilerplate", True):
                for c in unique:
                    ow = len(c["text"].split())
                    st = self.retr._strip_nav(c["text"])
                    sw = len(st.split())
                    if ow >= 60 and sw < 25:
                        hygiene_drops.append(_cand_snapshot(c))
                        continue
                    if sw >= 25 and st != c["text"]:
                        old_hash = _sha_text(c["text"])
                        c["text"] = st
                        hygiene_rewrites.append({
                            "title": c["title"],
                            "source": c["source"],
                            "origin": c["origin"],
                            "old_text_sha256": old_hash,
                            "new_text_sha256": _sha_text(st),
                        })
                    post.append(c)
            else:
                post = unique

            diag_pool = search_rec["last_diag"].get("pool_size")
            self.data["stage_replay"] = {
                "actual_emitted_count": len(emitted),
                "actual_emitted": [_cand_snapshot(c) for c in emitted],
                "deduplicated_count": len(pre_hygiene),
                "deduplicated": [_cand_snapshot(c) for c in pre_hygiene],
                "duplicate_drop_count": len(duplicate_drops),
                "duplicate_drops": duplicate_drops,
                "post_hygiene_count": len(post),
                "post_hygiene": [_cand_snapshot(c) for c in post],
                "hygiene_drop_count": len(hygiene_drops),
                "hygiene_drops": hygiene_drops,
                "hygiene_rewrite_count": len(hygiene_rewrites),
                "hygiene_rewrites": hygiene_rewrites,
                "retriever_diag_pool_size": diag_pool,
                "post_hygiene_matches_diag_pool_size": (
                    diag_pool is None or len(post) == diag_pool
                ),
                "note": (
                    "diagnostic replay from actual generator emissions; "
                    "never feeds back into ranking or generation"
                ),
            }
        except Exception as exc:
            self.data["stage_replay"] = {
                "error": "%s: %s" % (type(exc).__name__, str(exc)[:500])
            }

    def _make_branch_activations(self, search_rec):
        try:
            mod = importlib.import_module(self.retr.__class__.__module__)
            cfg = mod.RETRIEVAL_CONFIG
            need = search_rec["last_diag"].get(
                "epistemic_need",
                search_rec["last_diag"].get("epi_need", "factual"),
            )
            post = (self.data.get("stage_replay") or {}).get(
                "post_hygiene", []
            )
            logits = []
            idxs = search_rec.get("reranker_call_indices") or []
            if idxs:
                logits = self.data["reranker_calls"][idxs[-1]].get(
                    "logits", []
                )
            want = getattr(mod, "_NEED_AFFINITY", {}).get(need, set())
            rows = []
            for i, c in enumerate(post):
                lg = logits[i] if i < len(logits) else None
                source = str(c.get("source") or "")
                is_encyc = any(
                    source.startswith(p) for p in ENCYC_PREFIXES
                )
                try:
                    et = mod._label_etype(source, self.retr.registry)
                except Exception:
                    et = None
                medical = bool(
                    cfg.get("medical_affinity", True)
                    and need == "medical"
                    and source.startswith("wikipedia")
                    and lg is not None
                    and lg > cfg.get("medical_floor", 0.0)
                )
                affinity = bool(
                    (not medical)
                    and cfg.get("use_epistemic_fusion")
                    and et in want
                )
                rows.append({
                    "title": c.get("title"),
                    "source": source,
                    "origin": c.get("origin"),
                    "raw_logit": lg,
                    "authority_bonus_applied": bool(is_encyc),
                    "medical_bonus_applied": medical,
                    "epistemic_affinity_bonus_applied": affinity,
                    "epistemic_type": et,
                })
            self.data["branch_activations"] = {
                "epistemic_need": need,
                "medical_branch_active": bool(
                    cfg.get("medical_affinity", True)
                    and need == "medical"
                ),
                "affinity_branch_active": bool(
                    cfg.get("use_epistemic_fusion")
                    and need != "medical"
                ),
                "candidate_flags": rows,
                "specialist_in_top": search_rec["last_diag"].get(
                    "epi_specialist_in_top"
                ),
                "specialist_top": search_rec["last_diag"].get(
                    "epi_specialist_top"
                ),
                "best_specialist_logit": search_rec["last_diag"].get(
                    "epi_best_specialist_logit"
                ),
                "best_encyclopedic_logit": search_rec["last_diag"].get(
                    "epi_best_encyc_logit"
                ),
            }
        except Exception as exc:
            self.data["branch_activations"] = {
                "error": "%s: %s" % (type(exc).__name__, str(exc)[:500])
            }

    def uninstall(self):
        if not self._installed:
            return
        r = self.retr
        if "search" in self._orig:
            r.search = self._orig["search"]
        if "reranker_score" in self._orig:
            r.reranker.score = self._orig["reranker_score"]
        if "_deep_candidates" in self._orig:
            r._deep_candidates = self._orig["_deep_candidates"]
        if "_search_one_archive" in self._orig:
            r._search_one_archive = self._orig["_search_one_archive"]
        if "_anchor_candidates" in self._orig:
            r._anchor_candidates = self._orig["_anchor_candidates"]
        for name in (
            "_title_candidates", "_bm25_candidates", "_vector_candidates"
        ):
            if name in self._orig:
                setattr(r, name, self._orig[name])
        if self._zsearch is not None:
            if "zim_Query" in self._orig:
                self._zsearch.Query = self._orig["zim_Query"]
            if "zim_Searcher" in self._orig:
                self._zsearch.Searcher = self._orig["zim_Searcher"]
        if "chat" in self._orig:
            self.llm.create_chat_completion = self._orig["chat"]
        self._installed = False
