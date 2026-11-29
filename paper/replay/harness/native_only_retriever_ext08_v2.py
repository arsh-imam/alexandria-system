"""EXT08 genuinely auxiliary-free native-search retriever.

Derived from the exact frozen live `retriever.py` (SHA-256
d7e8c0752687658c2a76df733bfa1f4f415f8d1694d4aefca47bcc9d9e3f48e2).

Removed at runtime:
- Annoy dense index and aligned BGE query embedder;
- SQLite passage DB / FTS title and BM25 candidate generation;
- FTS-backed entity validation and document-frequency query expansion;
- embedding-based specialty-archive routing.

Prospectively fixed replacements:
- specialty routing: lexical overlap of the question with static native
  archive registry name/label/description metadata;
- native multi-query discriminating terms: three longest unique question
  content terms, ties by first question occurrence, plus the frozen raw
  content-term query and capitalized question spans.

The frozen native ZIM collection, article/window construction, boilerplate
hygiene, cross-encoder reranking, source/epistemic adjustments, result budget,
and result/evidence interface are retained.
"""
import os
import re
import time
import math
import numpy as np

from reranker import Reranker
from archive_registry import ARCHIVES

RETRIEVAL_CONFIG = {
    "use_title":         False,
    "use_bm25":          False,
    "use_vector":        False,
    "use_anchors":       True,
    "deep_archive":      "always",   # "always" | "off"
    "route_k":           3,
    "route_floor":       0.50,
    "title_k":           8,
    "bm25_k":            20,
    "vector_k":          15,
    "deep_articles":     6,          # W2a: union cap, Wikipedia (always)
    "deep_articles_spec": 3,         # W2a: union cap per routed specialty
    "deep_chunks":       2,
    "deep_chunks_wiki":  6,     # 3b: windows scanned per Wikipedia article
    "deep_locate":       True,  # 3b: locate matched passage, not just lead
    "deep_per_query":    3,     # W2a: ZIM hits taken per sub-query
    "deep_multiquery":   True,  # W2a: union raw+rare+entity sub-queries
    "entity_titles":     False, # auxiliary FTS title lookup removed
    "entity_spans_ci":   False, # auxiliary FTS validation removed
    "entity_span_max":   3,     # max entity spans returned
    "entity_span_checks": 0,    # auxiliary FTS probes removed
    "anchor_chunks":     2,
    "final_k":           3,
    "max_per_title":     2,
    "grounded_logit":    2.0,
    "ablation_sources": "all",       # "all" | "wiki_deep" | "wiki_pure"
    "use_epistemic_fusion": False,   # A: source-epistemology fusion (OFF=baseline)
    "epistemic_affinity_bonus": 1.0, # additive only; moves near-ties
    "medical_affinity":  True,  # W4a: prefer relevant Wikipedia-medical on health Qs
    "medical_bonus":     4.0,
    "medical_floor":     0.0,
    "authority_bonus":   0.5,
    "strip_boilerplate":  True,    # B: drop nav/sidebar/infobox cruft
    "boiler_min_words":   18,
    "boiler_func_ratio":  0.16,
    "boiler_lower_ratio": 0.22,
    # EXT08 prospective auxiliary-free replacements
    "native_route_k": 3,
    "native_route_min_overlap": 1,
    "native_specific_terms_k": 3,
}

STOPWORDS = {
    'the','a','an','is','are','was','were','be','been','being','what',
    'who','why','how','when','where','which','does','do','did','of',
    'in','on','at','to','and','or','it','its','between','mean','means',
    'his','her','their','my','your','i','you','for','with','as','by',
    'this','that','these','those','about','can','could','should',
    'would','will','please','tell','me','explain','describe','give',
    'know','some','any','from','into','than','then','there','here',
    'we','us','our','ours','have','has','had','having','get','gets',
    'got','getting','many','much',
}


def _content_terms(query):
    words = re.findall(r"[a-zA-Z0-9]+", query.lower())
    return [w for w in words if w not in STOPWORDS and len(w) >= 2]


_SENT_SPLIT = re.compile(r'(?<=[.!?])\s+')
_STRIPCHARS = '.,;:!?()[]' + chr(34) + chr(39)


def _cap_spans(text):
    """Capitalized multi-word spans from the raw query (named-entity signal)."""
    spans = re.findall(
        r"\b[A-Z][A-Za-z0-9'.\-]*(?:\s+(?:and|of|the|in|on|&|[A-Z][A-Za-z0-9'.\-]*))+",
        text)
    return [s.strip() for s in spans if len(s.strip()) >= 2]



# ── Epistemic-need classification (for optional fusion, A) ──────────
_NEED_PATTERNS = {
    "claimcheck": [r"\bis it true\b", r"\bis it real\b", r"\breally\b.*\?",
                   r"\bmyth\b", r"\bdebunk", r"\bactually (true|cause|work)",
                   r"\bdoes .+ (really|actually)\b", r"\bcommon misconception\b",
                   r"\bis it (bad|good|safe|dangerous|healthy) (for|to)\b",
                   r"\bdoes .+ (cause|cure|prevent|improve|boost|increase|reduce|help|make)\b",
                   r"\bcan .+ (cause|cure|prevent|kill|damage)\b",
                   r"\b(do|does) .+ (work|help)\b.*\?",
                   r"\bare .+ (bad|good|harmful|safe) for\b",
                   r"\bwill .+ (hurt|harm|damage|help|cause)\b"],
    "medical":    [r"\b(headaches?|migraines?|fever|sore[ -]?throat|coughing?|"
                   r"common cold|flu|influenza|nausea|nauseous|vomit\w*|"
                   r"diarrh\w+|constipat\w+|heartburn|dizz\w+|vertigo|"
                   r"blood pressure|hypertension|insomnia|trouble sleeping|"
                   r"improve my sleep|sleep better|rash|hives|sprains?|burns?|"
                   r"allerg\w+|congestion|sinus\w*|stomach ?ache|toothache|"
                   r"earache|cramps?|bloat\w+|dehydrat\w+|hangover|sunburn|"
                   r"indigestion|nosebleed|heatstroke)\b",
                   r"can'?t sleep"],
    "howto":      [r"\bhow (do|can|to) (i|you|we)\b", r"\bhow do i\b",
                   r"\bfix\b", r"\brepair\b", r"\bsteps to\b",
                   r"\bbest way to\b", r"\bhow should i\b", r"\bget rid of\b"],
}
def _epistemic_need(query):
    import re as _re
    q = query.lower()
    for need, pats in _NEED_PATTERNS.items():
        if any(_re.search(p, q) for p in pats):
            return need
    return "factual"


# Archives force-included for a given epistemic need (bypasses the
# similarity floor so the right specialist is ALWAYS in the pool).
_FORCE_ON_NEED = {
    "claimcheck": ["skeptics"],
}

# need -> source etypes that deserve a relevance bonus
_NEED_AFFINITY = {
    "claimcheck": {"debunking", "encyclopedic"},
    "howto":      {"instructional"},
    "factual":    {"encyclopedic"},
}

# map a source LABEL back to an etype (labels carry the archive identity)
def _label_etype(source_label, registry):
    if registry is None:
        return "encyclopedic"
    for _n, _e in registry.entries.items():
        if _e["label"] == source_label:
            return _e["etype"]
    # fast-index sources (ifixit/wikibooks/etc.) are instructional/encyclopedic
    if source_label in ("ifixit",):
        return "instructional"
    if source_label in ("wikibooks", "wikiversity"):
        return "instructional"
    return "encyclopedic"


def _question_specific_terms(terms, k):
    """Question-only deterministic replacement for auxiliary document frequency.

    Rank unique content terms by descending character length, then first
    occurrence in the question, then lexical value.  Fixed before EXT08
    benchmark outcomes.
    """
    first = {}
    for i, t in enumerate(terms):
        first.setdefault(t, i)
    return sorted(first, key=lambda t: (-len(t), first[t], t))[:k]


class NativeArchiveRegistry:
    """Open the frozen native ZIM collection without an embedding router."""

    def __init__(self):
        self.entries = {}

    def load(self):
        import glob
        from libzim.reader import Archive
        missing = []
        for name, cfg in ARCHIVES.items():
            hits = sorted(glob.glob(cfg["pat"]))
            if not hits:
                missing.append(name)
                continue
            try:
                arch = Archive(hits[-1])
            except Exception as e:
                print(f"  native registry: {name} failed to open ({e})",
                      flush=True)
                continue
            self.entries[name] = {
                "archive": arch,
                "label": cfg["label"],
                "desc": cfg["desc"],
                "always": cfg.get("always", False),
                "etype": cfg.get("etype", "encyclopedic"),
                "file": os.path.basename(hits[-1]),
            }
        print(f"  native registry: {len(self.entries)} archives open"
              + (f", missing: {missing}" if missing else ""), flush=True)
        return self

    def always_archives(self):
        return [n for n, e in self.entries.items() if e["always"]]

    def get(self, name):
        return self.entries.get(name)

    def route_lexical(self, query, k=3, min_overlap=1):
        """Question + static native-archive metadata; no BGE/fast-index use."""
        qterms = []
        seen = set()
        for t in _content_terms(query):
            if t not in seen:
                seen.add(t)
                qterms.append(t)
        qset = set(qterms)
        rows = []
        for name, e in self.entries.items():
            if e["always"]:
                continue
            dterms = set(_content_terms(
                name + " " + str(e.get("label", "")) + " "
                + str(e.get("desc", ""))
            ))
            overlap = len(qset & dterms)
            if overlap < min_overlap:
                continue
            coverage = overlap / max(1, len(qset))
            # Score is only a deterministic routing order, never evidence score.
            score = float(overlap) + coverage
            rows.append((name, score, overlap))
        rows.sort(key=lambda x: (-x[1], x[0]))
        return rows[:k]


class Retriever:

    def __init__(self):
        self.ready    = False
        self.index    = None
        self.db       = None
        self.embedder = None
        self.reranker = None
        self.registry = None
        self._df_cache = {}
        self.last_diag = {}

    def load(self):
        print("Loading cross-encoder reranker...", flush=True)
        self.reranker = Reranker()
        self.reranker.score("warmup", ["warmup passage"])

        print("Opening native federated archives (no auxiliary router)...",
              flush=True)
        try:
            self.registry = NativeArchiveRegistry().load()
        except Exception as e:
            print(f"  native registry failed: {e}", flush=True)
            self.registry = None

        if self.registry is None or not self.registry.entries:
            print("Native-only: no archives opened — retrieval disabled.",
                  flush=True)
            return

        self.has_fts = False
        self.ready = True
        print("Native-only retriever ready.", flush=True)

    # ── Generator 1: title match ────────────────────────────────────

    def _entity_spans(self, query):
        """Question-only named-entity signal; no auxiliary title validation."""
        if getattr(self, "_espan_q", None) == query:
            return self._espan_v
        cfg = RETRIEVAL_CONFIG
        spans, seen = [], set()
        for s in _cap_spans(query):
            sl = s.lower().strip()
            if sl and sl not in seen:
                seen.add(sl)
                spans.append(s)
            if len(spans) >= cfg.get("entity_span_max", 3):
                break
        self._espan_q = query
        self._espan_v = spans
        return spans

    def _title_candidates(self, query, k):
        return []

    # ── Generator 2: BM25 full text ─────────────────────────────────

    def _doc_freq(self, term):
        raise RuntimeError("auxiliary document frequency unavailable in native-only")

    def _bm25_candidates(self, query, k):
        return []

    # ── Generator 3: dense vectors ──────────────────────────────────

    def _vector_candidates(self, qvec, k):
        return []

    # ── Generator 4: FEDERATED deep archives ────────────────────────

    def _strip_nav(self, text):
        cfg = RETRIEVAL_CONFIG
        if not cfg.get("strip_boilerplate", True):
            return text
        min_w = cfg.get("boiler_min_words", 18)
        fr_th = cfg.get("boiler_func_ratio", 0.12)
        lr_th = cfg.get("boiler_lower_ratio", 0.35)
        kept = []
        for seg in _SENT_SPLIT.split(text):
            toks = seg.split()
            n = len(toks)
            if n < min_w:
                kept.append(seg)
                continue
            low = sum(1 for t in toks if t.isalpha() and t.islower())
            func = sum(1 for t in toks
                       if t.lower().strip(_STRIPCHARS) in STOPWORDS)
            if (func / n) < fr_th or (low / n) < lr_th:
                continue
            kept.append(seg)
        return ' '.join(kept).strip()

    def _clean_html(self, raw):
        raw = re.sub(r'<style[^>]*>.*?</style>', ' ', raw, flags=re.S)
        raw = re.sub(r'<script[^>]*>.*?</script>', ' ', raw, flags=re.S)
        raw = re.sub(r'<[^>]+>', ' ', raw)
        raw = re.sub(r'&[a-zA-Z#0-9]+;', ' ', raw)
        flat = re.sub(r'\s+', ' ', raw).strip()
        stripped = self._strip_nav(flat)
        return stripped if len(stripped.split()) >= 50 else flat

    def _article_windows(self, words, qterms, n_keep):
        """Pick up to n_keep windows from a deep article: lead +
        keyword-anchored (where query terms appear, rarer-weighted) +
        evenly-spaced (so semantic-only queries still reach deep
        sections). The cross-encoder then arbitrates which win."""
        from collections import Counter
        W, STEP = 160, 120
        windows = []
        for i in range(0, max(1, len(words)), STEP):
            piece = words[i:i + W]
            if len(piece) >= 40:
                windows.append((i, piece))
        if not windows:
            return []
        if len(windows) <= n_keep:
            return [' '.join(p) for _, p in windows]
        cnt = Counter(w.lower().strip(_STRIPCHARS) for w in words)
        def kw_score(piece):
            toks = set(w.lower().strip(_STRIPCHARS) for w in piece)
            s = 0.0
            for t in qterms:
                if t in toks:
                    s += 1.0 / (1.0 + math.log(1 + cnt.get(t, 0)))
            return s
        chosen = {windows[0][0]: windows[0][1]}
        for s, i, p in sorted(((kw_score(p), i, p) for i, p in windows),
                              key=lambda x: -x[0]):
            if s <= 0 or len(chosen) >= n_keep:
                break
            chosen.setdefault(i, p)
        if len(chosen) < n_keep:
            for j in np.linspace(0, len(windows) - 1,
                                 num=min(n_keep, len(windows))):
                i, p = windows[int(round(j))]
                chosen.setdefault(i, p)
                if len(chosen) >= n_keep:
                    break
        return [' '.join(p) for _, p in sorted(chosen.items())]

    def _search_one_archive(self, name, query, n_articles, n_chunks):
        entry = self.registry.get(name) if self.registry else None
        if entry is None:
            return []
        cfg = RETRIEVAL_CONFIG
        out = []
        try:
            from libzim.search import Searcher, Query
            terms = _content_terms(query)
            qterms = set(terms)
            # W2a: several complementary ZIM queries so generic words do not
            # hijack ranking; union the article paths they return.
            zim_queries = []
            if cfg.get("deep_multiquery", True):
                for span in self._entity_spans(query):   # named entities first
                    zim_queries.append(span)
                specific = _question_specific_terms(
                    terms, cfg.get("native_specific_terms_k", 3))
                if len(specific) >= 2:
                    zim_queries.append(" ".join(specific[:3])) # deterministic
            if terms:
                zim_queries.append(" ".join(terms[:8]))       # raw content terms
            else:
                zim_queries.append(query)
            seen_q, q_list = set(), []
            for q in zim_queries:
                ql = q.lower().strip()
                if ql and ql not in seen_q:
                    seen_q.add(ql); q_list.append(q)
            searcher = Searcher(entry["archive"])
            per_q = cfg.get("deep_per_query", 3)
            paths, seen_p = [], set()
            for q in q_list:
                try:
                    res = searcher.search(Query().set_query(q))
                    for p in res.getResults(0, per_q):
                        if p not in seen_p:
                            seen_p.add(p); paths.append(p)
                except Exception:
                    continue
            paths = paths[:n_articles]
            for path in paths:
                try:
                    e = entry["archive"].get_entry_by_path(path)
                    raw = bytes(e.get_item().content).decode(
                        'utf-8', errors='ignore')
                    text = self._clean_html(raw)
                    if len(text) < 300:
                        continue
                    words = text.split()
                    if cfg.get("deep_locate", True):
                        pieces = self._article_windows(
                            words, qterms, n_chunks)
                    else:
                        pieces = []
                        for i in range(0, len(words), 120):
                            pc = words[i:i + 160]
                            if len(pc) >= 40:
                                pieces.append(' '.join(pc))
                            if len(pieces) >= n_chunks:
                                break
                    for ct in pieces:
                        out.append({
                            "title":  str(e.title),
                            "text":   ct,
                            "source": entry["label"],
                            "origin": "deep:" + name,
                        })
                except Exception:
                    continue
        except Exception as ex:
            self.last_diag.setdefault("deep_errors", {})[name] = str(ex)
        return out

    def _deep_candidates(self, query, qvec, cfg):
        if self.registry is None:
            return [], []
        out = []
        routed = []
        for name in self.registry.always_archives():
            out += self._search_one_archive(
                name, query, cfg["deep_articles"],
                cfg.get("deep_chunks_wiki", cfg["deep_chunks"]))
        routed_names = set()
        for name, score, overlap in self.registry.route_lexical(
                query,
                k=cfg.get("native_route_k", cfg["route_k"]),
                min_overlap=cfg.get("native_route_min_overlap", 1)):
            routed.append((name, round(score, 3)))
            routed_names.add(name)
            out += self._search_one_archive(
                name, query, cfg["deep_articles_spec"], cfg["deep_chunks"])
        if cfg.get("use_epistemic_fusion"):
            need = _epistemic_need(query)
            for fname in _FORCE_ON_NEED.get(need, []):
                if fname not in routed_names and self.registry.get(fname):
                    routed.append((fname, "forced"))
                    out += self._search_one_archive(
                        fname, query, cfg["deep_articles_spec"],
                        cfg["deep_chunks"])
        return out, routed

    # ── Generator 5: anchors ────────────────────────────────────────

    def _anchor_candidates(self, anchor_titles, n_chunks):
        # Native-only fallback: previous grounded titles are looked up directly
        # through the always-on native archive rather than the auxiliary DB.
        out = []
        for title in (anchor_titles or [])[:3]:
            for name in self.registry.always_archives() if self.registry else []:
                deep = self._search_one_archive(name, title, 1, n_chunks)
                for c in deep:
                    c["origin"] = "anchor"
                out.extend(deep)
        return out

    # ── Main search ─────────────────────────────────────────────────

    def search(self, query, source_weights=None, expand_fn=None,
                   anchor_titles=None):
            if not self.ready:
                return [], 0.0, 0.0
            cfg = RETRIEVAL_CONFIG
            t0 = time.time()
            diag = {
                "timings": {"title": 0.0, "bm25": 0.0, "vector": 0.0},
                "native_only": True,
                "native_query_builder": (
                    "capitalized spans + longest unique content terms + "
                    "first 8 content terms"),
                "native_router": (
                    "lexical overlap with frozen archive name/label/description "
                    "metadata"),
            }
            qvec = None
            candidates = []
            if cfg["use_anchors"] and anchor_titles:
                t = time.time()
                candidates += self._anchor_candidates(
                    anchor_titles, cfg["anchor_chunks"])
                diag["timings"]["anchor"] = round(time.time() - t, 3)

            if cfg["deep_archive"] == "always":
                t = time.time()
                deep, routed = self._deep_candidates(query, qvec, cfg)
                candidates += deep
                diag["timings"]["deep"] = round(time.time() - t, 3)
                diag["routed"] = routed

            seen, unique = set(), []
            for c in candidates:
                key = (c["title"], c["text"][:80])
                if key not in seen:
                    seen.add(key)
                    unique.append(c)

            if not unique:
                return [], 0.0, round(time.time() - t0, 3)

            # Passage hygiene: strip nav/boilerplate; drop pure-cruft candidates
            if cfg.get("strip_boilerplate", True):
                _cleaned = []
                for c in unique:
                    _ow = len(c["text"].split())
                    _st = self._strip_nav(c["text"])
                    _sw = len(_st.split())
                    if _ow >= 60 and _sw < 25:
                        continue
                    if _sw >= 25:
                        c["text"] = _st
                    _cleaned.append(c)
                unique = _cleaned
                if not unique:
                    return [], 0.0, round(time.time() - t0, 3)

            t = time.time()
            texts = [f"{c['title']} — {c['text']}" for c in unique]
            logits = self.reranker.score(query, texts)
            diag["timings"]["rerank"] = round(time.time() - t, 3)
            for c, lg in zip(unique, logits):
                c["logit"] = lg

            ENCYC = ('wikipedia', 'wikipedia (deep)', 'wikipedia medicine',
                     'wikiversity', 'wikibooks', 'wikinews', 'wikivoyage',
                     'wiktionary', 'wikiquote', 'ifixit')
            ab = cfg['authority_bonus']
            def _rank_key(c):
                bonus = ab if any(c['source'].startswith(p) for p in ENCYC) else 0.0
                return -(c['logit'] + bonus)
            # W4a: medical-source preference — prefer RELEVANT Wikipedia/medical
            # content over folk/forum sources on health queries. Runs regardless of
            # fusion; relevance floor stops noise (irrelevant encyclopedic) rising.
            _need = _epistemic_need(query)
            diag["epistemic_need"] = _need
            if cfg.get("medical_affinity", True) and _need == "medical":
                mb = cfg.get("medical_bonus", 4.0)
                mfloor = cfg.get("medical_floor", 0.0)
                for c in unique:
                    is_med = c["source"].startswith("wikipedia")
                    c["epi_bonus"] = mb if (is_med and c["logit"] > mfloor) else 0.0
            elif cfg.get("use_epistemic_fusion"):
                want = _NEED_AFFINITY.get(_need, set())
                ab = cfg["epistemic_affinity_bonus"]
                for c in unique:
                    et = _label_etype(c["source"], self.registry)
                    c["epi_bonus"] = ab if et in want else 0.0
            else:
                for c in unique:
                    c["epi_bonus"] = 0.0
            ENCYC2 = ('wikipedia', 'wikipedia (deep)', 'wikipedia medicine',
                      'wikiversity', 'wikibooks', 'wikinews', 'wikivoyage',
                      'wiktionary', 'wikiquote', 'ifixit')
            ab2 = cfg['authority_bonus']
            def _rank_key2(c):
                auth = ab2 if any(c['source'].startswith(p) for p in ENCYC2) else 0.0
                return -(c['logit'] + auth + c.get('epi_bonus', 0.0))
            order = sorted(unique, key=_rank_key2)
            _abl = cfg.get("ablation_sources", "all")
            if _abl == "wiki_pure":
                order = [c for c in order if c["source"].startswith("wikipedia")]
            elif _abl == "wiki_deep":
                order = [c for c in order
                         if c["source"].startswith("wikipedia")
                         or not c["origin"].startswith("deep")]

            final, per_title = [], {}
            for c in order:
                n = per_title.get(c["title"], 0)
                if n >= cfg["max_per_title"]:
                    continue
                per_title[c["title"]] = n + 1
                final.append(c)
                if len(final) >= cfg["final_k"]:
                    break

            top = final[0]["logit"] if final else -20.0
            all_logits = sorted((c["logit"] for c in order), reverse=True)
            median = (all_logits[len(all_logits) // 2]
                      if all_logits else -20.0)
            confidence = 1.0 / (1.0 + math.exp(-top))

            diag.update({
                "top_logit": round(top, 2),
                "separation": round(top - median, 2),
                "pool_size": len(unique),
                "winners": [(c["title"], c["origin"], round(c["logit"], 2))
                            for c in final],
            })
            # Epistemic-gate signal (consumed by engine only if fusion on)
            epi_need = diag.get("epistemic_need", "factual")
            ENCYC_G = ('wikipedia', 'wikipedia (deep)', 'wikipedia medicine',
                       'wikiversity', 'wikibooks', 'wikinews', 'wikivoyage',
                       'wiktionary', 'wikiquote', 'ifixit')
            # Is a domain-matched specialist among the top-final results,
            # and what is the best logit of any ENCYCLOPEDIC source?
            epi_specialist_in_top = False
            best_encyc_logit = -20.0
            best_specialist_logit = -20.0
            for c in final:
                et = _label_etype(c["source"], self.registry)
                is_encyc = any(c["source"].startswith(p) for p in ENCYC_G)
                if is_encyc:
                    best_encyc_logit = max(best_encyc_logit, c["logit"])
                if epi_need == "claimcheck" and et == "debunking":
                    epi_specialist_in_top = True
                    best_specialist_logit = max(best_specialist_logit, c["logit"])
                elif epi_need == "howto" and et == "instructional" and not is_encyc:
                    epi_specialist_in_top = True
                    best_specialist_logit = max(best_specialist_logit, c["logit"])
            # keep the old #1-only signal too (back-compat)
            epi_specialist_top = False
            if final:
                top_et = _label_etype(final[0]["source"], self.registry)
                if ((epi_need == "claimcheck" and top_et == "debunking") or
                    (epi_need == "howto" and top_et == "instructional")):
                    epi_specialist_top = True
            diag["epi_specialist_top"] = epi_specialist_top
            diag["epi_specialist_in_top"] = epi_specialist_in_top
            diag["epi_best_specialist_logit"] = round(best_specialist_logit, 2)
            diag["epi_best_encyc_logit"] = round(best_encyc_logit, 2)
            diag["epi_need"] = epi_need
            self.last_diag = diag

            results = [{
                "title":  c["title"],
                "text":   c["text"],
                "source": c["source"],
                "score":  round(1.0 / (1.0 + math.exp(-c["logit"])), 3),
                "logit":  round(c["logit"], 2),
                "tier":   2 if c["origin"].startswith("deep") else 1,
                "origin": c["origin"],
            } for c in final]

            return results, round(confidence, 3), round(time.time() - t0, 3)


NativeOnlyRetriever = Retriever
