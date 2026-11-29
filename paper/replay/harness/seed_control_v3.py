"""
Deterministic per-question seed control for the ALEXANDRIA Core replication.

Non-invasive: wraps methods on one loaded llama_cpp.Llama instance only.
Production source and the installed llama-cpp-python package are not modified.

Design:
- final answer seed = BLAKE2b(protocol_id, qid, replicate_id, 'final_answer')
- helper calls use a separate deterministic stream helper_0, helper_1, ...
- configuration identity is never part of the derivation
- every completion seed is observed again at Llama._init_sampler(), the pinned
  llama-cpp-python 0.3.23 sampler-construction boundary
- in the frozen Core QA path the final answer is the single stream=True call;
  a benchmark question that does not produce exactly one such call is a harness
  failure rather than something to guess at
"""

import hashlib
import threading

LLAMA_DEFAULT_SEED = 4294967295
SEED_LO = 1
SEED_HI = 2**32 - 2
DERIVATION_VERSION = "alexandria-seed-v3"
FINAL_ROLE = "final_answer"


def derive_seed(protocol_id, qid, replicate_id, role):
    """Stable seed in [1, 2**32-2], excluding 0 and the llama sentinel."""
    key = "|".join((
        DERIVATION_VERSION,
        str(protocol_id),
        str(qid),
        str(replicate_id),
        str(role),
    )).encode("utf-8")
    digest = hashlib.blake2b(key, digest_size=8).digest()
    n = int.from_bytes(digest, "big")
    return SEED_LO + (n % (SEED_HI - SEED_LO + 1))


class SeedController:
    """Semantic per-question seed controller plus sampler-boundary tracing."""

    def __init__(self, llm, protocol_id):
        self.llm = llm
        self.protocol_id = str(protocol_id)
        self._orig_chat = None
        self._orig_sampler = None
        self._lock = threading.RLock()
        self._tls = threading.local()
        self.qid = None
        self.replicate_id = None
        self.helper_index = 0
        self.call_index = 0
        self.unscoped_index = 0
        self.trace = []

    def _active(self):
        return getattr(self._tls, "entry", None)

    def _set_active(self, entry):
        self._tls.entry = entry

    def _clear_active(self):
        self._tls.entry = None

    def install(self):
        if self._orig_chat is not None:
            return
        if not hasattr(self.llm, "create_chat_completion"):
            raise RuntimeError("Llama instance has no create_chat_completion")
        if not hasattr(self.llm, "_init_sampler"):
            raise RuntimeError("Llama instance has no _init_sampler; cannot observe sampler boundary")

        self._orig_chat = self.llm.create_chat_completion
        self._orig_sampler = self.llm._init_sampler

        def sampler_shim(*args, **kwargs):
            entry = self._active()
            seed_before = getattr(self.llm, "_seed", None)
            sampler = self._orig_sampler(*args, **kwargs)
            sampler_seed = None
            sampler_seed_error = None
            try:
                sampler_seed = sampler.get_seed()
            except Exception as exc:
                sampler_seed_error = "%s: %s" % (type(exc).__name__, str(exc)[:200])
            if entry is not None:
                entry["sampler_init_observations"].append({
                    "seed_before_init": seed_before,
                    "sampler_get_seed": sampler_seed,
                    "sampler_get_seed_error": sampler_seed_error,
                    "seed_after_init": getattr(self.llm, "_seed", None),
                    "observation_index": len(entry["sampler_init_observations"]),
                })
            return sampler

        def chat_shim(*args, **kwargs):
            with self._lock:
                stream = bool(kwargs.get("stream", False))
                preexisting = kwargs.get("seed", None)
                injected = False

                if self.qid is None:
                    role = "unscoped_%d" % self.unscoped_index
                    self.unscoped_index += 1
                    requested = preexisting
                else:
                    if stream:
                        role = FINAL_ROLE
                    else:
                        role = "helper_%d" % self.helper_index
                        self.helper_index += 1
                    derived = derive_seed(
                        self.protocol_id, self.qid, self.replicate_id, role
                    )
                    if preexisting is None:
                        requested = derived
                        kwargs["seed"] = requested
                        injected = True
                    else:
                        # Never overwrite an unexpected caller-supplied seed. The
                        # verifier will fail the run instead of silently changing it.
                        requested = preexisting

                entry = {
                    "qid": self.qid,
                    "replicate_id": self.replicate_id,
                    "call_index": self.call_index,
                    "role": role,
                    "requested_seed": requested,
                    "injected": injected,
                    "preexisting_seed": preexisting,
                    "streamed": stream,
                    "temperature": kwargs.get("temperature", None),
                    "top_p": kwargs.get("top_p", None),
                    "repeat_penalty": kwargs.get("repeat_penalty", None),
                    "max_tokens": kwargs.get("max_tokens", None),
                    "sampler_init_observations": [],
                    "effective_seed_after_call": None,
                    "completed": False,
                }
                self.call_index += 1

            if not stream:
                self._set_active(entry)
                try:
                    out = self._orig_chat(*args, **kwargs)
                    entry["completed"] = True
                    return out
                finally:
                    entry["effective_seed_after_call"] = getattr(self.llm, "_seed", None)
                    self._clear_active()
                    with self._lock:
                        self.trace.append(entry)

            # Pinned llama-cpp-python returns a generator before _create_completion
            # normally runs. Keep the boundary observer active during generator
            # creation too, so the shim remains correct if that implementation
            # detail ever differs within the audited source representation.
            self._set_active(entry)
            try:
                gen = self._orig_chat(*args, **kwargs)
            finally:
                self._clear_active()

            def observed_stream():
                try:
                    while True:
                        self._set_active(entry)
                        try:
                            chunk = next(gen)
                        except StopIteration:
                            entry["completed"] = True
                            break
                        finally:
                            self._clear_active()
                        yield chunk
                finally:
                    entry["effective_seed_after_call"] = getattr(self.llm, "_seed", None)
                    with self._lock:
                        self.trace.append(entry)

            return observed_stream()

        self.llm._init_sampler = sampler_shim
        self.llm.create_chat_completion = chat_shim

    def uninstall(self):
        if self._orig_chat is not None:
            self.llm.create_chat_completion = self._orig_chat
            self._orig_chat = None
        if self._orig_sampler is not None:
            self.llm._init_sampler = self._orig_sampler
            self._orig_sampler = None

    def begin_question(self, qid, replicate_id):
        with self._lock:
            if self.qid is not None:
                raise RuntimeError("begin_question called while another question is active")
            self.qid = str(qid)
            self.replicate_id = str(replicate_id)
            self.helper_index = 0
            self.call_index = 0
            self.trace = []

    def end_question(self, require_final=True):
        with self._lock:
            trace = list(self.trace)
            self.qid = None
            self.replicate_id = None
            self.helper_index = 0
            self.call_index = 0
            self.trace = []
        if require_final:
            finals = [e for e in trace if e.get("role") == FINAL_ROLE]
            if len(finals) != 1:
                raise RuntimeError(
                    "expected exactly one streamed final-answer call, observed %d" % len(finals)
                )
        return trace

    def drain_unscoped(self):
        """Return and clear traces collected while no benchmark question was active."""
        with self._lock:
            if self.qid is not None:
                raise RuntimeError("cannot drain unscoped trace while a question is active")
            trace = list(self.trace)
            self.trace = []
        return trace

    def verify_trace(self, trace, require_final=True):
        problems = []
        finals = [e for e in trace if e.get("role") == FINAL_ROLE]
        if require_final and len(finals) != 1:
            problems.append("expected exactly one final_answer call; saw %d" % len(finals))

        for e in trace:
            role = e.get("role")
            requested = e.get("requested_seed")
            if e.get("preexisting_seed") is not None:
                problems.append("%s: caller supplied preexisting seed %r" %
                                (role, e.get("preexisting_seed")))
            if not e.get("injected"):
                problems.append("%s: seed was not injected" % role)
            if requested in (None, 0, LLAMA_DEFAULT_SEED):
                problems.append("%s: invalid/reserved requested seed %r" % (role, requested))

            obs = e.get("sampler_init_observations") or []
            if not obs:
                problems.append("%s: _init_sampler boundary was not observed" % role)
            for o in obs:
                if o.get("seed_before_init") != requested:
                    problems.append(
                        "%s: _seed before sampler init was %r, requested %r"
                        % (role, o.get("seed_before_init"), requested)
                    )
                if o.get("sampler_get_seed_error"):
                    problems.append(
                        "%s: sampler.get_seed failed: %s"
                        % (role, o.get("sampler_get_seed_error"))
                    )
                if o.get("sampler_get_seed") != requested:
                    problems.append(
                        "%s: sampler reports seed %r, requested %r"
                        % (role, o.get("sampler_get_seed"), requested)
                    )
                if o.get("seed_after_init") != requested:
                    problems.append(
                        "%s: _seed after sampler init was %r, requested %r"
                        % (role, o.get("seed_after_init"), requested)
                    )

            if e.get("effective_seed_after_call") != requested:
                problems.append(
                    "%s: post-call _seed %r, requested %r"
                    % (role, e.get("effective_seed_after_call"), requested)
                )
            if not e.get("completed"):
                problems.append("%s: completion did not finish cleanly" % role)

        return problems

    @staticmethod
    def verify_unscoped_explicit(trace):
        """Validate direct explicit-seed probes without requiring controller injection."""
        problems = []
        for e in trace:
            requested = e.get("requested_seed")
            if requested in (None, 0, LLAMA_DEFAULT_SEED):
                problems.append("%s: invalid explicit seed %r" % (e.get("role"), requested))
            obs = e.get("sampler_init_observations") or []
            if not obs:
                problems.append("%s: no sampler-boundary observation" % e.get("role"))
            for o in obs:
                if o.get("seed_before_init") != requested:
                    problems.append("%s: _seed before sampler init was %r, explicit seed %r" %
                                    (e.get("role"), o.get("seed_before_init"), requested))
                if o.get("sampler_get_seed_error"):
                    problems.append("%s: sampler.get_seed failed: %s" %
                                    (e.get("role"), o.get("sampler_get_seed_error")))
                if o.get("sampler_get_seed") != requested:
                    problems.append("%s: sampler reports %r, explicit seed %r" %
                                    (e.get("role"), o.get("sampler_get_seed"), requested))
                if o.get("seed_after_init") != requested:
                    problems.append("%s: _seed after sampler init was %r, explicit seed %r" %
                                    (e.get("role"), o.get("seed_after_init"), requested))
            if e.get("effective_seed_after_call") != requested:
                problems.append("%s: post-call _seed %r, explicit seed was %r" %
                                (e.get("role"), e.get("effective_seed_after_call"), requested))
            if not e.get("completed"):
                problems.append("%s: completion did not finish" % e.get("role"))
        return problems

    @staticmethod
    def final_entry(trace):
        finals = [e for e in trace if e.get("role") == FINAL_ROLE]
        return finals[0] if len(finals) == 1 else None
