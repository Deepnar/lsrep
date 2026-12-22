"""A-Mem, the memory layer its paper evaluated (WujiangXu/A-mem at b31a1dd, fetched and checked by vendor.py).

    pip install 'lsrep[paper-amem]'
    lsrep run lsrep_paper.systems.amem:AMem --suite lite --out runs/amem

One note per message, each through A-Mem's own note writing and linking, its MiniLM embedder and its retriever.
"""
import importlib.util
import pickle
import sys
import time
from pathlib import Path

from lsrep import Piece

from . import base
from .vendor import fetch

TIMEOUT = 180                                     # its calls set none, and a reply that never ends waited ten minutes


class ModelUnreachable(BaseException):
    """A model call that could not connect, retried and still failing. A BaseException, so it passes
    A-Mem's own `except Exception` — which would save the note EMPTY and carry on — and stops the
    stage; the next run resumes from the last snapshot. Found 2026-11-22: in Z4's night run ~200 refused
    calls per history wrote blank notes (no keywords, context, tags, links) into A-Mem's A and S3, and
    nothing stopped (TRAPS 162)."""


CONNECT_WAITS = (5, 15, 30)                        # seconds before each retry of a call that failed to connect


def reaching(send, connect_error, timeout_error, waits=CONNECT_WAITS, sleep=time.sleep):
    """*send* with its failed connections retried, then raised as ModelUnreachable. A timeout is not
    one: it stays the system's own counted fallback (a reply that never ends), as does any other error."""
    def call(**kw):
        for wait in (*waits, None):
            try:
                return send(**kw)
            except timeout_error:
                raise
            except connect_error as exc:
                if wait is None:
                    raise ModelUnreachable(f"model call failed to connect {len(waits) + 1} times: {exc}") from exc
                print(f"WARNING: model call failed to connect ({exc}); retry in {wait}s", file=sys.stderr, flush=True)
                sleep(wait)
    return call


class AMem:
    """A piece: one note, with the exchange its message came from."""

    def __init__(self):
        base.ready()
        spec = importlib.util.spec_from_file_location("amem_memory_layer", fetch())
        self.mod = importlib.util.module_from_spec(spec)
        sys.modules[spec.name] = self.mod         # by name, so its notes can be saved
        spec.loader.exec_module(self.mod)
        import litellm
        litellm.request_timeout = TIMEOUT
        # In the paper's runs (Ollama 0.32) this call never made the model think. From 0.40 on it does, unless told not to, and is
        # several times slower.
        # Not explained yet (2026-12-22): on Ollama 0.40.22 the same model links far more notes than in the paper's run, about 3 for
        # each of S1's first 50 against 0.2, thinking or not, so more linked notes come back beside each hit.
        plain = lambda **kw: litellm.completion(**{"think": False, **kw})
        self.mod.completion = reaching(plain, litellm.APIConnectionError, litellm.Timeout)
        self.mod.FAILURES.clear()
        self.m = self.mod.AgenticMemorySystem(model_name="all-MiniLM-L6-v2", llm_backend="ollama", llm_model=base.MODEL)
        self.note_turn = {}
        llm = self.m.llm_controller.llm
        llm.api_base = base.OLLAMA
        real = llm.get_completion
        llm.get_completion = lambda prompt, response_format=None, temperature=0.7: real(prompt, response_format, temperature=0)

    def add(self, turn):
        for text in base.named(turn):
            self.note_turn[self.m.add_note(text, time=turn.when.strftime("%Y-%m-%d %H:%M"))] = turn.number

    def recall(self, question, when):
        """A-Mem's own search result, cut at its note boundaries: each hit, then the notes it links to."""
        if not self.m.memories:
            return []
        notes, k, found = list(self.m.memories.values()), base.MEMORIES, []
        for i in self.m.retriever.search(question, k):
            found.append(notes[i])
            j = 0
            for n in notes[i].links:
                if not self.mod.valid_link(n, len(notes)):
                    continue
                found.append(notes[n])
                if j >= k:
                    break
                j += 1
        line = lambda m: (f"talk start time:{m.timestamp}memory content: {m.content}memory context: {m.context}"
                          f"memory keywords: {m.keywords}memory tags: {m.tags}\n")
        return [Piece("- " + line(m), [self.note_turn[m.id]] if m.id in self.note_turn else []) for m in found]

    def close(self):
        failed = sum(self.mod.FAILURES.values())
        if failed:                                # its code turns a failed call into an empty note; never let that pass unseen
            print(f"WARNING: A-Mem wrote {failed} empty results after failed model calls: {dict(self.mod.FAILURES)}", file=sys.stderr)

    def save(self, folder):
        d = Path(folder)
        self.m.retriever.save(str(d / "retriever.pkl"), str(d / "embeddings.npy"))
        with open(d / "notes.pkl", "wb") as f:
            pickle.dump(dict(memories=self.m.memories, evo_cnt=self.m.evo_cnt, failures=dict(self.mod.FAILURES), note_turn=self.note_turn), f)

    def load(self, folder):
        d = Path(folder)
        with open(d / "notes.pkl", "rb") as f:    # LSREP's own save, never a file from elsewhere
            state = pickle.load(f)
        self.m.memories, self.m.evo_cnt, self.note_turn = state["memories"], state["evo_cnt"], state["note_turn"]
        self.mod.FAILURES.clear()
        self.mod.FAILURES.update(state["failures"])
        self.m.retriever.load(str(d / "retriever.pkl"), str(d / "embeddings.npy"))
