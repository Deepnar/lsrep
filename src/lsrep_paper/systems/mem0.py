"""Mem0 (open source, 2.2.1), as the paper ran it: its user's facts, from both sides of every exchange.

    pip install 'lsrep[paper-mem0]'
    lsrep run lsrep_paper.systems.mem0:Mem0 --suite lite --out runs/mem0

Open-source Mem0 takes no date and reads "yesterday" against today's clock, so each exchange is stored with its modules'
clock set to the moment it happened. Mem0's own code and prompts are unchanged.
"""
import gc
import json
import shutil
from datetime import datetime, timezone
from pathlib import Path

from lsrep import Piece

from . import base

USER = "user"


class session_clock:
    """The clock a library's modules read, set to one session's time while it is ingested — as if the
    session were happening now. Only the modules' `datetime` name is swapped; their code is untouched."""

    def __init__(self, when, modules):
        self.when, self.modules, self.saved = when, modules, []

    def __enter__(self):
        when = self.when

        class Fixed(datetime):
            @classmethod
            def now(cls, tz=None):
                return when.astimezone(tz) if tz else when.replace(tzinfo=None)
        self.saved = [(m, m.datetime) for m in self.modules]
        for m in self.modules:
            m.datetime = Fixed
        return self

    def __exit__(self, *exc):
        for m, real in self.saved:
            m.datetime = real
        return False


class Mem0:
    """Ollama for the model and the embedder, Qdrant on disk. A piece's turns: Mem0's own history of that memory,
    whose time stamps each name one exchange."""

    def __init__(self, folder):
        base.ready()
        self.folder, self.turn_at = Path(folder), {}
        self.open()

    def open(self):
        from mem0 import Memory
        self.m = Memory.from_config(dict(
            llm=dict(provider="ollama", config=dict(model=base.MODEL, ollama_base_url=base.OLLAMA, temperature=0)),
            embedder=dict(provider="ollama", config=dict(model=base.EMBEDDER, ollama_base_url=base.OLLAMA)),
            vector_store=dict(provider="qdrant", config=dict(path=str(self.folder / "qdrant"), embedding_model_dims=768, on_disk=True)),
            history_db_path=str(self.folder / "history.db")))
        chat = self.m.llm.client.chat
        self.m.llm.client.chat = lambda *a, **k: chat(*a, **{**k, "think": False})

    def add(self, turn):
        import mem0.configs.prompts
        import mem0.memory.main
        self.turn_at[turn.when.astimezone(timezone.utc).isoformat()] = turn.number
        with session_clock(turn.when, (mem0.configs.prompts, mem0.memory.main)):
            self.m.add(base.messages(turn), user_id=USER, metadata=dict(exchange=f"turn-{turn.number}", date=turn.when.isoformat()))

    def recall(self, question, when):
        found = self.m.search(question, filters=dict(user_id=USER), top_k=base.MEMORIES)
        date = lambda i: (i.get("metadata") or {}).get("date")
        return [Piece(f"- {i.get('memory', '')}" + (f" (from {date(i)[:10]})" if date(i) else ""), self.turns(i["id"]))
                for i in (found.get("results", found) if isinstance(found, dict) else found)]

    def turns(self, memory):
        stamps = [h.get("created_at") if h.get("event") == "ADD" else h.get("updated_at")
                  for h in self.m.history(memory) if h.get("event") in ("ADD", "UPDATE")]
        return sorted({self.turn_at[t] for t in stamps if t in self.turn_at})

    def close(self):
        if self.m is not None:
            self.m.vector_store.client.close()
            self.m.close()
            self.m = None
            gc.collect()

    def save(self, folder):
        self.close()
        shutil.copytree(self.folder, folder, dirs_exist_ok=True)
        (Path(folder) / "turns.json").write_text(json.dumps(self.turn_at))
        self.open()

    def load(self, folder):
        self.close()
        shutil.rmtree(self.folder)
        shutil.copytree(folder, self.folder, ignore=shutil.ignore_patterns("turns.json"))
        self.turn_at = json.loads((Path(folder) / "turns.json").read_text())
        self.open()
