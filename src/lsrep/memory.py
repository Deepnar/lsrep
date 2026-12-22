"""The memory under test: two methods, `add` and `recall`.

    class MyMemory:
        def add(self, turn): ...                    # one exchange: turn.number, turn.when, turn.user, turn.assistant
        def recall(self, question, when): ...       # the text to put in the prompt: a list of str or Piece

Return a `Piece` with `turns` (the exchanges it came from) and LSREP can also tell whether the memory
found the evidence, with no model at all. Both methods may be `async`. Optional: `close()`, and
`save(folder)` / `load(folder)`, with which a stopped run continues instead of replaying from turn 1.

A memory in another language, or behind a server, needs no Python: see HttpMemory.
"""
import asyncio
import importlib
import inspect
import sys
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Iterable, Protocol


@dataclass(frozen=True)
class Turn:
    """One exchange: what the user said and what the assistant answered."""
    number: int
    when: datetime
    user: str
    assistant: str


@dataclass
class Piece:
    """One thing a memory puts in the prompt. `turns`: the exchanges it came from, if the memory knows."""
    text: str
    turns: list = field(default_factory=list)


class Memory(Protocol):
    def add(self, turn: Turn) -> None: ...
    def recall(self, question: str, when: datetime) -> Iterable: ...


class HttpMemory:
    """A memory behind a server that answers three POST requests with JSON bodies:

        /reset   {"history"}                                  -> forget everything
        /add     {"turn", "when", "user", "assistant"}        -> store one exchange (answer once it is stored)
        /recall  {"question", "when"}                         -> {"pieces": [{"text", "turns"}]}

    `when` is ISO 8601 with a timezone. A slow store is fine: `timeout` is in seconds per request."""

    def __init__(self, url, timeout=1800.0, history=None):
        import httpx
        self.client = httpx.Client(base_url=url.rstrip("/"), timeout=timeout)
        self.post("/reset", history=history)

    def post(self, path, **body):
        reply = self.client.post(path, json=body)
        reply.raise_for_status()
        return reply.json() if reply.content else {}

    def add(self, turn):
        self.post("/add", turn=turn.number, when=turn.when.isoformat(), user=turn.user, assistant=turn.assistant)

    def recall(self, question, when):
        found = self.post("/recall", question=question, when=when.isoformat())
        return [Piece(p["text"], p.get("turns") or []) for p in found["pieces"]]

    def close(self):
        self.client.close()


def build(spec, history=None, options=None):
    """A memory from its name: a built-in baseline, "http://host:port", or "module:Class" (your own file
    beside you works: "my_memory:MyMemory")."""
    from . import baselines
    options = dict(options or {})
    if spec.startswith(("http://", "https://")):
        return HttpMemory(spec, history=history, **options)
    if spec in baselines.BUILT_IN:
        return baselines.BUILT_IN[spec](**options)
    if ":" not in spec:
        raise SystemExit(f"unknown memory {spec!r}: use one of {', '.join(baselines.BUILT_IN)}, a URL, or module:Class")
    module, name = spec.split(":", 1)
    if str(Path.cwd()) not in sys.path:
        sys.path.insert(0, str(Path.cwd()))
    return getattr(importlib.import_module(module), name)(**options)


class Driver:
    """Calls a memory's methods, plain or async, on one event loop, and turns what it recalls into Pieces."""

    def __init__(self, memory):
        self.memory, self.loop = memory, None

    def call(self, name, *args):
        value = getattr(self.memory, name)(*args)
        if inspect.isawaitable(value):
            self.loop = self.loop or asyncio.new_event_loop()
            value = self.loop.run_until_complete(value)
        return value

    def can(self, *names):
        return all(callable(getattr(self.memory, n, None)) for n in names)

    def recall(self, question, when):
        found = self.call("recall", question, when)
        if found is None:
            return []
        if isinstance(found, str):
            found = [found]
        return [p if isinstance(p, Piece) else Piece(str(p)) for p in found if (p.text if isinstance(p, Piece) else p)]

    def close(self):
        if self.can("close"):
            self.call("close")
        if self.loop:
            self.loop.close()
            self.loop = None
