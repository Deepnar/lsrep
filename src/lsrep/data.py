"""The published histories, questions and answer keys (Hugging Face: Deepnar/lsrep)."""
import json
import os
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

from . import clock
from .memory import Turn

DATASET = "Deepnar/lsrep"
REVISION = "f9706c9f80292cd94a5b75a3399f883283d1aceb"        # pinned: the same questions and keys for everyone
SYNTHETIC = ("S1", "S2", "S3", "S4", "S5", "S6", "S7", "S9")   # S8 is S1 rewritten formally: beside S1, never in a total
PEOPLE = ("STORY", "NOVEL", "VIDEO", "CIRCUIT", "STUDENT", "DEMAND")
SUITES = {"lite": ("S3", "S6", "DEMAND"), "synthetic": SYNTHETIC, "people": PEOPLE, "all": SYNTHETIC + PEOPLE}


@dataclass(frozen=True)
class Ask:
    """One question at one moment, with the key that is right at that moment."""
    id: str
    family: str                 # the question; its asks at different turns share it
    type: str
    checkpoint: int             # asked after this turn
    question: str
    required: tuple             # what a right answer must contain
    superseded: tuple           # values that were true earlier and no longer are
    evidence: frozenset         # the turns the key rests on
    sources: tuple              # the passages themselves, for the judge
    never_said: bool            # the history never states it: the right answer says so


@dataclass(frozen=True)
class History:
    name: str
    turns: tuple
    asks: tuple

    @property
    def times(self):
        return [t.when for t in self.turns]

    def asked_at(self, checkpoint):
        return clock.asked_at(self.name, self.times, checkpoint)


@lru_cache(maxsize=None)
def folder(name):
    """Where one history's files are: $LSREP_DATA (a copy of the dataset), else downloaded once and cached."""
    group = "six_people" if name in PEOPLE else "synthetic"
    root = os.environ.get("LSREP_DATA")
    if not root:
        from huggingface_hub import snapshot_download
        root = snapshot_download(DATASET, repo_type="dataset", revision=REVISION, allow_patterns=[f"{group}/{name}/*"])
    path = Path(root) / group / name
    if not (path / "conversation.json").exists():
        raise SystemExit(f"no history {name!r} in {root}: use one of {', '.join(SUITES['all'] + ('S8',))}")
    return path


def key_id(key):
    return f"{key['family']}@{key['checkpoint_turn']}#{key['repeat_index']}"


def make_ask(key, turns):
    ref, sources = key["reference"], []
    for c in ref.get("citations") or []:
        if c.get("turn") is None:
            continue
        turn = turns[c["turn"] - 1]
        quote = c.get("quote") or (turn.user if c.get("role") == "user" else turn.assistant)
        sources.append(dict(turn=c["turn"], role=c.get("role"), date=turn.when.strftime("%Y-%m-%d %H:%M UTC"), text=quote))
    return Ask(id=key_id(key), family=key["family"], type=key["type"], checkpoint=key["checkpoint_turn"], question=key["question"],
               required=tuple(ref.get("required") or ()), superseded=tuple(ref.get("superseded") or ()),
               evidence=frozenset(s["turn"] for s in sources), sources=tuple(sources), never_said=bool(key.get("expected_abstention")))


@lru_cache(maxsize=None)
def load(name):
    """One history: its turns, and every question at every point it is asked."""
    d = folder(name)
    read = lambda f: json.loads((d / f).read_text(encoding="utf-8")) if (d / f).exists() else []
    turns = tuple(Turn(r["turn_number"], clock.parse(r["timestamp"]), r["prompt"] or "", r["response"] or "") for r in read("conversation.json"))
    keys = {key_id(k): k for k in read("keys.json") + read("four_points/keys.json")}
    asks = sorted((make_ask(k, turns) for k in keys.values()), key=lambda a: (a.checkpoint, a.id))
    return History(name, turns, tuple(asks))


def suite(spec):
    """History names from a suite name or a comma-separated list."""
    names = []
    for part in spec.split(","):
        names += SUITES.get(part, (part,))
    return list(dict.fromkeys(names))
