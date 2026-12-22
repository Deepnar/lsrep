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
SUITES = {"lite": ("S5", "DEMAND"), "synthetic": SYNTHETIC, "people": PEOPLE, "all": SYNTHETIC + PEOPLE}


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
    evidence: frozenset         # the turns the key rests on, old values' turns too
    current: frozenset          # of those, the turns that hold what is right now
    sources: tuple              # the passages themselves, for the judge
    never_said: bool            # the history never states it: the right answer says so


@dataclass(frozen=True)
class History:
    name: str
    turns: tuple
    asks: tuple                 # the questions, every one at every point it is asked
    controls: tuple = ()        # messages that need no memory

    def point(self, percent):
        """The checkpoint nearest to *percent* of the history."""
        ends = clock.session_ends(self.times)
        return min(ends, key=lambda e: (abs(e - len(self.turns) * percent / 100), e))

    @property
    def times(self):
        return [t.when for t in self.turns]

    def asked_at(self, checkpoint):
        return clock.asked_at(self.name, self.times, checkpoint)


def downloaded(part):
    """The dataset's local copy holding *part*, fetched the first time only (after that, no network is needed)."""
    from huggingface_hub import snapshot_download, try_to_load_from_cache
    kept = isinstance(try_to_load_from_cache(DATASET, f"{part}/keys.json", repo_type="dataset", revision=REVISION), str)
    return snapshot_download(DATASET, repo_type="dataset", revision=REVISION, allow_patterns=[f"{part}/*"], local_files_only=kept)


@lru_cache(maxsize=None)
def folder(name):
    """Where one history's files are: downloaded once and cached, or in $LSREP_DATA: a copy of the dataset, or your own
    histories, one folder each (docs/your-own-history.md)."""
    group, root = "six_people" if name in PEOPLE else "synthetic", os.environ.get("LSREP_DATA")
    if root:
        places = [Path(root) / name, Path(root) / group / name]
    elif name in SUITES["all"] + ("S8",):
        places = [Path(downloaded(f"{group}/{name}")) / group / name]
    else:
        places = []
    found = next((p for p in places if (p / "conversation.json").exists()), None)
    if found is None:
        raise SystemExit(f"no history {name!r}" + (f" in {root}" if root else f": use {', '.join(SUITES['all'] + ('S8',))}, or set LSREP_DATA to your own"))
    return found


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
               evidence=frozenset(s["turn"] for s in sources), sources=tuple(sources),
               current=frozenset(c["turn"] for c in ref.get("citations") or [] if c.get("turn") is not None and c.get("current") is not False), never_said=bool(key.get("expected_abstention")))


@lru_cache(maxsize=None)
def load(name):
    """One history: its turns, and every question at every point it is asked."""
    d = folder(name)
    read = lambda f: json.loads((d / f).read_text(encoding="utf-8")) if (d / f).exists() else []
    turns = tuple(Turn(r["turn_number"], clock.parse(r["timestamp"]), r["prompt"] or "", r["response"] or "") for r in read("conversation.json"))
    keys = {key_id(k): k for k in read("keys.json") + read("four_points/keys.json")}
    asks = sorted((make_ask(k, turns) for k in keys.values()), key=lambda a: (a.checkpoint, a.id))
    controls = {a["id"]: Ask(a["id"], a["id"].split("@")[0], a["type"], a["checkpoint_turn"], a["question"], (), (), frozenset(), frozenset(), (), False)
                for a in read("asks.json") if a["kind"] == "control"}
    return History(name, turns, tuple(asks), tuple(sorted(controls.values(), key=lambda a: (a.checkpoint, a.id))))


@lru_cache(maxsize=None)
def ledger(name):
    """Every fact recorded from one history: {"value", "valid_from_turn"}. The claim check looks claims up in it."""
    path = folder(name) / "fact_ledger.json"
    found = json.loads(path.read_text(encoding="utf-8")) if path.exists() else []
    return [e for e in (found["entries"] if isinstance(found, dict) else found) if e.get("valid_from_turn") is not None]


def suite(spec):
    """History names from a suite name or a comma-separated list."""
    names = []
    for part in spec.split(","):
        names += SUITES.get(part, (part,))
    return list(dict.fromkeys(names))
