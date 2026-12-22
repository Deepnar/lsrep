"""The protocol: at checkpoint T the memory holds exactly turns 1..T, and a stopped run goes on where it stopped."""
import json
import sys
import types

import pytest

from lsrep import Piece, data, run


class Log:
    made = []

    def __init__(self):
        self.events = []
        Log.made.append(self)

    def add(self, turn):
        self.events.append(turn.number)

    def recall(self, question, when):
        self.events.append(question)
        return [Piece(f"held {[e for e in self.events if isinstance(e, int)]}", [n for n in self.events if isinstance(n, int)])]


@pytest.fixture
def memory(monkeypatch):
    module = types.ModuleType("toy_memory")
    module.Log, Log.made = Log, []
    monkeypatch.setitem(sys.modules, "toy_memory", module)
    return module


def test_questions_come_before_the_next_turn(toy, memory):
    run.replay("TOY", "toy_memory:Log", toy / "out")
    assert Log.made[0].events == [1, 2, "cat?", "kiln?", 3, 4, "kiln?"]


def test_a_finished_history_is_not_run_again(toy, memory):
    run.replay("TOY", "toy_memory:Log", toy / "out")
    run.replay("TOY", "toy_memory:Log", toy / "out")
    assert len(Log.made) == 1


def test_a_stopped_run_asks_only_what_is_missing(toy, memory):
    out = toy / "out"
    run.replay("TOY", "toy_memory:Log", out, limit=2)
    with open(out / "TOY" / "recalled.jsonl", "a") as f:
        f.write('{"ask": "kiln@4')                                   # a stop in the middle of a line
    run.replay("TOY", "toy_memory:Log", out)
    assert Log.made[1].events == [1, 2, 3, 4, "kiln?"]
    assert [r["ask"] for r in run.lines(out / "TOY" / "recalled.jsonl")] == ["cat@2#0", "kiln@2#0", "kiln@4#1"]


def test_a_memory_that_can_save_goes_on_from_its_save(toy, memory):
    class Saving(Log):
        def save(self, folder):
            (folder / "e").write_text(json.dumps(self.events))

        def load(self, folder):
            self.events = json.loads((folder / "e").read_text())
    memory.Saving = Saving
    run.replay("TOY", "toy_memory:Saving", toy / "out", limit=2)
    run.replay("TOY", "toy_memory:Saving", toy / "out")
    assert Log.made[1].events == [1, 2, "cat?", "kiln?", 3, 4, "kiln?"]


def test_an_async_memory_works(toy, memory):
    class Slow(Log):
        async def add(self, turn):
            Log.add(self, turn)

        async def recall(self, question, when):
            return "one text"
    memory.Slow = Slow
    run.replay("TOY", "toy_memory:Slow", toy / "out")
    assert run.lines(toy / "out" / "TOY" / "pieces.jsonl")[0]["text"] == "one text"


def test_a_memory_that_cites_the_future_is_stopped(toy, memory):
    class Ahead(Log):
        def recall(self, question, when):
            return [Piece("later", [3])]
    memory.Ahead = Ahead
    with pytest.raises(SystemExit, match=r"cites turns \[3\] when only 1..2"):
        run.replay("TOY", "toy_memory:Ahead", toy / "out")


def test_a_run_never_mixes_settings(toy):
    run.settle(toy / "out", dict(memory="a", answer=None))
    run.settle(toy / "out", dict(memory="a", answer=dict(name="m")))       # a model added later is fine
    with pytest.raises(SystemExit, match="other settings"):
        run.settle(toy / "out", dict(memory="b", answer=None))


def test_a_question_is_asked_when_the_person_comes_back(toy):
    h = data.load("TOY")
    assert h.asked_at(2) == h.turns[2].when
    assert 1 <= (h.asked_at(4) - h.turns[3].when).days <= 3


def test_the_prompt_holds_the_memory_and_the_question(toy, memory):
    run.replay("TOY", "toy_memory:Log", toy / "out")
    prompts = {a.id: m for a, m in run.prompts("TOY", toy / "out")}
    last = prompts["kiln@4#1"]
    assert last[-1] == dict(role="user", content="kiln?")
    assert last[-3]["content"] == "=== RETRIEVED CONTEXT ===\nheld [1, 2, 3, 4]"
    assert [m["role"] for m in last][:3] == ["system", "user", "assistant"]


def test_a_limit_without_questions_says_so(toy, memory):
    with pytest.raises(SystemExit, match="the first ones come after turn 2"):
        run.replay("TOY", "toy_memory:Log", toy / "out", limit=1)
