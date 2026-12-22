"""A tiny made-up history in the dataset's own file format, so no test downloads anything."""
import json

import pytest

from lsrep import data, tokens

START = "2026-01-0{}T09:00:00+00:00"


def key(family, turn, required, evidence, *, old=(), never=False, repeat=0, kind="update"):
    return dict(family=family, type=kind, checkpoint_turn=turn, repeat_index=repeat, question=f"{family}?", expected_abstention=never,
                reference=dict(required=required, superseded=list(old), citations=[dict(turn=t, role="user") for t in evidence]))


@pytest.fixture
def toy(tmp_path, monkeypatch):
    d = tmp_path / "data" / "synthetic" / "TOY"
    d.mkdir(parents=True)
    said = ["the kiln is due 12 March", "nice weather", "the kiln moved to 19 March", "my cat is Biscuit"]
    (d / "conversation.json").write_text(json.dumps([dict(turn_number=n, timestamp=START.format(n), prompt=u, response=f"ok {n}") for n, u in enumerate(said, 1)]))
    (d / "keys.json").write_text(json.dumps([key("kiln", 2, ["12 March"], [1]), key("cat", 2, [], [], never=True, kind="negative")]))
    (d / "four_points").mkdir()
    (d / "four_points" / "keys.json").write_text(json.dumps([key("kiln", 4, ["19 March"], [1, 3], old=["12 March"], repeat=1)]))
    monkeypatch.setenv("LSREP_DATA", str(tmp_path / "data"))
    monkeypatch.setitem(data.SUITES, "synthetic", ("TOY",))
    monkeypatch.setattr("lsrep.frame.count", lambda text: len(text.split()))       # words, not the downloaded tokenizer
    monkeypatch.setattr("lsrep.score.count", lambda text: len(text.split()))
    monkeypatch.setattr("lsrep.run.count", lambda text: len(text.split()))
    for cached in (data.folder, data.load):
        cached.cache_clear()
    yield tmp_path
    for cached in (data.folder, data.load):
        cached.cache_clear()
