"""Every measure from the command line to the report, with a stand-in model behind a real HTTP address."""
import json
import threading
from http.server import BaseHTTPRequestHandler, HTTPServer

import pytest

from lsrep import cli, data, run

ASKS = [dict(id="ctl@2", kind="control", type="small_talk", checkpoint_turn=2, question="tell me a joke")]


@pytest.fixture
def model(toy, monkeypatch):
    (toy / "data" / "synthetic" / "TOY" / "asks.json").write_text(json.dumps(ASKS))
    (toy / "data" / "synthetic" / "TOY" / "fact_ledger.json").write_text(json.dumps([dict(value="the kiln moved to 19 March", valid_from_turn=3)]))
    data.ledger.cache_clear()
    monkeypatch.setattr("lsrep.llm.count", lambda text: len(text.split()))
    monkeypatch.setattr("lsrep.cli.encoder", lambda: None)
    seen = []

    class Server(BaseHTTPRequestHandler):
        def do_POST(self):
            body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            system, user = body["messages"][0]["content"], body["messages"][-1]["content"]
            kind = ("judge" if system.startswith("You grade") else "claims" if system.startswith("CLAIMS are") else
                    "control" if system.startswith("A user sent MESSAGE") else "answer")
            seen.append(kind)
            if kind == "judge":
                late = "19 March" in json.loads(user)["REQUIRED"]
                said = dict(grade="incorrect" if late else "correct", superseded_used=late, abstained="cat" in user, unsupported_claims=["made up"] if late else [])
            elif kind == "claims":
                said = dict(claims=[dict(id="C1", stated_by=[], found=False)])
            elif kind == "control":
                said = dict(better="B" if json.loads(user)["A"] == "with memory" else "A")
            else:
                held = "RETRIEVED CONTEXT" in json.dumps(body["messages"])
                said = None
            text = json.dumps(said) if said else ("with" if held else "without") + " memory"
            self.send_response(200)
            self.end_headers()
            self.wfile.write(json.dumps(dict(choices=[dict(message=dict(content=text), finish_reason="stop")], usage=dict(prompt_tokens=10))).encode())

        def log_message(self, *a):
            pass
    http = HTTPServer(("127.0.0.1", 0), Server)
    threading.Thread(target=http.serve_forever, daemon=True).start()
    yield f"http://127.0.0.1:{http.server_port}/v1", seen
    http.shutdown()


def go(toy, url, *more):
    return cli.main(["run", "recall_all:RecallAll", "--suite", "TOY", "--out", str(toy / "out"), "--answer", "m", "--judge", "m",
                     "--answer-url", url, "--judge-url", url, "--workers", "2", *more])


@pytest.fixture
def memory(toy, monkeypatch):
    (toy / "recall_all.py").write_text("from lsrep import Piece\nclass RecallAll:\n    def __init__(self): self.t = []\n    def add(self, turn): self.t.append(turn)\n"
                                       "    def recall(self, q, when): return [Piece(t.user, [t.number]) for t in self.t]\n")
    monkeypatch.syspath_prepend(str(toy))


def test_every_measure_from_command_to_report(toy, model, memory, capsys):
    url, seen = model
    assert go(toy, url, "--measure", "all") == 0
    report = capsys.readouterr().out
    # three questions and one message that needs no memory: answered; the message answered again without memory, compared in both orders
    assert {k: seen.count(k) for k in ("answer", "judge", "claims", "control")} == dict(answer=5, judge=3, claims=1, control=2)
    row = next(x for x in report.split("\n") if x.startswith("| synthetic |"))
    head = next(x for x in report.split("\n") if x.startswith("| Suite |"))
    got = dict(zip([c.strip() for c in head.split("|")], [c.strip().split(" [")[0] for c in row.split("|")]))
    assert got["Right %"] == "66.7" and got["Old value %"] == "100.0" and got["Evidence found %"] == "100.0"
    assert got["With an invented claim %"] == "33.3" and got["Memory fetched when not needed %"] == "100.0" and got["Worse for having memory %"] == "100.0"
    before = len(seen)
    assert go(toy, url, "--measure", "all") == 0
    assert len(seen) == before                                             # finished: nothing is asked, or paid for, twice


def test_accuracy_alone_asks_for_nothing_else(toy, model, memory, capsys):
    url, seen = model
    assert go(toy, url, "--measure", "accuracy") == 0
    assert set(seen) == {"answer", "judge"} and "Evidence" not in capsys.readouterr().out
    assert not (run.lines(toy / "out" / "TOY" / "claims.jsonl"))
