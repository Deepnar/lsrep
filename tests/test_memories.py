"""Ways to bring a memory: a class, a server, the built-in baselines."""
import json
import threading
from datetime import datetime, timezone
from http.server import BaseHTTPRequestHandler, HTTPServer

import pytest

from lsrep import baselines, memory
from lsrep.memory import Turn

T = lambda n, u, a="ok": Turn(n, datetime(2026, 1, n, tzinfo=timezone.utc), u, a)


def test_a_server_needs_only_three_calls():
    calls = []

    class Server(BaseHTTPRequestHandler):
        def do_POST(self):
            calls.append((self.path, json.loads(self.rfile.read(int(self.headers["Content-Length"])))))
            body = json.dumps(dict(pieces=[dict(text="cat: Biscuit", turns=[1])]) if self.path == "/m/recall" else {}).encode()
            self.send_response(200)
            self.end_headers()
            self.wfile.write(body)

        def log_message(self, *a):
            pass
    server = HTTPServer(("127.0.0.1", 0), Server)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    try:
        driver = memory.Driver(memory.build(f"http://127.0.0.1:{server.server_port}/m", history="S3"))
        driver.call("add", T(1, "my cat is Biscuit"))
        assert driver.recall("cat?", T(2, "").when) == [memory.Piece("cat: Biscuit", [1])]
        driver.close()
    finally:
        server.shutdown()
    assert [c[0] for c in calls] == ["/m/reset", "/m/add", "/m/recall"]
    assert calls[0][1] == {"history": "S3"} and calls[1][1]["when"] == "2026-01-01T00:00:00+00:00"


@pytest.fixture
def by_words(monkeypatch):
    monkeypatch.setattr(baselines, "count", lambda text: len(text.split()))


def test_vector_search_ranks_and_keeps_to_its_budget(by_words):
    encode = lambda texts: [[t.count("cat"), t.count("dog"), 0.1] for t in texts]
    m = baselines.VectorSearch(budget=16, encode=encode)
    for n, u in enumerate(("cat cat", "dog", "cat dog"), 1):
        m.add(T(n, u, ""))
    found = m.recall("cat", None)
    assert [p.turns for p in found] == [[1], [3]]                          # best first; the third would pass the budget
    assert found[0].text == "[source recorded: 2026-01-01T00:00:00Z] [User, turn 1] cat cat"


def test_long_context_keeps_the_newest_in_order(by_words):
    m = baselines.LongContext(budget=16)
    for n in (1, 2, 3):
        m.add(T(n, "word", ""))
    assert [p.turns for p in m.recall("?", None)] == [[2], [3]]


def test_an_unknown_memory_says_what_is_possible():
    with pytest.raises(SystemExit, match="vector, long, recent"):
        memory.build("nothing")
