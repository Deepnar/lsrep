"""The model client: what is retried, what is an error, and a prompt the server cut."""
import json
import threading
from http.server import BaseHTTPRequestHandler, HTTPServer

import pytest

from lsrep import llm


@pytest.fixture
def server(monkeypatch):
    monkeypatch.setattr(llm, "count", lambda text: len(text.split()))
    monkeypatch.setattr(llm.time, "sleep", lambda s: None)
    replies, seen = [], []

    class Server(BaseHTTPRequestHandler):
        def do_POST(self):
            seen.append((json.loads(self.rfile.read(int(self.headers["Content-Length"]))), self.headers.get("Authorization")))
            status, body = replies.pop(0)
            self.send_response(status)
            self.end_headers()
            self.wfile.write(json.dumps(body).encode())

        def log_message(self, *a):
            pass
    http = HTTPServer(("127.0.0.1", 0), Server)
    threading.Thread(target=http.serve_forever, daemon=True).start()
    yield llm.Model("m", f"http://127.0.0.1:{http.server_port}/v1", key_env="LSREP_TEST_KEY"), replies, seen
    http.shutdown()


def said(text, tokens=10, finish="stop"):
    return 200, dict(choices=[dict(message=dict(content=text), finish_reason=finish)], usage=dict(prompt_tokens=tokens))


ASK = [dict(role="user", content="hello")]


def test_a_busy_server_is_asked_again(server, monkeypatch):
    model, replies, seen = server
    monkeypatch.setenv("LSREP_TEST_KEY", "k")
    replies += [(503, {}), said(""), said("yes")]
    assert model(ASK) == ("yes", dict(prompt_tokens=10))
    assert len(seen) == 3 and seen[0][1] == "Bearer k" and seen[0][0]["temperature"] == 0


def test_a_refusal_and_a_cut_reply_are_errors_not_answers(server):
    model, replies, _ = server
    replies += [(401, dict(error="bad key")), said("half an ans", finish="length")]
    with pytest.raises(llm.ModelError, match="401"):
        model(ASK)
    with pytest.raises(llm.ModelError, match="cut at"):
        model(ASK)


def test_a_silently_cut_prompt_stops_the_run(server):
    model, replies, _ = server
    replies += [said("an answer", tokens=2_048)]
    with pytest.raises(SystemExit, match="cut the prompt without saying so"):
        model([dict(role="user", content="word " * 9_000)])
