"""What the paper's Mem0, Graphiti and A-Mem plug-ins share.

All three ran with the same background model and embedder as the paper: gemma4:e4b with a 131,072-token window and
nomic-embed-text, both on a local Ollama, every call at temperature 0. Before a run, make the tag they expect
(Ollama's default window is smaller and it cuts a longer prompt without saying so):

    ollama pull gemma4:e4b && ollama pull nomic-embed-text
    printf 'FROM gemma4:e4b\\nPARAMETER num_ctx 131072\\n' | ollama create gemma4-e4b-z4 -f -
"""
import json
import os
import urllib.request

os.environ.setdefault("MEM0_TELEMETRY", "False")               # both report usage to their makers unless told not to
os.environ.setdefault("GRAPHITI_TELEMETRY_ENABLED", "false")

OLLAMA = os.environ.get("OLLAMA_HOST_URL", "http://localhost:11434")
MODEL, WINDOW, EMBEDDER = "gemma4-e4b-z4", 131_072, "nomic-embed-text"
MEMORIES = 10                                     # how many each system is asked for, as in the paper


def ready():
    """Stop before anything is stored when the model is missing or its window is short."""
    try:
        request = urllib.request.Request(f"{OLLAMA}/api/show", data=json.dumps(dict(model=MODEL)).encode(), headers={"Content-Type": "application/json"})
        settings = json.loads(urllib.request.urlopen(request, timeout=30).read()).get("parameters", "")
    except OSError as exc:
        raise SystemExit(f"Ollama has no {MODEL} ({exc}); see lsrep_paper/systems/base.py for the two commands that make it") from exc
    window = next((int(x.split()[1]) for x in settings.splitlines() if x.startswith("num_ctx")), None)
    if window != WINDOW:
        raise SystemExit(f"{MODEL} has num_ctx {window}, not {WINDOW}: it would cut long prompts silently")


def messages(turn):
    return [dict(role=role, content=text) for role, text in (("user", turn.user), ("assistant", turn.assistant)) if text]


def named(turn):
    """The exchange as Graphiti and A-Mem read text: each message says who wrote it."""
    return [f"{m['role']}: {m['content']}" for m in messages(turn)]
