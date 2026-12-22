"""One run: replay each history into the memory, ask at every checkpoint, then answer and grade.

At checkpoint T the memory holds exactly exchanges 1..T, and every question of T is asked before T+1 goes in.
Everything is saved as it happens, so the same command continues a stopped run:

    <out>/run.json                    what was run; a run is never continued with other settings
    <out>/<history>/recalled.jsonl    per question: the pieces recalled, in order (texts once, in pieces.jsonl)
    <out>/<history>/answers.jsonl     per question: the answer
    <out>/<history>/grades.jsonl      per question: the judge's verdict
"""
import hashlib
import inspect
import json
import shutil
import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

from . import data, frame, grade, memory as M
from .llm import ModelError
from .tokens import count


def say(text):
    print(text, file=sys.stderr, flush=True)


def lines(path):
    """The rows of a JSONL file; a last line cut by a stop is dropped, and its work is done again."""
    if not path.exists():
        return []
    text = path.read_text(encoding="utf-8")
    whole = text[:text.rfind("\n") + 1]
    if whole != text:
        path.write_text(whole, encoding="utf-8")
    return [json.loads(x) for x in whole.split("\n") if x]


def append(path, row):
    with open(path, "a", encoding="utf-8") as f:
        f.write(json.dumps(row, ensure_ascii=False) + "\n")


def settle(out, settings):
    """Write what this run is, or check that it is still the same one."""
    path = out / "run.json"
    if path.exists():
        before = json.loads(path.read_text())
        changed = [k for k, v in settings.items() if v is not None and before.get(k) not in (None, v)]
        if changed:
            raise SystemExit(f"{out} was run with other settings ({', '.join(f'{k}: {before[k]!r}' for k in changed)}): use another --out")
        settings = {k: v if v is not None else before.get(k) for k, v in settings.items()}
    out.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(settings, indent=1) + "\n")


def make_memory(spec, name, options, d):
    """The memory, given its own folder when it wants one (a `folder` argument)."""
    options = dict(options)
    if ":" in spec and not spec.startswith("http"):
        module, cls = spec.split(":", 1)
        if str(Path.cwd()) not in sys.path:
            sys.path.insert(0, str(Path.cwd()))
        made = getattr(__import__(module, fromlist=[cls]), cls)
        if "folder" in inspect.signature(made).parameters and "folder" not in options:
            store = d / "store"
            shutil.rmtree(store, ignore_errors=True)                 # LSREP's own folder: rebuilt from turn 1 or from a save
            store.mkdir(parents=True)
            options["folder"] = store
    return M.Driver(M.build(spec, history=name, options=options))


def replay(name, spec, out, options=None, limit=None):
    """Replay one history and save what the memory recalls for each question."""
    h, d = data.load(name), out / name
    d.mkdir(parents=True, exist_ok=True)
    asks = [a for a in h.asks if not limit or a.checkpoint <= limit]
    if not asks:
        raise SystemExit(f"{name}: no question is asked in the first {limit} turns; the first ones come after turn {h.asks[0].checkpoint}")
    done = {r["ask"] for r in lines(d / "recalled.jsonl")}
    todo = {}
    for a in asks:
        if a.id not in done:
            todo.setdefault(a.checkpoint, []).append(a)
    if not todo:
        return
    known = {r["id"] for r in lines(d / "pieces.jsonl")}
    driver = make_memory(spec, name, options or {}, d)
    saves, start = driver.can("save", "load"), 0
    if saves and (d / "saved" / "turn").exists():
        start = int((d / "saved" / "turn").read_text())
        if start < min(todo):
            driver.call("load", d / "saved" / "memory")
        else:                                                         # a question before the save is missing: from the start
            start = 0
    last, began = max(todo), time.time()
    try:
        for turn in h.turns[start:last]:
            driver.call("add", turn)
            for a in todo.get(turn.number, ()):
                t0 = time.time()
                pieces = driver.recall(a.question, h.asked_at(a.checkpoint))
                late = sorted({n for p in pieces for n in p.turns if not 1 <= n <= a.checkpoint})
                if late:
                    raise SystemExit(f"{name}: the memory cites turns {late[:5]} when only 1..{a.checkpoint} have happened")
                ids = []
                for p in pieces:
                    i = hashlib.sha256(json.dumps([p.text, sorted(p.turns)]).encode()).hexdigest()[:16]
                    if i not in known:
                        known.add(i)
                        append(d / "pieces.jsonl", dict(id=i, turns=sorted(p.turns), text=p.text))
                    ids.append(i)
                append(d / "recalled.jsonl", dict(ask=a.id, pieces=ids, seconds=round(time.time() - t0, 3)))
            if turn.number in todo:
                say(f"{name}: turn {turn.number}/{last}, {round(time.time() - began)} s")
                if saves:
                    fresh = d / "saved.tmp"
                    shutil.rmtree(fresh, ignore_errors=True)
                    (fresh / "memory").mkdir(parents=True)
                    driver.call("save", fresh / "memory")
                    (fresh / "turn").write_text(str(turn.number))
                    shutil.rmtree(d / "saved", ignore_errors=True)
                    fresh.rename(d / "saved")
    finally:
        driver.close()


def prompts(name, out):
    """{ask id: the messages the answering model gets}, rebuilt from what was saved."""
    h, d = data.load(name), out / name
    texts = {r["id"]: M.Piece(r["text"], r["turns"]) for r in lines(d / "pieces.jsonl")}
    asks = {a.id: a for a in h.asks}
    for r in lines(d / "recalled.jsonl"):
        a = asks[r["ask"]]
        yield a, frame.messages(h.turns[:a.checkpoint], [texts[i] for i in r["pieces"]], a.question, h.asked_at(a.checkpoint))


def in_parallel(jobs, work, save, workers, label):
    """Every job done once and saved as it lands. What still fails after the retries is counted aloud and left for the
    next run of the same command; when most calls fail, the run stops: that is an outage, not a result."""
    failed, landed = 0, 0
    with ThreadPoolExecutor(workers) as pool:
        waiting = {pool.submit(work, j): j for j in jobs}
        for f in as_completed(waiting):
            try:
                save(waiting[f], f.result())
                landed += 1
            except ModelError as exc:
                failed += 1
                say(f"WARNING: {label}: {exc}")
                if failed >= 10 and failed > landed:
                    pool.shutdown(cancel_futures=True)
                    raise SystemExit(f"{label}: {failed} of {failed + landed} calls failed; stopping. Last: {exc}")
            if (failed + landed) % 50 == 0:
                say(f"{label}: {landed}/{len(jobs)}" + (f", {failed} failed" if failed else ""))
    if failed:
        say(f"WARNING: {label}: {failed} left undone; run the same command again")


def answer(name, out, model, workers):
    d = out / name
    done = {r["ask"] for r in lines(d / "answers.jsonl")}
    jobs = [(a, m) for a, m in prompts(name, out) if a.id not in done]
    in_parallel(jobs, lambda j: model(j[1]),
                lambda j, r: append(d / "answers.jsonl", dict(ask=j[0].id, answer=r[0], prompt_tokens=r[1].get("prompt_tokens"))),
                workers, f"{name}: answers")


def judge(name, out, model, workers):
    d, asks = out / name, {a.id: a for a in data.load(name).asks}
    done = {r["ask"] for r in lines(d / "grades.jsonl")}
    jobs = [r for r in lines(d / "answers.jsonl") if r["ask"] not in done]

    def verdict(row):
        for _ in range(3):
            v = grade.parse(model(grade.request(asks[row["ask"]], row["answer"]))[0])
            if v:
                return v
        raise ModelError(f"no usable verdict in three replies on {row['ask']}")
    in_parallel(jobs, verdict, lambda row, v: append(d / "grades.jsonl", dict(ask=row["ask"], **v)), workers, f"{name}: grades")


def size(name, out):
    """(questions, prompt tokens) still to be answered: what a run is about to cost."""
    done = {r["ask"] for r in lines(out / name / "answers.jsonl")}
    left = [sum(count(m["content"]) for m in ms) for a, ms in prompts(name, out) if a.id not in done]
    return len(left), sum(left)
