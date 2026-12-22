"""Recompute the paper's LSREP numbers from its published records, with this package's own scorer.

The records (Hugging Face: Deepnar/rashomon-recall-runs) hold every saved prompt, answer and grade. No model is called:
what is checked is that the grades, the keys and the scoring give the numbers printed in "Rashomon Recall".

    lsrep paper                     all 14 histories (about 2 GB to download the first time)
    lsrep paper --suite S3,DEMAND   two of them: no paper number to compare with, the same table
"""
import io
import json
import re
import tarfile
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

from lsrep import data, score

RECORDS, REVISION = "Deepnar/rashomon-recall-runs", "74967d87248f870fd2c9fb42016b1a20e3e7501a"
F, Z = "final-run-main/", "z4-run-main/"
MEMORIES = {"Mem0": "mem0", "A-Mem": "amem", "Graphiti": "graphiti"}
ORDER = re.compile(r"\[Verified conversation order: (\d+)")      # names the turn of ICE's cold pieces, saved without one
# "Rashomon Recall": Table 1 (right, Muse set-up), Table 2 (right, Qwen set-up) and the evidence table (found).
PAPER = {
    ("synthetic", "right"): {"ICE": 90.1, "vector": 91.9, "long context": 86.0},
    ("people", "right"): {"ICE": 61.1, "vector": 50.7, "long context": 44.9},
    ("people", "right, Qwen set-up"): {"ICE": 60.1, "vector": 47.4, "ICE 2K": 49.5, "vector 2K": 31.8},
    ("synthetic", "found"): {"ICE": 94.7, "vector": 97.8, "ICE 2K": 83.8, "vector 2K": 80.0, "Mem0": 65.9, "A-Mem": 73.6, "Graphiti": 60.7},
    ("people", "found"): {"ICE": 89.2, "vector": 70.8, "ICE 2K": 63.5, "vector 2K": 38.1, "Mem0": 50.5, "A-Mem": 49.8, "Graphiti": 29.0},
}


def places(h):
    """({measure: [(grades file, {condition: system})]}, [(units folder, system)]) of one history's records."""
    if h in data.PEOPLE:
        grades = {"right": [(f"{F}grade-real-{h}", {"full_default": "ICE", "bare_dated": "vector", "long_dated": "long context"})],
                  "right, Qwen set-up": [(f"{F}vgrade-real-{h}", {"full_default": "ICE", "bare_dated": "vector", "long_dated": "long context"}),
                                         (f"{F}vgrade-l2k-{h}", {"full_b2000": "ICE 2K", "bare_dated_b2000": "vector 2K"}),
                                         *((f"{F}vgrade-{s}-{h}", {s: n}) for n, s in MEMORIES.items())]}
        units = [(f"{F}local-read-real-{h}/units/full_default", "ICE"), (f"{F}local-read-real-{h}/units/bare_dated", "vector"),
                 (f"{F}local-read-2kr-{h}/units/full_b2000", "ICE 2K"), (f"{F}local-read-dated-{h}/units/bare_dated_b2000", "vector 2K")]
        return grades, units + [(f"{Z}local-z4-wrap-{s}-{h}/units/{s}", n) for n, s in MEMORIES.items()]
    dated = {"bare_dated": "vector", "long_dated": "long context"}
    grades = {"right": [(f"{F}grade-{h}", {"full_default": "ICE"}), (f"{F}grade-dated-{h}", dated), (f"{F}grade-4p-{h}", {"full_default": "ICE", **dated})]}
    units = [(f"{F}{folder}-{h}/units/{cond}", n) for folder, cond, n in (
        ("local-read", "full_default", "ICE"), ("local-read-lsrep4p", "full_default", "ICE"), ("local-read-dated", "bare_dated", "vector"),
        ("local-read-lsrep4p", "bare_dated", "vector"), ("local-read-2k", "full_b2000", "ICE 2K"), ("local-read-2kr-4p", "full_b2000", "ICE 2K"),
        ("local-read-dated", "bare_dated_b2000", "vector 2K"), ("local-read-dated-4p", "bare_dated_b2000", "vector 2K"))]
    return grades, units + [(f"{Z}local-z4-wrap{p}-{s}-{h}/units/{s}", n) for n, s in MEMORIES.items() for p in ("", "4p")]


def files(archive):
    """(name, bytes) of every file in a .tar.zst, read as a stream."""
    import zstandard
    with open(archive, "rb") as raw, zstandard.ZstdDecompressor().stream_reader(raw) as plain:
        with tarfile.open(fileobj=io.BufferedReader(plain, 1 << 20), mode="r|") as tar:
            for member in tar:
                yield member.name, lambda m=member: tar.extractfile(m).read()


def history(h, archive):
    """{(measure, system): {(history, ask id): outcome}} of one history."""
    asks = {a.id: a for a in data.load(h).asks}
    grades, units = places(h)
    graded = {f"{folder}/grades.json": (measure, conds) for measure, rows in grades.items() for folder, conds in rows}
    recalled, out = dict(units), {}
    for name, read in files(archive):
        if name in graded:
            measure, conds = graded[name]
            for key, g in json.loads(read())["graded"].items():
                cond, ask = key.split("|", 1)
                if cond in conds and ask in asks and g.get("status") == "graded":
                    said = g.get("claims")                               # {claim: where it was found}, on the runs that checked them
                    verdict = dict(grade=g["grade"], old_value=g.get("superseded_used"), abstained=g.get("abstained"), claims=[1])
                    checked = None if said is None else {c: "invented" if v == "confirmed_invented" else "stated" for c, v in said.items()}
                    out.setdefault((measure, conds[cond]), {})[(h, ask)] = score.outcome(asks[ask], verdict, [], claims=checked)
        elif name.rsplit("/", 1)[0] in recalled:
            unit = json.loads(read())
            ask = asks.get(unit["ask"]["id"])
            if ask is None:
                continue
            turns = [set(p.get("source_turns") or ()) or {int(n) for n in ORDER.findall(p.get("text") or "")} for p in unit["stage"].get("selected") or []]
            out.setdefault(("found", recalled[name.rsplit("/", 1)[0]]), {})[(h, ask.id)] = score.outcome(ask, None, turns if any(turns) else [])
    return out


def archives(folder, names):
    if folder:
        return {h: str(Path(folder) / f"{h}.tar.zst") for h in names}
    from huggingface_hub import hf_hub_download
    return {h: hf_hub_download(RECORDS, f"{h}.tar.zst", repo_type="dataset", revision=REVISION) for h in names}


def table(seen, names):
    """(Markdown, how many numbers differ from the paper's by more than rounding)."""
    out, off, whole = ["| Suite | Measure | System | Here % | Paper % | Questions |", "|---|---|---|--:|--:|--:|"], 0, set(names)
    for suite in ("synthetic", "people"):
        members = [n for n in names if n in data.SUITES[suite]]
        for measure in ("right", "right, Qwen set-up", "found"):
            systems = {s: {k: o for k, o in part.items() if k[0] in members} for (m, s), part in seen.items() if m == measure}
            systems = {s: p for s, p in systems.items() if p}
            for s, part in systems.items():
                value, _, n = score.spread(part, "found" if measure == "found" else "right")
                if value is None:
                    continue
                paper = PAPER.get((suite, measure), {}).get(s) if whole >= set(data.SUITES[suite]) else None
                wrong = paper is not None and abs(100 * value - paper) > 0.0501
                off += wrong
                out.append(f"| {suite} | {measure} | {s} | {100 * value:.1f} | {'–' if paper is None else paper}{' **differs**' if wrong else ''} | {n:,} |")
    return "\n".join(out), off


def main(folder=None, spec="all"):
    names = data.suite(spec)
    where, seen = archives(folder, names), {}
    with ProcessPoolExecutor(min(4, len(names))) as pool:
        for part in pool.map(history, names, (where[n] for n in names)):
            for key, rows in part.items():
                seen.setdefault(key, {}).update(rows)
    text, off = table(seen, names)
    print(text)
    print(f"\n{off} numbers differ from the paper's" if off else "\nEvery number the paper prints is reproduced.")
    return int(bool(off))
