"""Scores, the paper's: how many answers are right, and whether the memory brought the evidence at all.

    right          the judge calls the answer fully correct (the paper's ACC)
    found          the share of the turns a key rests on that reached the prompt; needs no model and no judge
    complete       every one of them did
    old value      of the questions whose fact had changed, how often the replaced value was given as current
    never said     of the questions about something never mentioned, how often the answer says so
    lost           right when asked, wrong when asked again later

Every interval is a 95% bootstrap over questions: all asks of one question are drawn together, because they are not
independent. A comparison is paired: the same asks, one memory minus the other.
"""
import random
from collections import defaultdict

from . import data, frame, run

RESAMPLES, SEED = 2000, 20261204


def outcomes(out, names):
    """{(history, ask id): what happened}, for every question the run asked."""
    seen = {}
    for name in names:
        h, d = data.load(name), out / name
        turns_of = {r["id"]: set(r["turns"]) for r in run.lines(d / "pieces.jsonl")}
        grades = {r["ask"]: r for r in run.lines(d / "grades.jsonl")}
        tokens = {r["ask"]: r.get("prompt_tokens") for r in run.lines(d / "answers.jsonl")}
        asks = {a.id: a for a in h.asks}
        for r in run.lines(d / "recalled.jsonl"):
            a = asks[r["ask"]]
            recalled = set().union(*(turns_of[i] for i in r["pieces"])) if r["pieces"] else set()
            shown = {t.number for t in frame.recent(h.turns[:a.checkpoint])}
            seen[(name, a.id)] = outcome(a, grades.get(a.id), recalled if recalled or not r["pieces"] else None, shown, tokens.get(a.id))
    return seen


def outcome(ask, verdict, recalled, shown=frozenset(), tokens=None):
    """*recalled*: the turns the memory's pieces name, or None when it names none (then `found` is unknown, not zero)."""
    got = None if recalled is None else (recalled | set(shown)) & ask.evidence
    looks = bool(ask.evidence) and not ask.never_said and got is not None
    return dict(family=ask.family, type=ask.type, checkpoint=ask.checkpoint, tokens=tokens,
                found=len(got) / len(ask.evidence) if looks else None, complete=float(got == ask.evidence) if looks else None,
                right=None if verdict is None else float(verdict["grade"] == "correct"),
                old=float(verdict["old_value"]) if verdict and ask.superseded else None,
                declined=float(verdict["abstained"]) if verdict and ask.never_said else None)


def mean(values):
    values = [v for v in values if v is not None]
    return sum(values) / len(values) if values else None


def interval(by_family):
    """95% bootstrap of the mean, families drawn whole."""
    groups = [(sum(v), len(v)) for v in by_family.values() if v]
    if len(groups) < 2:
        return None
    rng, means = random.Random(SEED), []
    for _ in range(RESAMPLES):
        drawn = rng.choices(groups, k=len(groups))
        means.append(sum(s for s, _ in drawn) / sum(n for _, n in drawn))
    means.sort()
    return means[int(0.025 * len(means))], means[int(0.975 * len(means)) - 1]


def spread(seen, field):
    """(mean, interval, how many) of one measure."""
    groups = defaultdict(list)
    for (h, _), o in seen.items():
        if o[field] is not None:
            groups[(h, o["family"])].append(o[field])
    n = sum(map(len, groups.values()))
    return (sum(map(sum, groups.values())) / n if n else None), interval(groups), n


def lost(seen):
    """Of the answers right at one ask, the share wrong at the same question's next ask."""
    rows = defaultdict(list)
    for (h, _), o in seen.items():
        if o["right"] is not None:
            rows[(h, o["family"])].append((o["checkpoint"], o["right"]))
    steps = [b for r in rows.values() for (_, a), (_, b) in zip(sorted(r), sorted(r)[1:]) if a]
    return 1 - mean(steps) if steps else None


def difference(a, b, field):
    """Paired: a minus b on the asks both have. (difference, interval, how many)"""
    groups = defaultdict(list)
    for k in a.keys() & b.keys():
        if a[k][field] is not None and b[k][field] is not None:
            groups[(k[0], a[k]["family"])].append(a[k][field] - b[k][field])
    n = sum(map(len, groups.values()))
    return (sum(map(sum, groups.values())) / n if n else None), interval(dict(sorted(groups.items()))), n


def pct(v, signed=False):
    return "–" if v is None else f"{100 * v:+.1f}" if signed else f"{100 * v:.1f}"


def span(ci, signed=False):
    return "" if ci is None else f" [{pct(ci[0], signed)}, {pct(ci[1], signed)}]"


def report(seen):
    """The run as Markdown."""
    out = ["| Suite | Asked | Right % | Evidence found % | All of it % | Old value % | Never said: declined % | Lost when asked again % | Prompt tokens |",
           "|---|--:|--:|--:|--:|--:|--:|--:|--:|"]
    names = sorted({h for h, _ in seen})
    groups = [(s, [n for n in names if n in data.SUITES[s]]) for s in ("synthetic", "people")]
    groups += [(n, [n]) for n in names]
    for label, members in groups:
        part = {k: o for k, o in seen.items() if k[0] in members}
        if not part:
            continue
        cells = [spread(part, f) for f in ("right", "found")]
        tokens = mean(o["tokens"] for o in part.values())
        out.append(f"| {label} | {len(part):,} | " + " | ".join(pct(m) + span(ci) for m, ci, _ in cells) + " | " + " | ".join(
            pct(x) for x in (spread(part, "complete")[0], spread(part, "old")[0], spread(part, "declined")[0], lost(part)))
            + f" | {'–' if tokens is None else f'{tokens:,.0f}'} |")
    kinds = sorted({o["type"] for o in seen.values()})
    out += ["", "| Question type | Asked | Right % | Evidence found % |", "|---|--:|--:|--:|"]
    for kind in kinds:
        part = {k: o for k, o in seen.items() if o["type"] == kind}
        out.append(f"| {kind} | {len(part):,} | {pct(spread(part, 'right')[0])} | {pct(spread(part, 'found')[0])} |")
    ungraded = sum(o["right"] is None for o in seen.values())
    if 0 < ungraded < len(seen):
        out += ["", f"**{ungraded} of {len(seen)} questions have no grade yet**; the shares above leave them out."]
    return "\n".join(out)


def compare(a, b, first, second):
    out = [f"{first} minus {second}, on the questions both were asked:", "", "| Suite | Right, points | Evidence found, points |", "|---|--:|--:|"]
    names = {h for h, _ in a.keys() & b.keys()}
    for label, members in [(s, names & set(data.SUITES[s])) for s in ("synthetic", "people")] + [(n, {n}) for n in sorted(names)]:
        if members:
            pa, pb = ({k: o for k, o in s.items() if k[0] in members} for s in (a, b))
            cells = [difference(pa, pb, f) for f in ("right", "found")]
            out.append(f"| {label} | " + " | ".join(f"{pct(m, True)}{span(ci, True)} (n={n:,})" if n else "–" for m, ci, n in cells) + " |")
    return "\n".join(out)
