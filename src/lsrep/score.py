"""Scores, the paper's. `measures` names them, `lsrep measures` prints them, and a report shows those a run has data for.

Every interval is a 95% bootstrap over questions: all asks of one question are drawn together, because they are not
independent. A comparison is paired: the same asks, one memory minus the other.
"""
import random
from collections import defaultdict

from . import data, frame, run
from .tokens import count

RESAMPLES, SEED = 2000, 20261204
POINTS = (25, 50, 75, 100)
BINS = ((0, 32_000, "under 32K"), (32_000, 128_000, "32K to 128K"), (128_000, 512_000, "128K to 512K"), (512_000, None, "over 512K"))
# name -> (needs, short label, what it says). The paper's abbreviations are in brackets.
MEASURES = {
    "right": ("accuracy", "Right %", "answers the judge calls fully correct (ACC); the headline"),
    "right_or_partly": ("accuracy", "Right or partly %", "the same, partly correct ones counted too"),
    "old": ("accuracy", "Old value %", "of the questions whose answer had changed: the replaced value given as current (OVR)"),
    "confident": ("accuracy", "Never said, answered %", "of the questions about things never said: answered as if they had been (NSR)"),
    "lost": ("accuracy", "Lost when asked again %", "right at one ask, wrong at the same question's next ask"),
    "found": ("evidence", "Evidence found %", "the share of the turns a key rests on that reached the prompt; no model, no judge"),
    "complete": ("evidence", "All of it %", "questions with every one of those turns in the prompt"),
    "top10": ("evidence", "In the first ten %", "evidence found within the ten best pieces"),
    "nothing": ("evidence", "Nothing recalled %", "questions that need the memory and got nothing from it (MDM)"),
    "strict": ("claims", "Right, current, nothing invented %", "supported current accuracy (SCA): a lower limit, as the claim check over-reports inventions"),
    "invented": ("claims", "With an invented claim %", "answers with a detail found nowhere in the history (ICR): an upper limit"),
    "fetched": ("controls", "Memory fetched when not needed %", "messages that need no memory and got some (MDF)"),
    "worse": ("controls", "Worse for having memory %", "of all such messages: the reply is worse than the one made without the memory (NMH)"),
}


def outcomes(out, names):
    """{(history, ask id): what happened}, for every question the run asked."""
    seen = {}
    for name in names:
        h, d = data.load(name), out / name
        read = lambda f: {r["ask"]: r for r in run.lines(d / f)}
        turns_of = {r["id"]: set(r["turns"]) for r in run.lines(d / "pieces.jsonl")}
        recalled, answers, grades, claims, controls = (read(f"{f}.jsonl") for f in ("recalled", "answers", "grades", "claims", "controls"))
        for a in h.asks:
            if a.id in recalled:
                pieces = [turns_of[i] for i in recalled[a.id]["pieces"]]
                shown = {t.number for t in frame.recent(h.turns[:a.checkpoint])}
                seen[(name, a.id)] = outcome(a, grades.get(a.id), pieces, shown, (answers.get(a.id) or {}).get("prompt_tokens"),
                                             (claims.get(a.id) or {}).get("claims"))
        for a in h.controls:
            if a.id in recalled:
                got = bool(recalled[a.id]["pieces"])
                worse = None if got and a.id not in controls else float(got and controls[a.id]["memory"] == "worse")
                seen[(name, a.id)] = dict(family=a.family, type="no memory needed", checkpoint=a.checkpoint, control=True, fetched=float(got),
                                          worse=worse if controls or not got else None)
    return seen


def outcome(ask, verdict, pieces, shown=frozenset(), tokens=None, claims=None):
    """*pieces*: the turns each recalled piece names, best first. When no piece names any, what was found is unknown,
    not zero. *claims*: {extra claim: "stated" or "invented"}, once checked."""
    named = not pieces or any(pieces)
    reached = lambda some: (set().union(*some) | set(shown)) & ask.evidence if some else set(shown) & ask.evidence
    looks = bool(ask.evidence) and not ask.never_said and named
    out = dict(family=ask.family, type=ask.type, checkpoint=ask.checkpoint, tokens=tokens, changed=bool(ask.superseded), current=ask.current,
               found=len(reached(pieces)) / len(ask.evidence) if looks else None,
               complete=float(reached(pieces) == ask.evidence) if looks else None,
               top10=len(reached(pieces[:10])) / len(ask.evidence) if looks else None,
               nothing=None if ask.never_said else float(not pieces))
    if verdict is not None and verdict["grade"] != "uncertain":
        right, old = verdict["grade"] == "correct", bool(verdict["old_value"])
        out.update(right=float(right), right_or_partly=float(verdict["grade"] in ("correct", "partial")),
                   old=float(old) if ask.superseded else None, confident=float(not verdict["abstained"]) if ask.never_said else None)
        if claims is not None or not verdict.get("claims", True):              # checked, or nothing to check
            invented = "invented" in (claims or {}).values()
            out.update(invented=float(invented), strict=float(right and not old and not invented))
    return out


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
        if o.get(field) is not None:
            groups[(h, o["family"])].append(o[field])
    n = sum(map(len, groups.values()))
    return (sum(map(sum, groups.values())) / n if n else None), interval(groups), n


def lost(seen):
    """Of the answers right at one ask, the share wrong at the same question's next ask."""
    rows = defaultdict(list)
    for (h, _), o in seen.items():
        if o.get("right") is not None:
            rows[(h, o["family"])].append((o["checkpoint"], o["right"]))
    steps = [b for r in rows.values() for (_, a), (_, b) in zip(sorted(r), sorted(r)[1:]) if a]
    return 1 - mean(steps) if steps else None


def difference(a, b, field):
    """Paired: a minus b on the asks both have. (difference, interval, how many)"""
    groups = defaultdict(list)
    for k in a.keys() & b.keys():
        if a[k].get(field) is not None and b[k].get(field) is not None:
            groups[(k[0], a[k]["family"])].append(a[k][field] - b[k][field])
    n = sum(map(len, groups.values()))
    return (sum(map(sum, groups.values())) / n if n else None), interval(dict(sorted(groups.items()))), n


def pct(v, signed=False):
    return "–" if v is None else f"{100 * v:+.1f}" if signed else f"{100 * v:.1f}"


def span(ci, signed=False):
    return "" if ci is None else f" [{pct(ci[0], signed)}, {pct(ci[1], signed)}]"


def measured(seen, only=None):
    """The measures this run has data for, in order; *only*: these kinds or names."""
    has = lambda m: any(o.get(m) is not None for o in seen.values()) if m != "lost" else lost(seen) is not None
    return [m for m, (kind, _, _) in MEASURES.items() if (not only or m in only or kind in only) and has(m)]


def value(seen, m):
    return (lost(seen), None, 0) if m == "lost" else spread(seen, m)


def grid(rows, columns, first):
    """One Markdown table: *rows* are (label, outcomes), *columns* measures. Headline measures carry their interval."""
    out = [f"| {first} | Asked | " + " | ".join(MEASURES[m][1] for m in columns) + " |", "|---|" + "--:|" * (len(columns) + 1)]
    for label, part in rows:
        if part:
            cells = [value(part, m) for m in columns]
            out.append(f"| {label} | {len(part):,} | " + " | ".join(pct(v) + (span(ci) if m in ("right", "found", "strict") else "")
                                                                    for m, (v, ci, _) in zip(columns, cells)) + " |")
    return out


def distances(seen):
    """{key: tokens said since the oldest evidence that still holds}."""
    out = {}
    for name in {h for h, _ in seen}:
        turns = data.load(name).turns
        before = [0]
        for t in turns:
            before.append(before[-1] + count(t.user) + count(t.assistant))
        for k, o in seen.items():
            if k[0] == name and o.get("current") and not o.get("control"):
                out[k] = before[o["checkpoint"]] - before[min(o["current"])]
    return out


def at_points(seen):
    """{25, 50, 75, 100: {key: outcome}}: every question first asked by then, at the ask that belongs to that point (at that
    checkpoint, or its first ask when that came at most 5% of the history earlier)."""
    out = {p: {} for p in POINTS}
    asked = defaultdict(list)
    for (h, i), o in seen.items():
        if not o.get("control"):
            asked[(h, o["family"])].append((o["checkpoint"], i))
    for (h, _), asks in asked.items():
        history = data.load(h)
        for p in POINTS:
            cp = history.point(p)
            first = min(asks)
            here = [i for c, i in asks if c == cp] or ([first[1]] if cp - 0.05 * len(history.turns) <= first[0] < cp else [])
            if here:
                out[p][(h, here[0])] = seen[(h, here[0])]
    return out


def report(seen, only=None, details=True):
    """The run as Markdown: suites and histories, then question types, changed facts, distance and the four points."""
    questions = {k: o for k, o in seen.items() if not o.get("control")}
    columns = measured(seen, only)
    if not columns:
        return "Nothing measured yet."
    names = sorted({h for h, _ in seen})
    pick = lambda members: {k: o for k, o in seen.items() if k[0] in members}
    suites = [(s, pick([n for n in names if n in data.SUITES[s]])) for s in ("synthetic", "people")]
    out = grid([*suites, *((n, pick([n])) for n in names)], columns, "Suite")
    if details:
        main = [m for m in columns if m in ("right", "found", "strict")]
        if main:
            kinds = sorted({o["type"] for o in questions.values()})
            out += [""] + grid([(t, {k: o for k, o in questions.items() if o["type"] == t}) for t in kinds]
                               + [("answer had changed", {k: o for k, o in questions.items() if o["changed"]})], main, "Question type")
            far = distances(questions)
            out += [""] + grid([(label, {k: questions[k] for k, d in far.items() if d >= low and (high is None or d < high)})
                                for low, high, label in BINS], main, "Tokens since the evidence")
            out += [""] + grid([(f"{p}%", part) for p, part in at_points(questions).items()], main, "Point in the history")
    tokens = [o["tokens"] for o in questions.values() if o.get("tokens")]
    rights = sum(o.get("right") or 0 for o in questions.values())
    if tokens:
        out += ["", f"Prompt: {sum(tokens) / len(tokens):,.0f} tokens on average" + (f"; {sum(tokens) / rights:,.0f} for each right answer." if rights else ".")]
    graded = sum(o.get("right") is not None for o in questions.values())
    if 0 < graded < len(questions):
        out += ["", f"**{len(questions) - graded} of {len(questions)} questions have no grade** (not graded yet, or the judge could not tell); accuracy leaves them out."]
    return "\n".join(out)


def compare(a, b, first, second, only=None):
    columns = [m for m in measured(a, only) if m in measured(b, only) and m != "lost"]
    out = [f"{first} minus {second}, in points, on the questions both were asked:", "",
           "| Suite | " + " | ".join(MEASURES[m][1] for m in columns) + " |", "|---|" + "--:|" * len(columns)]
    names = {h for h, _ in a.keys() & b.keys()}
    for label, members in [(s, names & set(data.SUITES[s])) for s in ("synthetic", "people")] + [(n, {n}) for n in sorted(names)]:
        if members:
            pa, pb = ({k: o for k, o in s.items() if k[0] in members} for s in (a, b))
            cells = [difference(pa, pb, m) for m in columns]
            out.append(f"| {label} | " + " | ".join(f"{pct(m, True)}{span(ci, True)} (n={n:,})" if n else "–" for m, ci, n in cells) + " |")
    return "\n".join(out)
