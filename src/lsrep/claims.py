"""The claim check: is a detail the answer adds stated anywhere in the conversation, or invented?

As in the paper: a claim is looked up in the history's fact ledger and in its messages up to the checkpoint, by shared
words and by meaning; the judge says which of them state it. Found in neither, it is invented. A claim naming the exact
minute of a turn is settled by the clock first. The paper's own test of this check found it calls too many claims
invented, so read the invented share, and SCA, as an upper and a lower limit, not as exact.
"""
import json
import re

from . import data, grade
from .llm import ModelError

NEAREST, ENTRIES, PASSAGES, DATED = 8, 24, 24, 4
WORD = re.compile(r"[a-z0-9]+")
STOP = set("""that this with from have were what when which your about there their they them then than been being would could should
will also into over only some such more most very just like does did done make made said says user assistant""".split())


def words(text):
    return {w for w in WORD.findall(text.lower()) if (len(w) > 3 or w.isdigit()) and w not in STOP}


def in_turn(lists, cap):
    """Each list's first item, then each one's second, and so on: distinct, at most *cap*."""
    picked = []
    for rank in range(max(map(len, lists), default=0)):
        for one in lists:
            if rank < len(one) and one[rank] not in picked:
                picked.append(one[rank])
                if len(picked) == cap:
                    return picked
    return picked


class Checker:
    """One history's messages and facts, ready to be searched. *encode*: texts to vectors, or None for words alone."""

    def __init__(self, history, encode=None):
        self.rows = [(t.number, role, text, t.when.strftime("%Y-%m-%d %H:%M UTC")) for t in history.turns
                     for role, text in (("user", t.user), ("assistant", t.assistant)) if text.strip()]
        self.words = [words(text) for _, _, text, _ in self.rows]
        self.ledger = [(e, words(e["value"])) for e in data.ledger(history.name)]
        self.encode, self.vectors = encode, None
        if encode:
            import numpy as np
            v = np.asarray(encode([text for _, _, text, _ in self.rows]), dtype="float32")
            self.vectors = v / np.maximum(np.linalg.norm(v, axis=1, keepdims=True), 1e-12)

    def near(self, claim, within):
        """The messages most like a claim: those of the time it names, then by shared words and by meaning in turn."""
        mine = words(claim)
        lists = [sorted((i for i in within if mine & self.words[i]), key=lambda i: (-len(mine & self.words[i]), i))[:NEAREST]]
        if self.encode:
            import numpy as np
            q = np.asarray(self.encode([claim]), dtype="float32")[0]
            scores = self.vectors @ (q / max(float(np.linalg.norm(q)), 1e-12))
            lists.append(sorted(within, key=lambda i: -scores[i])[:NEAREST])
        days = re.findall(r"20\d\d-\d\d-\d\d", claim)
        dated = [i for i in in_turn(lists, 2 * NEAREST) if self.rows[i][3][:10] in days]
        dated += [i for d in days for i in [j for j in within if self.rows[j][3][:10] == d and j not in dated][:2]]
        return list(dict.fromkeys(dated + in_turn(lists, 2 * NEAREST)))

    def passage(self, i, n=None):
        turn, role, text, date = self.rows[i]
        return dict(**({} if n is None else dict(index=n)), turn=turn, role=role, date=date, text=text)

    def check(self, claims, checkpoint, model):
        """{claim: "stated" | "invented"} for one answer's claims."""
        out, within, rest = {}, [i for i, r in enumerate(self.rows) if r[0] <= checkpoint], []
        for claim in claims:
            minutes = [f"{d} {h}" for d, h in grade.MINUTE.findall(claim)]
            if not minutes:
                rest.append(claim)
                continue
            then = [i for i in within if self.rows[i][3][:16] in minutes][:DATED]
            if not then:
                out[claim] = "invented"                                   # no turn at that minute
                continue
            stated = self.ask(model, grade.DATED_CLAIM, dict(CLAIM=claim, PASSAGES=[self.passage(i) for i in then]),
                              lambda v: v.get("stated") if isinstance(v.get("stated"), bool) else None)
            out[claim] = "stated" if stated else "invented"
        if rest:
            known = [(e, w) for e, w in self.ledger if e["valid_from_turn"] <= checkpoint]
            facts = in_turn([sorted(range(len(known)), key=lambda i: -len(words(c) & known[i][1]))[:NEAREST] for c in rest], ENTRIES)
            shown = in_turn([self.near(c, within) for c in rest], PASSAGES)
            ids = {f"C{n}": c for n, c in enumerate(rest, 1)}
            body = dict(CLAIMS=[dict(id=i, text=c) for i, c in ids.items()],
                        ENTRIES=[dict(id=f"E{n}", text=known[i][0]["value"]) for n, i in enumerate(facts, 1)],
                        PASSAGES=[self.passage(i, n) for n, i in enumerate(shown)])

            def every(v):
                rows = {str(r.get("id")): r for r in v.get("claims") or [] if isinstance(r, dict)}
                return rows if set(rows) >= set(ids) else None            # a claim left out: asked again
            rows = self.ask(model, grade.CLAIMS, body, every)
            for i, c in ids.items():
                out[c] = "stated" if rows[i].get("stated_by") or rows[i].get("found") is True else "invented"
        return out

    @staticmethod
    def ask(model, system, body, use):
        for _ in range(3):
            v = grade.reply(model([dict(role="system", content=system), dict(role="user", content=json.dumps(body, ensure_ascii=False))])[0])
            v = None if v is None else use(v)
            if v is not None:
                return v
        raise ModelError("no usable claim verdict in three replies")
