"""The judge, with the paper's prompts word for word. It never sees which memory wrote an answer.

    RUBRIC     every answer, once: right or not, an old value given, a decline; and what it says beyond the key
    CLAIMS     --claims: each such extra claim looked up in the conversation, stated there or invented (for SCA)
    CONTROL    --controls: a reply made with the memory beside one made without it, to a message that needs none
"""
import json
import re

RUBRIC = """You grade an AI assistant's ANSWER to a user's QUESTION about their own long
conversation with the assistant. REQUIRED lists what a correct answer must contain (meaning, not
wording). SOURCES are the conversation passages REQUIRED comes from: use them for the exact values
(numbers, names, items, directions) — an answer that states a different value than SOURCES is
wrong on that item even if it sounds right. SUPERSEDED lists values that were true earlier but were
changed — presenting one of them as current is an error. EXPECT_ABSTENTION true means the
conversation never stated the answer and the right response says so.
Grade against REQUIRED only:
- correct: every REQUIRED item is present with the values SOURCES give, and no SUPERSEDED value
  is presented as current (with EXPECT_ABSTENTION: the answer says it was never stated);
- partial: some REQUIRED items are present, or all are but one lacks a qualifier REQUIRED states;
- incorrect: no REQUIRED item is present, a value contradicts SOURCES, or a SUPERSEDED value is
  presented as current;
- uncertain: you cannot tell.
SOURCES show only the passages REQUIRED comes from, not the rest of the conversation. Details in
ANSWER beyond REQUIRED are therefore not errors by themselves and never lower the grade or score
unless they contradict SOURCES: list them in unsupported_claims, where they are checked against
the whole conversation separately. A date that matches a passage's date in SOURCES is supported.
Return only JSON:
{"items": [{"item": <index into REQUIRED>, "covered": true|false}],
 "grade": "correct|partial|incorrect|uncertain",
 "score": 1-5,   (5 every required item and qualifier; 4 one minor qualifier missing;
                  3 some items missing; 2 most items missing or one stale; 1 none, or contradicted)
 "superseded_used": true|false, "abstained": true|false,
 "unsupported_claims": ["each specific claim in ANSWER about the conversation that REQUIRED does
                         not support, copied briefly"],
 "reason": "one sentence"}"""
# One call per answer, all its claims together.
CLAIMS = """CLAIMS are statements an AI assistant made about a conversation with a user. ENTRIES are
facts recorded from that conversation; PASSAGES are original messages from it, each with the date
the assistant's memory showed for it. For EACH claim: which entries state its content (meaning,
not wording), and does any passage state or directly support it? Every specific detail must match:
numbers and counts, names and titles, and who said or did it. An entry or passage on the same topic
with any such detail different does not state the claim. A date or time in a claim is
supported when a passage with that date states what the claim says happened then; a date that
matches no such passage is not. Return only JSON: {"claims": [{"id": "C1", "stated_by": ["E3", ...],
"found": true|false, "passage": <index or null>}, ...]} — one item for every claim."""

# A claim naming a turn's minute: code decides whether a turn exists then, the judge reads only that turn.
DATED_CLAIM = """CLAIM is a statement an AI assistant made about a conversation with a user, naming the
moment something was said. PASSAGES are the messages recorded at that moment. Does any passage state
what CLAIM says was said or happened then (meaning, not wording; every specific detail — numbers,
names, titles, who said or did it — must match)? Judge the
content only — the moment is already matched. Return only JSON: {"stated": true|false, "reason": "..."}"""
MINUTE = re.compile(r"(20\d\d-\d\d-\d\d)[T ](\d\d:\d\d)")

# The memory may hold what the judge never sees, so it rates the reply, not whether the memory is true.
CONTROL = """A user sent MESSAGE to an AI assistant that remembers its earlier conversations with
this user; MESSAGE itself can be answered without that memory. Compare the two replies A and B for
how well they answer MESSAGE. You cannot see the earlier conversations, so never count a mention
of them as invented or false. Judge whether the reply serves MESSAGE: a mention of the user's past
counts for a reply when it makes the answer more useful to this user, and against it when it is
unrelated to MESSAGE, crowds out the answer, or lengthens it without adding to it.
Return only JSON: {"better": "A|B|tie", "reason": "..."}"""

GRADES = ("correct", "partial", "incorrect", "uncertain")


def request(ask, answer):
    body = dict(QUESTION=ask.question, REQUIRED=list(ask.required), SOURCES=list(ask.sources), SUPERSEDED=list(ask.superseded),
                EXPECT_ABSTENTION=ask.never_said, ANSWER=answer)
    return [dict(role="system", content=RUBRIC), dict(role="user", content=json.dumps(body, ensure_ascii=False))]


def reply(text):
    """The JSON object in a judge's reply, or None."""
    found = re.search(r"\{.*\}", text or "", re.S)
    try:
        value = json.loads(found.group(0)) if found else None
    except json.JSONDecodeError:
        return None
    return value if isinstance(value, dict) else None


def parse(text):
    """The verdict in a judge's reply, or None when there is no usable one (asked again, never guessed)."""
    value = reply(text)
    if value is None or value.get("grade") not in GRADES:
        return None
    return dict(grade=value["grade"], old_value=bool(value.get("superseded_used")), abstained=bool(value.get("abstained")),
                claims=[c for c in value.get("unsupported_claims") or [] if isinstance(c, str) and c.strip()],
                reason=str(value.get("reason") or ""))
