"""The judge: one call per answer, with the paper's rubric word for word.

It sees the question, the key, the passages the key rests on and the answer; never which memory it was."""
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
GRADES = ("correct", "partial", "incorrect", "uncertain")


def request(ask, answer):
    body = dict(QUESTION=ask.question, REQUIRED=list(ask.required), SOURCES=list(ask.sources), SUPERSEDED=list(ask.superseded),
                EXPECT_ABSTENTION=ask.never_said, ANSWER=answer)
    return [dict(role="system", content=RUBRIC), dict(role="user", content=json.dumps(body, ensure_ascii=False))]


def parse(text):
    """The verdict in a judge's reply, or None when there is no usable one (asked again, never guessed)."""
    found = re.search(r"\{.*\}", text or "", re.S)
    try:
        value = json.loads(found.group(0)) if found else None
    except json.JSONDecodeError:
        return None
    if not isinstance(value, dict) or value.get("grade") not in GRADES:
        return None
    return dict(grade=value["grade"], old_value=bool(value.get("superseded_used")), abstained=bool(value.get("abstained")),
                reason=str(value.get("reason") or ""))
