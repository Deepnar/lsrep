"""The prompt every memory is read in: the same system text, recent turns and question; only the memory differs.

The system text and the evidence position are the paper's, word for word. The recent window is LSREP's own rule
(the paper used ICE's, which varies with the prompt budget): this sitting plus one turn before it, at most
RECENT_TOKENS tokens.
"""
from datetime import timezone

from . import clock
from .tokens import count

RECENT_TOKENS, RECENT_TURNS = 4_000, 40
HEADER = "=== RETRIEVED CONTEXT ==="
ACK = "Understood — I have the background context. What would you like to know?"
SYSTEM = (
    "Current date and time (UTC): {now}. Memory timestamps distinguish source recording, import, learning and validity; they are not "
    "necessarily the dates of events described in the text. You have access to the user's conversation history below, shown as a sequence of "
    "earlier user/assistant message pairs, followed by retrieved background context, followed by the user's CURRENT question as the final "
    "message in this conversation. The final message is the ONLY one you are answering right now — earlier messages are history for context, "
    "not the question to respond to. Think step-by-step through all the relevant facts before answering. When facts have changed over time (a "
    "role was reassigned, a name changed, a decision was reversed), mention the earlier version and what it changed to. Retrieved memory "
    "fragments are prefixed with the date they were written, like [2025-11-04]; facts may show (since YYYY-MM) or a [Timeline: …] history. Use "
    "these dates to order events and to tell earlier versions from the current one. Be specific — reference chapter numbers, timestamps, or "
    "quotes from the context. Answer accurately, thoroughly and in deep detail, drawing on the given context to make the response complete and "
    "well-grounded.")


def stamp(when):
    return when.astimezone(timezone.utc).isoformat(timespec="seconds").replace("+00:00", "Z")


def dated(turn):
    return f"[source recorded: {stamp(turn.when)}] "


def recent(turns, budget=RECENT_TOKENS):
    """The newest turns already on screen when the question is asked, oldest first."""
    ends = clock.session_ends([t.when for t in turns])
    start = (ends[-2] if len(ends) > 1 else 0) + 1                    # this sitting's first turn
    chosen, used = [], 0
    for turn in reversed(turns[max(0, start - 2):][-RECENT_TURNS:]):    # and one turn before it
        cost = count(dated(turn) + turn.user) + count(turn.assistant)
        if used + cost > budget:
            break
        chosen.append(turn)
        used += cost
    return chosen[::-1]


def messages(turns, pieces, question, now, recent_tokens=RECENT_TOKENS):
    out = [dict(role="system", content=SYSTEM.format(now=stamp(now)))]
    for t in recent(turns, recent_tokens) if recent_tokens else ():
        out += [dict(role="user", content=dated(t) + t.user), dict(role="assistant", content=t.assistant)]
    if pieces:
        block = "\n\n".join(p.text for p in pieces)
        out += [dict(role="user", content=f"{HEADER}\n{block}"), dict(role="assistant", content=ACK)]
    return out + [dict(role="user", content=question)]
