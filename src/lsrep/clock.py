"""When things happen in a replay: the sessions of a history, and the moment a question is asked.

Every published history carries its own calendar. A session is a run of turns without a gap of six hours;
each session's last turn is a checkpoint. A question is asked when the person comes back: at the next
turn's time, or, after the last turn, a fixed 1 to 3 days later (the paper's seeded gap).
"""
import hashlib
from datetime import datetime, timedelta

SEED = "ice-z2-declared-clock-1"                 # the paper's policy name: it seeds the last gap, so it never changes
GAP_DAYS = (1, 2, 3)
SESSION_GAP = timedelta(hours=6)


def parse(stamp):
    return datetime.fromisoformat(stamp.replace("Z", "+00:00"))


def session_ends(times):
    """The last turn (1-based) of every session."""
    return [i for i in range(1, len(times) + 1) if i == len(times) or times[i] - times[i - 1] >= SESSION_GAP]


def after_last(history, sessions):
    """The gap between the last turn and a question asked after it."""
    seed = hashlib.sha256(f"{SEED}|{history}|{sessions}".encode()).digest()
    return timedelta(days=GAP_DAYS[seed[0] % len(GAP_DAYS)])


def asked_at(history, times, checkpoint):
    if checkpoint < len(times):
        return times[checkpoint]
    return times[-1] + after_last(history, len(session_ends(times)) + 1)
