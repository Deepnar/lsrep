"""The baselines every memory should be set beside. Each keeps only the raw messages.

    vector   plain vector search: every message its own piece, dated, ranked by cosine, packed to a budget
    long     the newest messages that fit a 256K-token window, in order
    recent   nothing: only the turns already on screen
"""
from .frame import dated
from .memory import Piece
from .tokens import count

EMBEDDER, EMBEDDER_REVISION = "Qwen/Qwen3-Embedding-0.6B", "97b0c614be4d77ee51c0cef4e5f07c00f9eb65b3"


def pieces_of(turn):
    """A turn's messages as the prompt shows them: when, who, which turn, what."""
    return [(text, Piece(f"{dated(turn)}[{who}, turn {turn.number}] {text}", [turn.number]))
            for who, text in (("User", turn.user.strip()), ("Assistant", turn.assistant.strip())) if text]


class VectorSearch:
    """Whole messages, cosine order, taken while they fit `budget` tokens."""

    def __init__(self, budget=2_000, encode=None):
        self.budget, self.encode = int(budget), encode or sentence_encoder()
        self.waiting, self.rows, self.vectors = [], [], None

    def add(self, turn):
        self.waiting += pieces_of(turn)

    def recall(self, question, when):
        import numpy as np
        if self.waiting:                              # embedded together, once, before the first question that needs them
            new = np.asarray(self.encode([t for t, _ in self.waiting]), dtype="float32")
            new /= np.maximum(np.linalg.norm(new, axis=1, keepdims=True), 1e-12)
            self.vectors = new if self.vectors is None else np.vstack([self.vectors, new])
            self.rows += [p for _, p in self.waiting]
            self.waiting = []
        if self.vectors is None:
            return []
        query = np.asarray(self.encode([question]), dtype="float32")[0]
        scores = self.vectors @ (query / max(np.linalg.norm(query), 1e-12))
        chosen, used = [], 0
        for i in np.argsort(-scores, kind="stable"):
            cost = count(self.rows[i].text)
            if used + cost <= self.budget:
                chosen.append(self.rows[i])
                used += cost
        return chosen


class LongContext:
    """No memory at all, only a long window."""

    def __init__(self, budget=250_000):
        self.budget, self.rows = int(budget), []

    def add(self, turn):
        self.rows += [p for _, p in pieces_of(turn)]

    def recall(self, question, when):
        chosen, used = [], 0
        for piece in reversed(self.rows):
            used += count(piece.text)
            if used > self.budget:
                break
            chosen.append(piece)
        return chosen[::-1]


class RecentOnly:
    def add(self, turn):
        pass

    def recall(self, question, when):
        return []


BUILT_IN = {"vector": VectorSearch, "long": LongContext, "recent": RecentOnly}
_encoder = None


def sentence_encoder():
    """The paper's embedding model, loaded once for the whole run."""
    global _encoder
    if _encoder is None:
        try:
            from sentence_transformers import SentenceTransformer
        except ImportError as exc:
            raise SystemExit("the vector baseline needs its embedding model: pip install 'lsrep[vector]'") from exc
        model = SentenceTransformer(EMBEDDER, revision=EMBEDDER_REVISION)
        _encoder = lambda texts: model.encode(texts, batch_size=8, show_progress_bar=False)
    return _encoder
