"""The smallest memory LSREP can test: keep every message, give back the ten that share the most words with the question.

    lsrep check word_match:WordMatch                        (from this folder)
    lsrep run word_match:WordMatch --suite lite --out runs/word_match
"""
import re

from lsrep import Piece


def words(text):
    return set(re.findall(r"\w{3,}", text.lower()))


class WordMatch:
    def __init__(self, pieces=10):
        self.pieces, self.kept = pieces, []

    def add(self, turn):
        for who, text in (("User", turn.user), ("Assistant", turn.assistant)):
            self.kept.append(Piece(f"[{turn.when:%Y-%m-%d}] {who}: {text}", turns=[turn.number]))

    def recall(self, question, when):
        asked = words(question)
        return sorted(self.kept, key=lambda p: -len(asked & words(p.text)))[:self.pieces]
