"""Extractive evidence windows over normalized text. Offsets identify characters, not pages."""
import re
from collections import Counter
from math import log

STOP = set("the what when where which how why are does this with about was have has from paper study their for and that did using report reported used were".split())


def tokens(text):
    return set(re.findall(r"\b\w{3,}\b", text.casefold())) - STOP


def find_evidence(text, question):
    query = tokens(question)
    if not query:
        return None
    windows = [(i, text[i:i+900]) for i in range(0, len(text), 720)]
    matches = [(start, window, tokens(window) & query) for start, window in windows]
    counts = Counter(token for _, _, words in matches for token in words)
    def rank(row):
        return sum(1 + log((1+len(matches))/(1+counts[w])) for w in sorted(row[2]))
    if not matches:
        return None
    start, excerpt, words = max(matches, key=rank)
    if not words or len(words) * 3 < len(query):
        return None
    return dict(start=start, end=start+len(excerpt), excerpt=excerpt, matched=sorted(words))
