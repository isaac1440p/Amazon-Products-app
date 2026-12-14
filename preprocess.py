"""Shared text preprocessing.

The SAME function is used in the notebook (training) and in app.py (prediction),
so new user input is cleaned exactly like the training data.
"""
import re

# Small stopword list. Negations (no, not, nor) are deliberately kept.
STOPWORDS = {
    "a", "an", "the", "and", "or", "of", "for", "with", "to", "in", "on", "at",
    "by", "from", "as", "is", "are", "it", "its", "this", "that", "your", "you",
    "our", "be", "can", "will", "all", "any", "more", "also", "into", "up",
}

_URL = re.compile(r"https?://\S+|www\.\S+")
_HTML = re.compile(r"<[^>]+>")
_NON_ALNUM = re.compile(r"[^a-z0-9\s]")
_SPACES = re.compile(r"\s+")


def clean_text(text: str) -> str:
    """Lowercase, strip HTML/URLs/punctuation, drop stopwords, collapse spaces."""
    if not isinstance(text, str):
        return ""
    text = text.lower()
    text = _HTML.sub(" ", text)
    text = _URL.sub(" ", text)
    text = _NON_ALNUM.sub(" ", text)          # keeps letters and digits (e.g. 4k, 512gb)
    tokens = [t for t in text.split() if t not in STOPWORDS]
    return _SPACES.sub(" ", " ".join(tokens)).strip()
