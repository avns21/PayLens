"""Small runbooks fit in a single chunk each. Cache embeddings per process."""
import json
import re
from functools import cache
from pathlib import Path

DOCS = json.loads(Path(__file__).with_name("runbooks.json").read_text())


def tokens(text):
    return set(re.findall(r"[a-z0-9_]+", text.lower()))


def fuse(*rankings):
    scores = {}
    for ranking in rankings:
        for rank, key in enumerate(ranking, 1):
            scores[key] = scores.get(key, 0) + 1 / (60 + rank)
    return sorted(scores, key=scores.get, reverse=True)


@cache
def encoder():
    from embeddings import MiniLM
    return MiniLM()


@cache
def vectors():
    return encoder().encode(list(DOCS.values()))


def search(query, mode="keyword"):
    overlap = {k: len(tokens(query) & tokens(v)) for k, v in DOCS.items()}
    lexical = sorted((k for k in DOCS if overlap[k]), key=overlap.get, reverse=True)
    ranked = lexical
    if mode == "hybrid":
        vector = encoder().encode([query])[0]
        similarity = vectors() @ vector
        semantic = [list(DOCS)[i] for i in similarity.argsort()[::-1] if similarity[i] > .2]
        ranked = fuse(lexical, semantic)
    return [{"id": k, "text": DOCS[k]} for k in ranked[:2]]
