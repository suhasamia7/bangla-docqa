"""Step 3a: lexical retrieval (BM25 over words + character trigrams)."""
import argparse
import json
import re
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from rank_bm25 import BM25Okapi

from banglarag.chunk import Chunk
from banglarag.ingest import fold_digits

_WORD = re.compile(r"[\u0980-\u09ff]+|[a-z0-9]+")


def tokenize(text: str) -> list[str]:
    """Words plus character trigrams of each word.

    The trigrams make matching robust to Bangla suffixes (ব্লুটুথ / ব্লুটুথের)
    and to small OCR errors, which exact word matching would miss.
    """
    words = _WORD.findall(fold_digits(text).lower())
    toks = list(words)
    for w in words:
        if len(w) >= 4:
            toks.extend("~" + w[i:i + 3] for i in range(len(w) - 2))
    return toks


@dataclass
class Hit:
    chunk: Chunk
    score: float


def load_chunks(stem: str) -> list[Chunk]:
    path = Path(f"data/{stem}.chunks.jsonl")
    return [Chunk(**json.loads(l)) for l in path.read_text(encoding="utf-8").splitlines()
            if l.strip()]


class BM25Retriever:
    def __init__(self, chunks: list[Chunk]):
        self.chunks = chunks
        self.bm25 = BM25Okapi([tokenize(c.text) for c in chunks])

    def search(self, query: str, k: int = 5) -> list[Hit]:
        scores = self.bm25.get_scores(tokenize(query))
        top = np.argsort(-scores)[:k]
        return [Hit(self.chunks[i], float(scores[i])) for i in top]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("stem")
    ap.add_argument("query")
    ap.add_argument("-k", type=int, default=5)
    a = ap.parse_args()
    for h in BM25Retriever(load_chunks(a.stem)).search(a.query, a.k):
        snippet = " ".join(h.chunk.text.split())[:160]
        print(f"p.{h.chunk.page:<4} {h.score:6.2f}  {snippet}")


if __name__ == "__main__":
    main()
