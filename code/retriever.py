"""
retriever.py — BM25Okapi retrieval over the corpus chunks.

Usage:
    python retriever.py         # runs built-in test queries
    from retriever import Retriever   # import for use in agent
"""

import re
import string
from typing import Optional

from rank_bm25 import BM25Okapi

from config import TOP_K
from corpus import Chunk, load as load_corpus

# ---------------------------------------------------------------------------
# NLTK stopwords (downloaded at install time via corpus or manually)
# ---------------------------------------------------------------------------
try:
    from nltk.corpus import stopwords as _nltk_sw
    _STOPWORDS: frozenset[str] = frozenset(_nltk_sw.words("english"))
except Exception:
    # fallback minimal set if NLTK data not available
    _STOPWORDS = frozenset(
        "a an the is are was were be been being have has had do does did "
        "will would shall should may might can could i me my we our you your "
        "he she it they them their this that these those of in on at to for "
        "with by from as into through during before after above below to from "
        "up down out off over under again further then once".split()
    )

_PUNCT_RE = re.compile(r"[" + re.escape(string.punctuation) + r"]+")


def tokenize(text: str) -> list[str]:
    """Lowercase, strip punctuation, remove stopwords, drop empty tokens."""
    text = text.lower()
    text = _PUNCT_RE.sub(" ", text)
    tokens = text.split()
    return [t for t in tokens if t and t not in _STOPWORDS]


# ---------------------------------------------------------------------------
# Retriever
# ---------------------------------------------------------------------------
class Retriever:
    def __init__(self, chunks: Optional[list[Chunk]] = None) -> None:
        """
        Build a BM25Okapi index over *chunks*.

        If *chunks* is None the full corpus is loaded via corpus.load().
        The index is built once at construction time; re-instantiate to update.
        """
        if chunks is None:
            chunks = load_corpus()
        self.chunks = chunks
        print(f"[Retriever] Indexing {len(chunks)} chunks …")
        tokenized = [tokenize(c.text) for c in chunks]
        self.index = BM25Okapi(tokenized)
        print("[Retriever] Index built.")

    def query(
        self,
        q: str,
        top_k: int = 3,
        company_filter: Optional[str] = None,
    ) -> list[tuple[float, Chunk]]:
        """Return top_k (score, chunk) pairs, optionally filtered by company."""
        q_tokens = tokenize(q)
        scores = self.index.get_scores(q_tokens)

        # pair with chunks and optionally filter
        results = [
            (float(scores[i]), self.chunks[i])
            for i in range(len(self.chunks))
            if company_filter is None or self.chunks[i].company == company_filter
        ]
        results.sort(key=lambda x: x[0], reverse=True)
        return results[:top_k]


# ---------------------------------------------------------------------------
# Test queries
# ---------------------------------------------------------------------------
TEST_QUERIES = [
    "how do I reset my password on HackerRank",
    "Claude Pro subscription billing",
    "Visa card transaction dispute",
]


def run_tests(retriever: Retriever) -> None:
    """Run the three built-in test queries and print top-3 results with scores."""
    print()
    print("=" * 60)
    print("RETRIEVAL TEST RESULTS")
    print("=" * 60)

    for q in TEST_QUERIES:
        print(f"\nQuery: \"{q}\"")
        print("-" * 60)
        results = retriever.query(q, top_k=3)
        if not results:
            print("  (no results)")
            continue
        for rank, (score, chunk) in enumerate(results, 1):
            # show file path relative to data/ for readability
            src = chunk.source_file
            try:
                import pathlib
                src = str(pathlib.Path(src).relative_to(
                    pathlib.Path(__file__).parent.parent / "data"
                ))
            except ValueError:
                pass
            print(f"  [{rank}] score={score:.4f}  company={chunk.company}")
            print(f"       file: {src}")
            # show first 200 chars of chunk
            snippet = chunk.text[:200].replace("\n", " ")
            print(f"       text: {snippet}…")

    print()
    print("=" * 60)


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------
if __name__ == "__main__":
    retriever = Retriever()
    run_tests(retriever)
