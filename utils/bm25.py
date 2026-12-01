"""
Okapi BM25 keyword ranking, written with NumPy.

Replaces the rank-bm25 package (one dependency fewer) and scores the whole corpus with
a single vector operation per query term, which is fast enough for thousands of passages.
"""

import math
from collections import Counter

import numpy as np


class BM25:
    def __init__(self, corpus_tokens: list, k1: float = 1.5, b: float = 0.75):
        self.k1, self.b = k1, b
        self.n_docs = len(corpus_tokens)
        self.doc_len = np.array([len(d) for d in corpus_tokens], dtype=np.float32)
        self.avgdl = float(self.doc_len.mean()) if self.n_docs else 0.0

        # term -> (doc indices, term frequencies)
        postings: dict = {}
        for i, doc in enumerate(corpus_tokens):
            for term, tf in Counter(doc).items():
                postings.setdefault(term, ([], []))
                postings[term][0].append(i)
                postings[term][1].append(tf)
        self.postings = {
            t: (np.array(ix, dtype=np.int32), np.array(tf, dtype=np.float32))
            for t, (ix, tf) in postings.items()
        }
        self.idf = {
            t: math.log(1 + (self.n_docs - len(ix) + 0.5) / (len(ix) + 0.5))
            for t, (ix, _) in self.postings.items()
        }

    def get_scores(self, query_tokens: list) -> np.ndarray:
        scores = np.zeros(self.n_docs, dtype=np.float32)
        if not self.n_docs:
            return scores
        norm = self.k1 * (1 - self.b + self.b * self.doc_len / (self.avgdl or 1.0))
        for term in set(query_tokens):
            hit = self.postings.get(term)
            if hit is None:
                continue
            ix, tf = hit
            scores[ix] += self.idf[term] * tf * (self.k1 + 1) / (tf + norm[ix])
        return scores
