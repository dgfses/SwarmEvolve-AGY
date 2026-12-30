"""Novelty filter: Greedy Farthest-Point Selection in Cosine Distance (Eq. 4 & 5)."""

from __future__ import annotations

import math
import re
from collections import Counter
from typing import List, Sequence

import numpy as np


def texts_to_tfidf_matrix(texts: Sequence[str]) -> np.ndarray:
    """Zero-API local TF-IDF representation (word unigrams + bigrams) for short agent ideas."""
    if not texts:
        return np.zeros((0, 1), dtype=np.float64)

    docs_tokens: List[List[str]] = []
    df: Counter[str] = Counter()
    for text in texts:
        clean = re.sub(r"[^a-z0-9_+\-*/. ]+", " ", text.lower())
        words = clean.split()
        tokens = list(words) + [f"{words[i]}_{words[i + 1]}" for i in range(len(words) - 1)]
        if not tokens:
            tokens = ["_empty_"]
        docs_tokens.append(tokens)
        for tok in set(tokens):
            df[tok] += 1

    vocab = {tok: i for i, tok in enumerate(df.keys())}
    n_docs = len(texts)
    mat = np.zeros((n_docs, len(vocab)), dtype=np.float64)
    for row, tokens in enumerate(docs_tokens):
        tf = Counter(tokens)
        total = float(len(tokens))
        for tok, cnt in tf.items():
            idf = math.log((1.0 + n_docs) / (1.0 + df[tok])) + 1.0
            mat[row, vocab[tok]] = (cnt / total) * idf
    return mat


def greedy_farthest_point_cosine(vectors: np.ndarray, k: int) -> List[int]:
    """
    SwarmEvolve Eq. (4)-(5) novelty filter:
    1. Center vectors on swarm mean mu.
    2. Normalize to unit vector z_j = (h_j - mu) / ||h_j - mu||.
    3. Start kept set K with agent closest to mu.
    4. Greedily add j* = argmax_{j not in K} min_{i in K} (1 - z_j^T z_i) until |K| = k.
    """
    vecs = np.asarray(vectors, dtype=np.float64)
    n = vecs.shape[0]
    if n == 0 or k <= 0:
        return []
    if k >= n:
        return list(range(n))

    mu = vecs.mean(axis=0, keepdims=True)
    centered = vecs - mu
    norms = np.linalg.norm(centered, axis=1)

    seed_idx = int(np.argmin(norms))
    safe_norms = np.where(norms > 1e-12, norms, 1.0)[:, None]
    z = centered / safe_norms

    dist_matrix = 1.0 - np.clip(z @ z.T, -1.0, 1.0)

    kept: List[int] = [seed_idx]
    min_dist = dist_matrix[:, seed_idx].copy()
    min_dist[seed_idx] = -1.0

    while len(kept) < k:
        j_star = int(np.argmax(min_dist))
        kept.append(j_star)
        min_dist = np.minimum(min_dist, dist_matrix[:, j_star])
        min_dist[j_star] = -1.0

    return kept


def filter_novel_ideas(ideas: Sequence[str], keep_k: int) -> List[int]:
    """Return indices of the `keep_k` most diverse short-text agent ideas."""
    if len(ideas) <= keep_k:
        return list(range(len(ideas)))
    return greedy_farthest_point_cosine(texts_to_tfidf_matrix(ideas), keep_k)
