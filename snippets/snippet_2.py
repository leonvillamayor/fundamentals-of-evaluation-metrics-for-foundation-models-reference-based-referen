"""
Reference-based evaluation for foundation models.

Three families illustrated end-to-end:
  1. Lexical similarity  -> BLEU, ROUGE-L
  2. Semantic similarity -> cosine similarity in a joint embedding space
                            (a practical stand-in for BERTScore)
  3. Functional correctness -> Execution Accuracy for text-to-SQL (Spider-style)

All metrics are computed against canonical / ground-truth responses.
"""

from __future__ import annotations

import re
import sqlite3
from dataclasses import dataclass
from typing import Iterable, Sequence

# ---------------------------------------------------------------------------
# 1. Lexical similarity: BLEU + ROUGE-L
# ---------------------------------------------------------------------------

def _tokenize(text: str) -> list[str]:
    """Cheap whitespace + punctuation tokenizer; good enough for demos."""
    return re.findall(r"\w+", text.lower())


def bleu_score(reference: str, hypothesis: str, max_n: int = 4) -> float:
    """
    Smoothing-augmented sentence BLEU (Chen & Cherry, 2014 style).
    Returns a value in [0, 1].
    """
    try:
        from nltk.translate.bleu_score import (
            SmoothingFunction,
            sentence_bleu,
        )
    except ImportError as exc:  # pragma: no cover
        raise ImportError(
            "Install NLTK for BLEU: `pip install nltk`"
        ) from exc

    ref_tokens = _tokenize(reference)
    hyp_tokens = _tokenize(hypothesis)
    sf = SmoothingFunction().method1
    weights = tuple(1.0 / max_n for _ in range(max_n))
    return float(
        sentence_bleu([ref_tokens], hyp_tokens, weights, smoothing_function=sf)
    )


def rouge_l_score(reference: str, hypothesis: str) -> float:
    """ROUGE-L F-measure based on longest common subsequence."""
    try:
        from rouge_score import rouge_scorer
    except ImportError as exc:  # pragma: no cover
        raise ImportError(
            "Install rouge-score: `pip install rouge-score`"
        ) from exc

    scorer = rouge_scorer.RougeScorer(["rougeL"], use_stemmer=True)
    return float(scorer.score(reference, hypothesis)["rougeL"].fmeasure)


# ---------------------------------------------------------------------------
# 2. Semantic similarity: cosine in a joint embedding space
#    (practical stand-in for BERTScore; the same idea applies)
# ---------------------------------------------------------------------------

@dataclass
class SemanticScorer:
    """
    Wraps a sentence-transformers model. Cached per-process.
    Falls back to a deterministic random projection if the lib
    is missing, so the example still runs in a stripped-down env.
    """

    model_name: str = "sentence-transformers/all-MiniLM-L6-v2"

    def __post_init__(self) -> None:
        try:
            from sentence_transformers import SentenceTransformer
            self._model = SentenceTransformer(self.model_name)
        except Exception:
            self._model = None  # graceful fallback

    def cosine(self, a: str, b: str) -> float:
        if self._model is None:
            # Toy fallback: bag-of-words cosine. Not state-of-the-art,
            # but keeps the example self-contained.
            vocab = {tok: i for i, tok in enumerate(set(_tokenize(a + " " + b)))}
            va = [0] * len(vocab)
            vb = [0] * len(vocab)
            for tok in _tokenize(a):
                va[vocab[tok]] += 1
            for tok in _tokenize(b):
                vb[vocab[tok]] += 1
            return _cosine(va, vb)

        embs = self._model.encode([a, b], normalize_embeddings=True)
        return float(_cosine(embs[0].tolist(), embs[1].tolist()))


def _cosine(a: Sequence[float], b: Sequence[float]) -> float:
    dot = sum(x * y for x, y in zip(a, b))
    na = sum(x * x for x in a) ** 0.5
    nb = sum(x * x for x in b) ** 0.5
    return dot / (na * nb) if na and nb else 0.0


# ---------------------------------------------------------------------------
# 3. Functional correctness: Execution Accuracy for text-to-SQL
#    (canonical metric on Spider / BIRD-SQL)
# ---------------------------------------------------------------------------

def execution_accuracy(
    predicted_sql: str,
    gold_sql: str,
    db_conn: sqlite3.Connection,
) -> bool:
    """
    Compare the *result sets* of two SQL queries on the same database.
    Two predictions are considered correct if their executions return
    the same multiset of rows — the standard Spider definition.
    """
    try:
        pred_rows = sorted(db_conn.execute(predicted_sql).fetchall())
        gold_rows = sorted(db_conn.execute(gold_sql).fetchall())
    except sqlite3.Error:
        return False
    return pred_rows == gold_rows


# ---------------------------------------------------------------------------
# 4. Putting it together: a small reference-based evaluation harness
# ---------------------------------------------------------------------------

@dataclass
class ReferenceExample:
    prompt: str
    reference: str          # canonical / ground-truth response
    hypothesis: str         # model output under test
    gold_sql: str | None = None
    pred_sql: str | None = None


def evaluate_reference_based(
    examples: Iterable[ReferenceExample],
    db_path: str | None = None,
) -> dict[str, float]:
    sem = SemanticScorer()
    conn = sqlite3.connect(db_path) if db_path else None

    bleus, rouges, sems, execs = [], [], [], []
    for ex in examples:
        bleus.append(bleu_score(ex.reference, ex.hypothesis))
        rouges.append(rouge_l_score(ex.reference, ex.hypothesis))
        sems.append(sem.cosine(ex.reference, ex.hypothesis))

        if conn is not None and ex.gold_sql and ex.pred_sql:
            execs.append(
                1.0 if execution_accuracy(ex.pred_sql, ex.gold_sql, conn) else 0.0
            )

    n = max(len(bleus), 1)
    out = {
        "bleu": sum(bleus) / n,
        "rougeL": sum(rouges) / n,
        "semantic_cosine": sum(sems) / n,
    }
    if execs:
        out["execution_accuracy"] = sum(execs) / len(execs)
    return out


# ---------------------------------------------------------------------------
# 5. Demo
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    samples = [
        ReferenceExample(
            prompt="Translate EN->ES",
            reference="the cat sits on the mat",
            hypothesis="the cat is sitting on the mat",
        ),
        ReferenceExample(
            prompt="Summarize",
            reference="Inflation rose 3% in Q2 driven by energy prices.",
            hypothesis="Energy prices pushed inflation up by three percent "
                       "in the second quarter.",
        ),
    ]

    # Optional SQL leg, only runs if you pass a real Spider/BIRD SQLite file.
    try:
        results = evaluate_reference_based(samples, db_path="spider.sqlite")
    except Exception:
        results = evaluate_reference_based(samples)

    for k, v in results.items():
        print(f"{k:>20s}: {v:.3f}")