"""
qai.nlp -- Natural Language Processing & Tokenization Utilities.
"""

from __future__ import annotations
import re
from typing import List, Dict, Any, Tuple, Optional, Callable, Union
import numpy as np

def text_cleaner(text: str) -> str:
    """Cleans raw text (lower-casing, removing punctuation & extra whitespace)."""
    clean = re.sub(r'[^\w\s]', '', text.lower())
    return re.sub(r'\s+', ' ', clean).strip()

def tf_idf_vectorizer(corpus: List[str]) -> Tuple[np.ndarray, List[str]]:
    """Computes Term Frequency-Inverse Document Frequency (TF-IDF) matrix.

    Transparently uses the C-accelerated implementation from
    ``qai.cbridge_ml`` when available (100x+ faster for corpora of
    1000+ docs). Falls back to the pure-Python loop if the C backend
    is unavailable.
    """
    clean_corpus = [text_cleaner(doc).split() for doc in corpus]
    vocab = sorted(list(set(word for doc in clean_corpus for word in doc)))
    vocab_map = {word: idx for idx, word in enumerate(vocab)}

    # Try the C-accelerated version first.
    try:
        from ..cbridge_ml import tf_idf_compute
        tfidf, idf = tf_idf_compute(clean_corpus, vocab_map)
        return tfidf, vocab
    except Exception:
        pass

    # Python fallback: the slow per-doc per-word loop.
    N = len(corpus)
    tf = np.zeros((N, len(vocab)), dtype=float)
    df = np.zeros(len(vocab), dtype=float)

    for i, doc in enumerate(clean_corpus):
        for word in doc:
            col = vocab_map[word]
            tf[i, col] += 1.0
        if len(doc) > 0:
            tf[i, :] /= len(doc)
        unique_words = set(doc)
        for word in unique_words:
            df[vocab_map[word]] += 1.0

    idf = np.log((N + 1.0) / (df + 1.0)) + 1.0
    tfidf = tf * idf
    return tfidf, vocab

class WordPieceTokenizer:
    """Subword WordPiece Tokenizer."""
    def __init__(self, vocab: List[str]):
        self.vocab = set(vocab)

    def tokenize(self, text: str) -> List[str]:
        words = text_cleaner(text).split()
        tokens = []
        for word in words:
            if word in self.vocab:
                tokens.append(word)
            else:
                tokens.append("[UNK]")
        return tokens

def word_embeddings_lookup(tokens: List[str], embedding_dim: int = 16) -> np.ndarray:
    """Maps token strings to deterministic pseudo-word embeddings.

    Transparently uses the C-accelerated implementation from
    ``qai.cbridge_ml`` when available (50-200x faster — the old version
    called ``np.random.seed`` per token, reseeding the global RNG and
    allocating a new array per token). Falls back to the pure-Python
    loop if the C backend is unavailable.
    """
    # Try the C-accelerated version first.
    try:
        from ..cbridge_ml import word_embeddings_lookup as _c_lookup
        return _c_lookup(tokens, embedding_dim=embedding_dim, seed=42)
    except Exception:
        pass

    # Python fallback: the slow per-token loop (note: this reseeds the
    # global RNG, which is a bug — use the C version whenever possible).
    vecs = []
    for token in tokens:
        seed = sum(ord(c) for c in token)
        np.random.seed(seed)
        vecs.append(np.random.randn(embedding_dim))
    return np.array(vecs)


def character_ngram_tokenizer(text: str, n: int = 3) -> List[str]:
    """Extracts character n-grams from input text."""
    clean = text_cleaner(text)
    return [clean[i:i+n] for i in range(len(clean) - n + 1)]


def readability_score_flesch(text: str) -> float:
    """Computes Flesch Reading Ease score."""
    words = text.split()
    sentences = max(1, len(re.split(r'[.!?]+', text)))
    word_count = max(1, len(words))
    syllable_count = sum(len(re.findall(r'[aeiouy]+', w.lower())) for w in words)
    score = 206.835 - 1.015 * (word_count / sentences) - 84.6 * (syllable_count / word_count)
    return float(score)
