#!/usr/bin/env python3
"""
AEGIS knowledge — the retrieval index over the verified corpus.

Two-layer retrieval brain:
  1. qai.memory.RetrievalMemory (the framework's vector store) holds every
     verified chunk with metadata — the framework-integrated storage layer.
  2. A BM25 lexical ranker (the standard precise scorer for small corpora)
     picks the best chunks for a query. BM25 scores are normalized to [0,1]
     to feed the confidence behavior.

Answers are extractive from these VERIFIED sources; the honesty gate scores
confidence from BM25 match quality, so unknown topics score low and AEGIS
says "I don't know" instead of guessing.
"""

import json
import math
import os
import re
import sys
from collections import Counter

FRAMEWORK_DIR = "/home/z/my-project/qai-framework"
if FRAMEWORK_DIR not in sys.path:
    sys.path.insert(0, FRAMEWORK_DIR)

from qai.memory import RetrievalMemory, TFIDFEmbedder

AEGIS_DIR = "/home/z/my-project/aegis"
CORPUS_DIR = os.path.join(AEGIS_DIR, "corpus")

_WORD = re.compile(r"[a-z0-9_]{3,}")

# stopwords: stripped from queries so matching happens on content words
_STOPWORDS = {
    "what", "how", "why", "when", "who", "which", "where", "the", "is", "are",
    "was", "were", "do", "does", "did", "can", "could", "should", "would",
    "will", "and", "for", "with", "about", "into", "from", "that", "this",
    "there", "their", "have", "has", "had", "you", "your", "our", "its",
    "not", "but", "all", "any", "out", "use", "using", "explain", "tell",
    "give", "please", "best", "way", "ways", "between", "difference",
}


def content_words(text: str) -> list:
    """Content tokens with light stemming (plural s/es stripped)."""
    out = []
    for w in _WORD.findall(text.lower()):
        if w in _STOPWORDS:
            continue
        if len(w) > 4 and w.endswith("ies"):
            w = w[:-3] + "y"
        elif len(w) > 3 and w.endswith("es"):
            w = w[:-2]
        elif len(w) > 3 and w.endswith("s") and not w.endswith("ss"):
            w = w[:-1]
        out.append(w)
    return out


# kept for compatibility with earlier callers
def content_query(text: str) -> str:
    return " ".join(w for w in text.lower().split() if w not in _STOPWORDS) or text


def _keywords(text: str) -> set:
    return set(content_words(text))


_JUNK = re.compile(r"(^\s*[|a-z0-9]{1,2}\s*[|a-z0-9]*)$|CODE|::|^\s*\d+\s*$")


def best_sentences(query: str, chunk_text: str, k: int = 3) -> list:
    """Rank sentences of a chunk by keyword overlap with the query."""
    qk = _keywords(query)
    sentences = [s.strip() for s in re.split(r"(?<=[.!?])\s+", chunk_text)
                 if len(s.strip()) > 25]
    scored = []
    for s in sentences:
        sk = _keywords(s)
        overlap = len(qk & sk)
        if _JUNK.search(s[:60]):
            overlap = max(0, overlap - 2)
        scored.append((overlap, s))
    scored.sort(key=lambda t: -t[0])
    return [s for n, s in scored[:k] if n > 0] or ([sentences[0]] if sentences else [])


class KnowledgeIndex:
    """Verified knowledge store: framework RetrievalMemory + BM25 ranker."""

    def __init__(self, k1: float = 1.5, b: float = 0.75):
        self.embedder = TFIDFEmbedder(dim=1024)
        self.memory = RetrievalMemory(embed_fn=self.embedder, embed_dim=1024)
        self.meta = []
        # BM25 statistics
        self.k1 = k1
        self.b = b
        self._docs = []          # list of Counter(term -> tf)
        self._doc_len = []
        self._df = Counter()     # term -> doc frequency
        self._avgdl = 1.0

    # ------------------------------------------------------------------ add
    def add_chunk(self, text: str, topic: str = "learned", source: str = "",
                  url: str = "") -> int:
        self.memory.add(text, metadata={"topic": topic, "source": source, "url": url})
        self.meta.append({"topic": topic, "source": source, "url": url})
        tf = Counter(content_words(text))
        self._docs.append(tf)
        self._doc_len.append(sum(tf.values()))
        for term in tf:
            self._df[term] += 1
        self._avgdl = sum(self._doc_len) / max(len(self._doc_len), 1)
        return len(self.meta) - 1

    def build_from_corpus(self, chunks_path: str | None = None) -> int:
        chunks_path = chunks_path or os.path.join(CORPUS_DIR, "chunks.jsonl")
        n = 0
        with open(chunks_path, encoding="utf-8") as f:
            for line in f:
                rec = json.loads(line)
                self.add_chunk(rec["text"], topic=rec.get("topic", "?"),
                               source=rec.get("source", "?"), url=rec.get("url", ""))
                n += 1
        return n

    # --------------------------------------------------------------- search
    def _bm25_scores(self, query: str) -> list:
        """BM25 score per document for a content-word query."""
        terms = content_words(query)
        n_docs = len(self._docs)
        scores = []
        for i, (tf, dl) in enumerate(zip(self._docs, self._doc_len)):
            s = 0.0
            for term in terms:
                df = self._df.get(term, 0)
                if df == 0:
                    continue
                idf = math.log(1 + (n_docs - df + 0.5) / (df + 0.5))
                f = tf.get(term, 0)
                denom = f + self.k1 * (1 - self.b + self.b * dl / self._avgdl)
                s += idf * f * (self.k1 + 1) / denom
            scores.append(s)
        return scores

    def search(self, query: str, k: int = 5) -> list[dict]:
        scores = self._bm25_scores(query)
        order = sorted(range(len(scores)), key=lambda i: -scores[i])[:k]
        # normalize best BM25 to [0,1): raw plateaus around 10-25 for strong hits
        top_raw = max((scores[i] for i in order), default=0.0)
        norm = 1.0 - math.exp(-top_raw / 9.0) if top_raw > 0 else 0.0
        out = []
        for i in order:
            meta = self.meta[i]
            share = scores[i] / top_raw if top_raw > 0 else 0.0
            out.append({"text": self.memory._texts[i] if i < len(self.memory._texts) else "",
                        "score": round(norm * share, 4),
                        "raw_bm25": round(scores[i], 3),
                        "topic": meta.get("topic", "?"),
                        "source": meta.get("source", "?"),
                        "url": meta.get("url", "")})
        return out

    def size(self) -> int:
        return len(self.meta)


def compose_answer(query: str, hits: list[dict]) -> tuple[str, list]:
    """Extractive answer: the most query-relevant sentences of the best
    chunks, with explicit source attribution."""
    parts, sources = [], []
    for i, hit in enumerate(hits[:3]):
        if hit["score"] <= 0:
            continue
        sents = best_sentences(query, hit["text"], k=3 if i == 0 else 1)
        if sents:
            parts.append(" ".join(sents))
            sources.append({"topic": hit["topic"], "source": hit["source"],
                            "url": hit["url"], "score": round(hit["score"], 3)})
    answer = "\n\n".join(parts) if parts else ""
    return answer, sources
