"""Fast byte-level BPE tokenizer backed by HuggingFace `tokenizers` (Rust).

QAI `BaseTokenizer`-compatible: encode / decode / fit / save / load /
vocab_size all behave like CharTokenizer / WordTokenizer / BPETokenizer,
but encoding runs in Rust and handles 100M+ token corpora in minutes.

Special-token convention matches QAI exactly:
    <pad>=0, <unk>=1, <bos>=2, <eos>=3

Saved JSON format:
    {"kind": "bpe_fast", "format": "huggingface_tokenizers_v1",
     "lowercase": bool, "hf_json": <tokenizers.Tokenizer.to_str()>}

`kind` is always the first key so loaders can dispatch cheaply by
sniffing the first bytes of the file.
"""
from __future__ import annotations

import json
from typing import List, Optional, Union

from . import BaseTokenizer

SPECIAL_ORDER = ["<pad>", "<unk>", "<bos>", "<eos>"]


def _compat(tok):
    """BUG-013 hardening: tokenizers 1.0 (Dec 2026) moved encode/decode/
    get_vocab/get_vocab_size behind ``Tokenizer.compile()`` and removed the
    trainers API. Return an object that always speaks the classic API so
    both the 0.x series and 1.0+ work with zero code changes upstream."""
    if hasattr(tok, "encode"):
        return tok                      # tokenizers 0.x classic API
    if hasattr(tok, "compile"):
        return tok.compile()            # tokenizers 1.0+ CompiledTokenizer
    raise RuntimeError(
        "unrecognized `tokenizers` backend object; install 'tokenizers<1.0' "
        "if you are on an exotic version")


class BPETokenizerFast(BaseTokenizer):
    """Byte-level BPE (GPT-2 style) with QAI special-token ids 0..3."""

    name = "bpe_fast"

    def __init__(self, vocab_size: int = 32768, lowercase: bool = False,
                 min_frequency: int = 2, **kwargs):
        super().__init__(lowercase=lowercase, **kwargs)
        self.target_vocab_size = vocab_size
        self.min_frequency = min_frequency
        self._tok = None  # tokenizers.Tokenizer, built by fit()/load()

    # ------------------------------------------------------------- fitting
    def fit(self, corpus: Union[str, List[str]]) -> "BPETokenizerFast":
        """Train the BPE vocabulary with the Rust trainer.

        Args:
            corpus: single string or list of documents (str form is fine for
                small corpora; lists stream through train_from_iterator).
        """
        from tokenizers import Tokenizer, models, pre_tokenizers, decoders, \
            trainers
        docs = [corpus] if isinstance(corpus, str) else list(corpus)

        tok = Tokenizer(models.BPE(unk_token=None))
        tok.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
        tok.decoder = decoders.ByteLevel()
        trainer = trainers.BpeTrainer(
            vocab_size=self.target_vocab_size,
            min_frequency=self.min_frequency,
            special_tokens=SPECIAL_ORDER,       # ids 0..3 guaranteed
            show_progress=False,
        )
        tok.train_from_iterator(_iter_docs(docs), trainer=trainer)
        self._tok = _compat(tok)
        self._tok_raw = tok
        self._sync_vocab()
        self._fitted = True
        return self

    def _sync_vocab(self) -> None:
        """Mirror vocab into token_to_id / id_to_token for introspection."""
        try:
            self.token_to_id = dict(self._tok.get_vocab(with_added_tokens=True))
        except TypeError:               # 1.0 signature takes no kwargs
            self.token_to_id = dict(self._tok.get_vocab())
        self.id_to_token = {int(v): k for k, v in self.token_to_id.items()}

    # ------------------------------------------------------------ encoding
    def encode(self, text: str, add_bos: bool = False, add_eos: bool = False,
               max_length: Optional[int] = None, padding: bool = False,
               truncation: bool = True) -> List[int]:
        if not self._fitted or self._tok is None:
            raise RuntimeError(
                "[WHAT] BPETokenizerFast.encode() called before fit()\n"
                "[FIX] Call tokenizer.fit(corpus) first, or load a saved one")
        if self.lowercase:
            text = text.lower()
        ids = self._tok.encode(text, add_special_tokens=False).ids
        if add_bos:
            ids = [BOS] + ids
        if add_eos:
            ids = ids + [EOS]
        if max_length is not None and truncation and len(ids) > max_length:
            ids = ids[:max_length]
        if padding and max_length is not None:
            ids = ids + [PAD] * max(0, max_length - len(ids))
        return ids

    def decode(self, ids: List[int], skip_special: bool = True) -> str:
        if self._tok is None:
            raise RuntimeError("[WHAT] decode() before fit()/load()")
        clean = [int(i) for i in ids if int(i) >= 0] if ids else []
        return self._tok.decode(clean, skip_special_tokens=skip_special)

    def _tokenize(self, text: str) -> List[str]:
        enc = self._tok.encode(text, add_special_tokens=False)
        return [self.id_to_token.get(i, self.unk_token) for i in enc.ids]

    def _detokenize(self, tokens: List[str]) -> str:
        return self.decode([self.token_to_id.get(t, UNK) for t in tokens])

    @property
    def vocab_size(self) -> int:
        if self._tok is None:
            return 0
        return self._tok.get_vocab_size(with_added_tokens=True)

    # ---------------------------------------------------------- persistence
    def save(self, path: str) -> str:
        """Serialize: kind first so loaders can sniff the file cheaply."""
        if self._tok is None:
            raise RuntimeError("[WHAT] save() before fit()/load()")
        payload = {
            "kind": self.name,
            "format": "huggingface_tokenizers_v1",
            "lowercase": self.lowercase,
            "target_vocab_size": self.target_vocab_size,
            "hf_json": (getattr(self, "_tok_raw", None) or self._tok).to_str(),
        }
        with open(path, "w", encoding="utf-8") as f:
            json.dump(payload, f, ensure_ascii=False)
        return path

    @classmethod
    def load(cls, path: str) -> "BPETokenizerFast":
        from tokenizers import Tokenizer
        with open(path, encoding="utf-8") as f:
            head = f.read(64)
        with open(path, encoding="utf-8") as f:
            payload = json.load(f)
        if payload.get("kind") != cls.name:
            raise ValueError(f"not a {cls.name} file: {path} (kind="
                             f"{payload.get('kind')!r}, head={head[:24]!r})")
        obj = cls(vocab_size=payload.get("target_vocab_size", 32768),
                  lowercase=payload.get("lowercase", False))
        raw = Tokenizer.from_str(payload["hf_json"])
        obj._tok = _compat(raw)
        obj._tok_raw = raw
        obj._sync_vocab()
        obj._fitted = True
        return obj


# QAI special-token ids (kept identical to the package convention)
PAD, UNK, BOS, EOS = 0, 1, 2, 3


def _iter_docs(docs, batch: int = 1000):
    for i in range(0, len(docs), batch):
        for d in docs[i:i + batch]:
            if d:
                yield d
