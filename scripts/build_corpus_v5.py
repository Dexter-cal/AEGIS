#!/usr/bin/env python3
"""
AEGIS corpus v5 — data-hungry pretraining pack.

Research basis (SmolLM2, FineWeb-Edu, TinyStories papers):
  * fineweb-edu sample-10BT  -> general educational web text   (chat/core)
  * roneneldan/TinyStories   -> coherent narrative fluency     (chat/core)
  * open-web-math/open-web-math -> math web reasoning          (plan)
  * bigcode/the-stack-smol python -> real-world python         (code)
  * local v4 corpus it-security docs + GitHub chunks_v3_1 security -> it-security

Quality gates (Henry: "clean data well, test it"):
  min length, alpha ratio, junk blacklist, line-repetition, exact dedupe,
  near dedupe (bottom-k shingle sketch), GSM8K-test leak guard, language check.

Output (aegis/corpus_v5/):
  pretrain_{domain}.npy   uint16 packed token blocks (BLOCK=256), EOS between docs
  pretrain_val.npy        2% held-out val pack (all domains mixed)
  tokenizer.json          BPETokenizerFast (32k vocab, QAI specials 0..3)
  manifest_v5.json        full quality report
"""
from __future__ import annotations

import hashlib
import json
import os
import random
import re
import sys
import time
from collections import Counter

import numpy as np

AEGIS = "/home/z/my-project/aegis"
OUT = os.path.join(AEGIS, "corpus_v5")
os.makedirs(OUT, exist_ok=True)
CHK = os.path.join(OUT, "checkpoints")
os.makedirs(CHK, exist_ok=True)
GSM_CACHE = os.path.join(AEGIS, "artifacts", "selfimprove", "gsm8k_test_cache.json")


def checkpoint_load(tag: str) -> list[dict] | None:
    p = os.path.join(CHK, f"{tag}.jsonl")
    if not os.path.exists(p) or os.path.getsize(p) < 3:
        return None
    docs = []
    for ln in open(p, encoding="utf-8"):
        docs.append(json.loads(ln))
    print(f"[resume] {tag}: {len(docs)} checkpointed docs loaded", flush=True)
    return docs


def checkpoint_save(tag: str, docs: list[dict]) -> None:
    p = os.path.join(CHK, f"{tag}.jsonl")
    with open(p, "w", encoding="utf-8") as f:
        for d in docs:
            f.write(json.dumps(d, ensure_ascii=False) + "\n")
    print(f"[checkpoint] {tag}: {len(docs)} docs saved", flush=True)

BLOCK = 256
VOCAB = 32768
SEED = 20261215

BUDGET_TOKENS = {
    "chat": 46_000_000,      # fineweb-edu + tinystories
    "plan": 22_000_000,      # openwebmath
    "code": 18_000_000,      # stack python
    "it-security": 8_000_000,  # curated security text
}

# ------------------------------------------------------------- cleaning --
JUNK = ["lorem ipsum", "cookie policy", "cookie preferences", "sign in to continue",
        "javascript is disabled", "enable javascript", "please upgrade your browser",
        "subscribe to continue reading", "are you a robot", "captcha",
        "shopping cart", "add to cart", "© 202", "all rights reserved.",
        "terms of use", "privacy policy |", "noscript", "requires login"]
COMMON_WORDS = {"the", "and", "of", "to", "in", "is", "that", "it", "for", "as",
                "with", "was", "on", "are", "by", "this", "be", "from", "or",
                "an", "which", "one", "had", "not", "but", "what", "all", "were",
                "when", "we", "they", "you", "how", "there"}


def clean_doc(text: str, kind: str = "web") -> str | None:
    """Return cleaned text or None if it fails quality gates."""
    if not text:
        return None
    text = re.sub(r"\r\n", "\n", text)
    text = re.sub(r"[ \t]+", " ", text)
    text = re.sub(r"\n{3,}", "\n\n", text).strip()
    if len(text) < (150 if kind == "code" else 200):
        return None
    if len(text) > 12000:
        text = text[:12000]
    n = len(text)
    ascii_ratio = sum(1 for c in text[:4000] if ord(c) < 128) / min(n, 4000)
    if ascii_ratio < 0.90:
        return None
    alpha = sum(1 for c in text if c.isalpha()) / n
    if kind == "code":
        if alpha < 0.25:            # code has symbols
            return None
    elif alpha < 0.55:
        return None
    low = text.lower()
    hits = sum(1 for j in JUNK if j in low)
    if hits >= 2 or (hits >= 1 and n < 1500):
        return None
    lines = [l.strip() for l in text.split("\n") if l.strip()]
    if len(lines) >= 6:
        uniq = len(set(lines))
        if uniq / len(lines) < 0.60:
            return None
    # English sanity: common-word coverage (web/story/math prose)
    if kind != "code":
        words = re.findall(r"[a-z']+", low)
        if len(words) < 40:
            return None
        cw = sum(1 for w in words[:600] if w in COMMON_WORDS)
        if cw / min(len(words), 600) < 0.18:   # simple-English stories score ~0.28
            return None
    return text


def norm_fp(text: str) -> str:
    return hashlib.md5(re.sub(r"\s+", " ", text.lower().strip()).encode()
                       ).hexdigest()


def shingle_sketch(text: str, k: int = 6, n_words: int = 10) -> tuple | None:
    words = text.lower().split()
    if len(words) < n_words * 3:
        return None
    hs = []
    for i in range(0, min(len(words) - n_words, 4000), 3):
        g = " ".join(words[i:i + n_words])
        hs.append(int(hashlib.md5(g.encode()).hexdigest()[:12], 16))
    if len(hs) < k:
        return None
    return tuple(sorted(hs)[:k])


# ------------------------------------------------------------ gsm8k guard --
def load_gsm_fps() -> set[str]:
    fps = set()
    if os.path.exists(GSM_CACHE):
        try:
            items = json.load(open(GSM_CACHE))
            for it in items:
                q = it.get("q") or it.get("question", "")
                if q:
                    fps.add(norm_fp(q[:96]))
                    fps.add(norm_fp(q))
        except Exception as e:
            print(f"[guard] gsm cache unreadable: {e}", flush=True)
    print(f"[guard] {len(fps)} GSM8K-test fingerprints loaded", flush=True)
    return fps


# ------------------------------------------------------------- collectors --
def collect_fineweb(limit_docs: int, seen_fps: set,
                    stats: Counter, gsm_fps: set) -> list[dict]:
    """pyarrow row-group iteration over fineweb-edu sample-10BT (bounded RAM).

    HF `datasets` streaming buffers whole parquet shards (~2.1GB) and gets
    OOM-killed in this 4GB sandbox; raw row groups over HTTP stay ~50MB."""
    import fsspec
    import pyarrow.parquet as pq
    url = ("https://huggingface.co/datasets/HuggingFaceFW/fineweb-edu/"
           "resolve/main/sample/10BT/000_00000.parquet")
    if os.path.exists(os.path.join(CHK, "fineweb_url_ok")) is False:
        pass
    out, seen_exact = [], set()
    t0 = time.time()
    with fsspec.open(url, "rb", block_size=8 << 20) as f:
        pf = pq.ParquetFile(f)
        print(f"[fineweb] {pf.num_row_groups} row groups, "
              f"{pf.metadata.num_rows} rows in shard 0", flush=True)
        stop = False
        for rg in range(pf.num_row_groups):
            if stop or len(out) >= limit_docs:
                break
            tbl = pf.read_row_group(rg, columns=["text"])
            texts = tbl.column("text").to_pylist()
            del tbl
            for text in texts:
                if len(out) >= limit_docs:
                    stop = True
                    break
                c = clean_doc(text, "web")
                if c is None:
                    stats["fineweb_reject"] += 1
                    continue
                fp = norm_fp(c[:4000])
                if fp in seen_exact or fp in seen_fps:
                    stats["fineweb_dup"] += 1
                    continue
                seen_exact.add(fp)
                seen_fps.add(fp)
                out.append({"domain": "chat", "source": "hf:fineweb-edu",
                            "text": c, "doc_id": f"fw-{len(out):06d}"})
                if len(out) % 5000 == 0:
                    print(f"[fineweb] {len(out)} docs kept, "
                          f"{time.time()-t0:.0f}s", flush=True)
                if len(out) % 30000 == 0:
                    checkpoint_save("fineweb", out)
            del texts
    print(f"[fineweb] kept {len(out)}, rejected {stats['fineweb_reject']}, "
          f"dup {stats['fineweb_dup']}", flush=True)
    checkpoint_save("fineweb", out)
    return out


def collect_tinystories(limit_docs: int, seen_fps: set) -> list[dict]:
    from datasets import load_dataset
    ds = load_dataset("roneneldan/TinyStories", split="train", streaming=True)
    out = []
    t0 = time.time()
    for row in ds:
        if len(out) >= limit_docs:
            break
        text = row.get("story") or row.get("text") or ""
        c = clean_doc(text, "web")
        if c is None or len(c) < 250:
            continue
        fp = norm_fp(c[:4000])
        if fp in seen_fps:
            continue
        seen_fps.add(fp)
        out.append({"domain": "chat", "source": "hf:tinystories",
                    "text": c, "doc_id": f"ts-{len(out):06d}"})
        if len(out) % 20000 == 0:
            print(f"[stories] {len(out)} docs, {time.time()-t0:.0f}s", flush=True)
        if len(out) % 40000 == 0:
            checkpoint_save("tinystories", out)
    print(f"[stories] kept {len(out)}", flush=True)
    checkpoint_save("tinystories", out)
    return out


def collect_openwebmath(limit_docs: int, seen_fps: set, gsm_fps: set,
                        stats: Counter) -> list[dict]:
    """pyarrow row-group iteration over openwebmath shard 0 (bounded RAM)."""
    import fsspec
    import pyarrow.parquet as pq
    url = ("https://huggingface.co/datasets/open-web-math/open-web-math/"
           "resolve/main/data/train-00000-of-00114-5a023365406cb9c4.parquet")
    out = []
    t0 = time.time()
    with fsspec.open(url, "rb", block_size=8 << 20) as f:
        pf = pq.ParquetFile(f)
        print(f"[openwebmath] {pf.num_row_groups} row groups, "
              f"{pf.metadata.num_rows} rows in shard 0", flush=True)
        stop = False
        for rg in range(pf.num_row_groups):
            if stop or len(out) >= limit_docs:
                break
            tbl = pf.read_row_group(rg, columns=["text"])
            texts = tbl.column("text").to_pylist()
            del tbl
            for text in texts:
                if len(out) >= limit_docs:
                    stop = True
                    break
                c = clean_doc(text, "web")
                if c is None:
                    continue
                fp = norm_fp(c[:96])
                if fp in gsm_fps:
                    stats["math_leak"] += 1
                    continue
                fp4 = norm_fp(c[:4000])
                if fp4 in seen_fps:
                    continue
                seen_fps.add(fp4)
                out.append({"domain": "plan", "source": "hf:openwebmath",
                            "text": c, "doc_id": f"owm-{len(out):06d}"})
                if len(out) % 5000 == 0:
                    print(f"[openwebmath] {len(out)} docs, "
                          f"{time.time()-t0:.0f}s", flush=True)
            del texts
    print(f"[openwebmath] kept {len(out)}, leaks blocked {stats['math_leak']}",
          flush=True)
    return out


def collect_stack_python(limit_files: int, seen_fps: set) -> list[dict]:
    """Code pretrain pool: python_code_instructions_18k parquet (pyarrow,
    bounded RAM) + GitHub chunks_v3_1 code docs. the-stack-smol is gated."""
    import fsspec
    import pyarrow.parquet as pq
    out = []
    t0 = time.time()
    url = ("https://huggingface.co/datasets/iamtarun/"
           "python_code_instructions_18k_alpaca/resolve/main/data/"
           "train-00000-of-00001-8b6e212f3e1ece96.parquet")
    try:
        with fsspec.open(url, "rb", block_size=8 << 20) as f:
            pf = pq.ParquetFile(f)
            tbl = pf.read(columns=["prompt", "code"],
                          use_threads=False)
            for p, cd in zip(tbl.column("prompt").to_pylist(),
                             tbl.column("code").to_pylist()):
                if len(out) >= limit_files:
                    break
                code = f"Task: {p}\n```python\n{cd}\n```" if p else cd
                c = clean_doc(code, "code")
                if c is None or len(c) < 250:
                    continue
                fp = norm_fp(c[:4000])
                if fp in seen_fps:
                    continue
                seen_fps.add(fp)
                out.append({"domain": "code",
                            "source": "hf:python_code_instructions",
                            "text": c, "doc_id": f"stk-{len(out):06d}"})
        print(f"[code-parquet] kept {len(out)} in {time.time()-t0:.0f}s",
              flush=True)
    except Exception as e:
        print(f"[code-parquet] FAILED ({e})", flush=True)
    # plus GitHub chunks code docs (real-world python)
    p_gh = "/home/z/my-project/aegis-repo-clone/aegis/corpus/chunks_v3_1.jsonl"
    gh = 0
    if os.path.exists(p_gh):
        for ln in open(p_gh, encoding="utf-8"):
            try:
                r = json.loads(ln)
            except Exception:
                continue
            if r.get("domain") != "code":
                continue
            c = clean_doc(r.get("text", ""), "code")
            if c is None or len(c) < 250:
                continue
            fp = norm_fp(c[:4000])
            if fp in seen_fps:
                continue
            seen_fps.add(fp)
            out.append({"domain": "code", "source": "aegis:chunks_v3_1",
                        "text": c, "doc_id": f"ghc-{len(out):06d}"})
            gh += 1
    print(f"[code] total {len(out)} (parquet + {gh} github chunks)", flush=True)
    return out


def collect_security(seen_fps: set) -> list[dict]:
    """Security domain: local v4 corpus + GitHub chunks_v3_1 security docs."""
    out, paths = [], [
        os.path.join(AEGIS, "corpus", "corpus_v4.jsonl"),
        "/home/z/my-project/aegis-repo-clone/aegis/corpus/chunks_v3_1.jsonl",
        "/home/z/my-project/aegis-repo-clone/aegis/corpus/corpus_v3_1.jsonl",
    ]
    for p in paths:
        if not os.path.exists(p):
            continue
        for ln in open(p, encoding="utf-8"):
            try:
                r = json.loads(ln)
            except Exception:
                continue
            if r.get("domain") != "it-security":
                continue
            c = clean_doc(r.get("text", ""), "web")
            if c is None:
                continue
            fp = norm_fp(c[:4000])
            if fp in seen_fps:
                continue
            seen_fps.add(fp)
            out.append({"domain": "it-security", "source": f"aegis:{os.path.basename(p)}",
                        "text": c, "doc_id": f"sec-{len(out):06d}"})
    print(f"[security] kept {len(out)}", flush=True)
    return out


# -------------------------------------------------------------- packing --
def pack_domain(docs: list[dict], tok, tag: str, val_docs: list[dict]) -> dict:
    """Encode docs into a preallocated uint16 buffer (no giant python list).
    Returns stats."""
    import gc
    if not docs:
        print(f"[pack] {tag}: NO DOCS, skipped", flush=True)
        return {"blocks": 0, "tokens": 0, "val_blocks": 0}
    # incremental growth: collect into list of small numpy arrays, join at end
    chunks: list[np.ndarray] = []
    total = 0
    for d in docs:
        ids = np.asarray(tok.encode(d["text"][:8000])[:1024], dtype=np.uint16)
        chunks.append(ids)
        chunks.append(np.array([3], dtype=np.uint16))   # EOS between docs
        total += len(ids) + 1
        if len(chunks) > 4096:
            merged = np.concatenate(chunks)
            chunks = [merged]
            gc.collect()
    arr = np.concatenate(chunks)
    del chunks
    gc.collect()
    n_blocks = len(arr) // BLOCK
    arr = arr[:n_blocks * BLOCK].reshape(n_blocks, BLOCK)
    rng = np.random.default_rng(SEED + hash(tag) % 1000)
    rng.shuffle(arr)
    np.save(os.path.join(OUT, f"pretrain_{tag}.npy"), arr)
    del arr
    gc.collect()
    # val pack
    v: list[np.ndarray] = []
    nv_total = 0
    for d in val_docs:
        ids = np.asarray(tok.encode(d["text"][:4000])[:512], dtype=np.uint16)
        v.append(ids)
        v.append(np.array([3], dtype=np.uint16))
        nv_total += len(ids) + 1
    if v:
        v_arr = np.concatenate(v)
        nv = len(v_arr) // BLOCK
        v_arr = v_arr[:nv * BLOCK].reshape(nv, BLOCK)
        np.save(os.path.join(OUT, f"pretrain_val_{tag}.npy"), v_arr)
        del v_arr
    else:
        nv = 0
    gc.collect()
    return {"blocks": int(n_blocks), "tokens": int(n_blocks * BLOCK),
            "val_blocks": int(nv)}


def main() -> None:
    t0 = time.time()
    random.seed(SEED)
    gsm_fps = load_gsm_fps()
    seen_fps: set = set(gsm_fps)          # global exact-dup pool
    stats: Counter = Counter()

    # ---------------- collect (checkpointed; each stage resumes) ----------
    fw = checkpoint_load("fineweb")
    if fw is None:
        fw = collect_fineweb(150_000, seen_fps, stats, gsm_fps)
        checkpoint_save("fineweb", fw)
    for d in fw:
        seen_fps.add(norm_fp(d["text"][:4000]))
    ts = checkpoint_load("tinystories")
    if ts is None:
        ts = collect_tinystories(120_000, seen_fps)
        checkpoint_save("tinystories", ts)
    for d in ts:
        seen_fps.add(norm_fp(d["text"][:4000]))
    owm = checkpoint_load("openwebmath")
    if owm is None:
        owm = collect_openwebmath(45_000, seen_fps, gsm_fps, stats)
        checkpoint_save("openwebmath", owm)
    for d in owm:
        seen_fps.add(norm_fp(d["text"][:4000]))
    stk = checkpoint_load("stack")
    if stk is None:
        stk = collect_stack_python(14_000, seen_fps)
        checkpoint_save("stack", stk)
    sec = checkpoint_load("security")
    if sec is None:
        sec = collect_security(seen_fps)
        checkpoint_save("security", sec)

    all_docs = {"chat": fw + ts, "plan": owm, "code": stk, "it-security": sec}
    for dom, docs in all_docs.items():
        print(f"[collect] {dom}: {len(docs)} docs, "
              f"{sum(len(d['text']) for d in docs):,} chars", flush=True)

    # ---------------- near-dup pass (bottom-k sketch) ----------------
    for dom, docs in all_docs.items():
        buckets: dict[tuple, str] = {}
        keep = []
        for d in docs:
            sk = shingle_sketch(d["text"])
            if sk is None:
                keep.append(d)
                continue
            key = sk
            if key in buckets:
                stats["near_dup"] += 1
                continue
            buckets[key] = d["doc_id"]
            keep.append(d)
        all_docs[dom] = keep
        print(f"[neardup] {dom}: kept {len(keep)} "
              f"(dropped {stats['near_dup']} so far)", flush=True)

    # ---------------- holdout ----------------
    train_docs, val_docs = {}, {}
    for dom, docs in all_docs.items():
        tr, va = [], []
        for d in docs:
            h = int(hashlib.md5(d["doc_id"].encode()).hexdigest()[:8], 16)
            (va if h % 50 == 0 else tr).append(d)   # 2% val
        train_docs[dom], val_docs[dom] = tr, va
        print(f"[split] {dom}: train {len(tr)} / val {len(va)}", flush=True)

    # ---------------- tokenizer (32k BPE; cached if already fitted) ------
    sys.path.insert(0, "/home/z/my-project/qai-framework")
    from qai.tokenizers.bpe_fast import BPETokenizerFast
    tok_path = os.path.join(OUT, "tokenizer.json")
    if os.path.exists(tok_path) and os.path.getsize(tok_path) > 1000:
        tok = BPETokenizerFast.load(tok_path)
        print(f"[tokenizer] loaded cached 32k BPE (vocab={tok.vocab_size})",
              flush=True)
    else:
        tok = BPETokenizerFast(vocab_size=VOCAB)
        fit_pool = []
        per_dom_budget = {"chat": 45_000_000, "plan": 20_000_000,
                          "code": 16_000_000, "it-security": 6_000_000}
        for dom, budget in per_dom_budget.items():
            acc, docs_sorted = 0, sorted(train_docs[dom],
                                         key=lambda d: -len(d["text"]))
            for d in docs_sorted:
                if acc >= budget:
                    break
                t = d["text"][:20000]
                fit_pool.append(t)
                acc += len(t)
        rng = random.Random(SEED)
        rng.shuffle(fit_pool)
        print(f"[tokenizer] fitting 32k BPE on {len(fit_pool)} docs, "
              f"{sum(map(len, fit_pool)):,} chars", flush=True)
        tok.fit(fit_pool)
        tok.save(tok_path)
        del fit_pool
        import gc; gc.collect()
        print(f"[tokenizer] vocab={tok.vocab_size} in {time.time()-t0:.0f}s",
              flush=True)
    # sanity roundtrip
    rt = tok.decode(tok.encode("SQL injection is an attack on databases."))
    assert "SQL injection" in rt or "sql injection" in rt.lower()

    # ---------------- pack ----------------
    manifest = {"built": time.strftime("%Y-%m-%d %H:%M:%S"),
                "vocab": tok.vocab_size, "block": BLOCK, "domains": {}}
    total_tokens = 0
    for dom in ["chat", "plan", "code", "it-security"]:
        st = pack_domain(train_docs[dom], tok, dom, val_docs[dom])
        manifest["domains"][dom] = {
            "train_docs": len(train_docs[dom]), "val_docs": len(val_docs[dom]),
            **st}
        total_tokens += st["tokens"]
        print(f"[pack] {dom}: {st['tokens']:,} tokens "
              f"({st['blocks']} blocks), val {st['val_blocks']}", flush=True)

    manifest["total_tokens"] = total_tokens
    manifest["cleaning"] = dict(stats)
    manifest["leak_guard"] = f"{len(gsm_fps)} gsm8k test fingerprints active"
    manifest["seconds"] = round(time.time() - t0, 1)
    with open(os.path.join(OUT, "manifest_v5.json"), "w") as f:
        json.dump(manifest, f, indent=2)
    print(f"\n[DONE] total {total_tokens:,} pretrain tokens "
          f"({total_tokens/4/1e6:.1f}x the v4 corpus' ~3M tokens) "
          f"in {time.time()-t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()
