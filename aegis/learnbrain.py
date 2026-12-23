#!/usr/bin/env python3
"""
AEGIS LearnBrain — genuine internet learning into a DEDICATED brain.

The user's ask: "give it internet access and see what it will try to learn,
and if the learning was really genuine — is it saving it in this new sort
of brain, a brain that gets trained on that specific thing?"

This module is that feature, end to end:

  1. FETCH      the agent pulls REAL pages from the live internet itself
                (direct HTTP; transport logged honestly). It records what
                it found — you can view what it is learning at every step.
  2. EXTRACT    sentences, dedup, length filter. Dropped reasons counted.
  3. AUDIT      QAI's quality_report (framework tool, BUG-018 fixed API)
                must pass before anything is trained on.
  4. SPLIT      train / held-out (deterministic seed). Held-out facts are
                NEVER trained on — they are the exam.
  5. TRAIN      a DEDICATED tiny brain per topic via QAI
                (qai.build causal_lm + WordTokenizer — no hand-rolled
                trainer). The brain lives in aegis/brains/<topic>/ and is
                separate from the MoE until proven.
  6. QUIZ       the exam is completion of held-out facts: the trained
                brain vs an UNTRAINED control brain of the same
                architecture, on the same prefixes. Learning is genuine
                only if the trained brain beats random-init by a clear
                margin on facts it never saw.
  7. PERSIST    the qai.TryLoop drives retraining (baseline -> longer ->
                wider) with failure notes fed forward — the loop does not
                give up; you set the attempt budget.
  8. MERGE      registered into brains/registry.json ONLY on gate pass;
                failed brains go to brains/_quarantine/ with full evidence.
                No mercy.
"""
from __future__ import annotations

import json
import os
import re
import sys
import time

import numpy as np
import torch

import journal

QAI_DIR = "/home/z/my-project/qai-framework"
AEGIS_DIR = "/home/z/my-project/aegis"
for p in (QAI_DIR, AEGIS_DIR):
    if p not in sys.path:
        sys.path.insert(0, p)

import qai
from qai.tokenizers import WordTokenizer
from improver import perplexity             # framework-proven ppl scorer


def pin_torch_threads() -> None:
    """BUG-033 helper: pin CPU thread pools so torch reductions are
    bit-stable. (The deeper half of BUG-033 is fixed at the call sites:
    the QAI transformer technique seeds only in generate(), never in
    train()/init, so every learn round used a different random init and
    marginal gates flipped run-to-run. learnbrain now seeds explicitly
    before every build — see _train_brain/_untrained_control.)"""
    try:
        torch.set_num_threads(1)
        try:
            torch.set_num_interop_threads(1)
        except RuntimeError:
            pass  # interop pool already initialized elsewhere — fine
    except Exception:
        pass  # never let thread pinning break a learning round


LEARN_SEED = 42  # BUG-033: fixed init seed — same for brain AND control


def seeded_build(hp: dict, epochs: int):
    """qai.build with a pinned, deterministic weight init.

    Brain and control deliberately share ONE seed: identical init +
    identical architecture means the gate measures exactly what the
    topic DATA taught, not init luck (paired-experiment design).

    BUG-033 framework debt now paid: the transformer technique accepts a
    native `seed=` that pins BOTH init (in _build_model) and the training
    run (in fit(): shuffling, dropout). We still seed the global RNGs
    here as belt-and-suspenders for anything the technique doesn't cover
    (e.g. tokenizer draws during data prep)."""
    pin_torch_threads()
    torch.manual_seed(LEARN_SEED)
    np.random.seed(LEARN_SEED)
    return qai.build(technique="transformer", task_type="causal_lm",
                     d_model=hp["d_model"], n_heads=4,
                     n_layers=hp["n_layers"], max_seq_len=128,
                     epochs=epochs, lr=3e-4, dropout=0.1,
                     seed=LEARN_SEED)

BRAINS_DIR = os.path.join(AEGIS_DIR, "brains")
REGISTRY = os.path.join(BRAINS_DIR, "registry.json")
QUARANTINE = os.path.join(BRAINS_DIR, "_quarantine")

UA = ("Mozilla/5.0 (X11; Linux x86_64) AppleWebKit/537.36 "
      "AEGIS-LearnBrain/2.8 (research)")
SENT_MIN, SENT_MAX = 60, 300

# strategy table for the persistence loop: each attempt attacks training
# differently, and the next attempt sees the previous failures
STRATEGIES = {
    "baseline": dict(d_model=128, n_layers=2, epochs=30),
    "longer":   dict(d_model=128, n_layers=2, epochs=60),
    "wider":    dict(d_model=192, n_layers=3, epochs=60),
}


# --------------------------------------------------------------------------
# 1-2. fetch + extract
# --------------------------------------------------------------------------
def _strip_html(html: str) -> str:
    t = re.sub(r"<script[\s\S]*?</script>|<style[\s\S]*?</style>", " ", html)
    t = re.sub(r"<[^>]+>", " ", t)
    # BUG-036: decode ALL HTML entities (&#39; -> ', &quot; -> ", &#x27;…).
    # Partial handling leaked "target&#39;s" into the phishing study
    # stream; entity garbage fragments the tokenizer vocab and quiz text.
    import html as _html
    t = _html.unescape(t)
    return re.sub(r"\s+", " ", t)


def fetch_internet(urls: list, timeout: int = 25) -> dict:
    """Pull real pages from the live internet. Returns the fetch report —
    this is the 'view what it is learning' window."""
    import requests
    sources, errors = [], []
    for url in urls:
        try:
            r = requests.get(url, headers={"User-Agent": UA}, timeout=timeout)
            if r.status_code != 200:
                errors.append({"url": url, "error": f"HTTP {r.status_code}"})
                continue
            text = _strip_html(r.text)
            sources.append({"url": url, "title": url.rsplit("/", 1)[-1]
                            or url, "http": r.status_code,
                            "bytes": len(r.content), "chars": len(text),
                            "text": text})
        except Exception as e:
            errors.append({"url": url, "error": f"{type(e).__name__}: "
                                              f"{str(e)[:90]}"})
    return {"transport": "direct_http", "sources": sources, "errors": errors}


# BUG-035: navigation/CTA/marketing boilerplate that poisons study streams.
# The phishing round (2026-12-23) proved the need: quiz items came out as
# "Secure Your Early Bird Rate Now --> Platform + Pricing" and
# "Filter by: Filter by: Mac" — real gates correctly failed the brain, but
# the waste was avoidable. These patterns never look like study prose.
_BOILERPLATE_RE = re.compile(
    r"(sign ?up|subscribe|newsletter|cookie|cookies|"
    r"all rights reserved|privacy policy|terms of (service|use)|"
    r"filter by|sort by|add to cart|buy now|free trial|early bird|"
    r"get started|contact us|request a demo|book a (call|demo)|"
    r"follow us|share this|posted in|leave a (comment|reply)|"
    r"download (now|the|our|your)|watch now|listen now|"
    r"\bpodcast\b|webinar|white ?paper|customer story|"
    r"start your free|no credit card|money[- ]back|"
    r"\bcopyright\b|\ball rights\b|page not found|breadcrumb|"
    r"jump to content|skip to (main|content)|back to top)",
    re.I,
)


def _looks_like_prose(s: str) -> bool:
    """True when a sentence is studyable prose, not UI/nav/marketing text."""
    if _BOILERPLATE_RE.search(s):
        return False
    if re.search(r"(-->|==>|>>|«|»|\|)", s):
        return False
    words = re.findall(r"[a-z0-9]+", s.lower())
    if len(words) < 8:
        return False
    caps = sum(1 for w in words if w.isupper() and len(w) > 1)
    if caps >= 3:  # nav items are often ALL CAPS ("PLATFORM OVERVIEW")
        return False
    return True


def extract_sentences(sources: list) -> tuple:
    """Deduped, length-filtered sentences + an honest accounting of what
    was thrown away. Handles hard line-wraps (PDFs, Gutenberg books):
    single newlines are soft wraps inside a sentence, blank lines are
    paragraph breaks — normalized before splitting. BUG-035: nav/CTA/
    marketing boilerplate is dropped before it can reach a training
    stream or a quiz."""
    kept, seen, dup, short, boiler = [], set(), 0, 0, 0
    boiler_examples = []
    for src in sources:
        raw = src["text"]
        # merge soft line wraps; keep paragraph breaks as boundaries
        raw = re.sub(r"(?<!\n)\n(?!\n)", " ", raw)
        raw = re.sub(r"\n{2,}", "\n", raw)
        for s in re.split(r"(?<=[.!?])\s+|\n", raw):
            s = s.strip()
            if len(s) < SENT_MIN:
                short += 1
                continue
            if len(s) > SENT_MAX:
                s = s[:SENT_MAX]
            key = s.lower()
            if key in seen:
                dup += 1
                continue
            seen.add(key)
            if not _looks_like_prose(s):
                boiler += 1
                if len(boiler_examples) < 8:
                    boiler_examples.append(s[:80])
                continue
            kept.append(s)
    return kept, {"kept": len(kept), "dropped_duplicate": dup,
                  "dropped_short": short,
                  "dropped_boilerplate": boiler,
                  "boilerplate_examples": boiler_examples}


# --------------------------------------------------------------------------
# 4-5. quiz construction + brain training
# --------------------------------------------------------------------------
def _build_quiz(train_sents, held_sents, tok, max_items: int = 14) -> list:
    """Held-out completion exam: target word (>=5 letters, known to the
    tokenizer, seen >=2x in TRAIN text so this tests usage, not vocab)."""
    train_blob = " ".join(train_sents).lower()
    items, used = [], set()
    for s in held_sents:
        words = re.findall(r"[a-z][a-z-]{4,}", s.lower())
        cands = [w for w in words if train_blob.count(w) >= 2
                 and w not in used]
        if not cands:
            continue
        target = max(cands, key=len)
        idx = s.lower().rfind(target)
        prefix, after = s[:idx].strip(), s[idx + len(target):].strip()
        if len(prefix) < 12:
            continue
        enc = tok.encode(" " + target)
        if not enc:
            continue
        used.add(target)
        items.append({"prefix": prefix, "target": target,
                      "target_id": enc[0], "after": after,
                      "sentence": s})
        if len(items) >= max_items:
            break
    return items


def _train_brain(docs: list, hp: dict, tok):
    model = seeded_build(hp, hp["epochs"])
    model.train(docs, tokenizer=tok, verbose=False)
    return model


def _untrained_control(hp: dict, tok, train_sents=None, quiz_targets=None):
    """The 'before learning' control: SAME architecture, but trained only on
    neutral filler that shares no topic words — so it has a working net and
    generic language warm-up, yet zero knowledge of the topic's facts.
    (qai.build leaves technique.net=None until .train() runs, and an
    all-random control would measure nothing but init noise.)"""
    control = seeded_build(hp, 2)
    banned = set(quiz_targets or [])
    filler = [s for s in _FILLER_SENTENCES
              if not any(w in s.lower() for w in banned)]
    docs = (filler * max(1, 8 // max(len(filler), 1)))[:80]
    control.train(docs, tokenizer=tok, verbose=False)
    return control


_FILLER_SENTENCES = [
    "she walks along the quiet river before breakfast every single morning.",
    "the baker kneads the dough slowly and waits for it to rise fully.",
    "his guitar practice fills the small room with warm evening sounds.",
    "they planted tomatoes and basil together so the insects stayed away.",
    "the old lighthouse keeper counts ships through his brass telescope.",
    "marla reads poetry aloud while the kettle hums in the next room.",
    "the tailor measured twice and cut the blue cloth only once.",
    "children raced paper boats down the gutter after the heavy rain.",
    "the clockmaker polished each gear until the whole watch sang softly.",
    "grandfather whittles small wooden birds by the fireside in winter.",
    "the librarian shelved every atlas exactly where the catalogue insisted.",
    "our neighbor repairs bicycles and lends his tools freely on weekends.",
    "the choir rehearsed the round until the harmonies locked together.",
    "she keeps a jar of river stones labeled by the month she found them.",
    "the ferryman knows every sandbar between the two stone bridges.",
    "honey bees returned to the lavender boxes as the afternoon warmed.",
    "the postman whistles the same tune from the corner to the square.",
    "apples bobbed in the wooden tub at the harvest fair last autumn.",
    "the pianist tunes the concert hall instrument hours before guests.",
    "they followed the map until the trail forked near the waterfall.",
    "the weaver dyed the wool with walnut husks and rusty nails.",
    "every saturday the market bell rings twice before the stalls open.",
    "the astronomer sketched the comet with chalk on the observatory floor.",
    "he rebuilt the stone wall the way his great uncle described in letters.",
    "the chef tasted the broth and added thyme from the window box.",
    "snow slid from the greenhouse roof and cracked the ice below.",
    "the minstrel tuned his lute while the tavern keeper stacked logs.",
    "she sketches the harbor each dusk until the ferries extinguish lights.",
    "the cobbler argued with the mirror about the width of last year's boots.",
    "waves erased the castle they built from wet sand before lunchtime.",
]


def _target_nll(model, tok, prefix: str, target: str,
                max_len: int = 128) -> float:
    """Mean NLL of `target` (1 token in the word-level tokenizer) given
    `prefix` under a causal LM. Same math as moe.score_continuation, but
    sized for single-word completions (that scorer requires >=2 tokens
    and returns inf for one-word targets)."""
    net = model.technique.net
    net.eval()
    ids_p = tok.encode(prefix)[-max_len:]
    ids_t = tok.encode(" " + target)
    if not ids_p or not ids_t:
        return float("inf")
    ids = (ids_p + ids_t)[-max_len:]
    if len(ids) < 2:
        return float("inf")
    x = torch.tensor([ids[:-1]], dtype=torch.long, device=model.technique.device)
    with torch.no_grad():
        logits = net(x)[0].cpu().numpy()
    shifted = logits - logits.max(axis=-1, keepdims=True)
    logsumexp = np.log(np.exp(shifted).sum(axis=-1))
    start = len(ids_p) - 1                      # rows predicting target tokens
    end = len(ids) - 1
    if end <= start:
        return float("inf")
    y = np.array(ids[start + 1: end + 1])
    logp = shifted[start:end, y] - logsumexp[start:end]
    return float(-logp.mean())


def _topk_hit(model, tok, prefix: str, target_id: int, k: int = 8) -> bool:
    net = model.technique.net
    net.eval()
    ids = tok.encode(prefix)[-127:]
    if len(ids) < 3:
        return False
    x = torch.tensor([ids], dtype=torch.long, device=model.technique.device)
    with torch.no_grad():
        logits = net(x)[0][-1]
    topk = torch.topk(logits, k).indices.cpu().tolist()
    return int(target_id) in topk


def _quiz(model, control, tok, items) -> list:
    rows = []
    for it in items:
        tnll = _target_nll(model, tok, it["prefix"], it["target"])
        cnll = _target_nll(control, tok, it["prefix"], it["target"])
        rows.append({
            "prefix": it["prefix"][:80],
            "target": it["target"],
            "trained_nll": round(float(tnll), 3),
            "control_nll": round(float(cnll), 3),
            "topk_hit": _topk_hit(model, tok, it["prefix"], it["target_id"]),
            "control_topk_hit": _topk_hit(control, tok, it["prefix"],
                                          it["target_id"]),
            "win": bool(tnll < cnll - 0.30),
        })
    return rows


# --------------------------------------------------------------------------
# the full loop
# --------------------------------------------------------------------------
class LearnBrain:
    def __init__(self, brains_dir: str = BRAINS_DIR):
        self.dir = brains_dir
        os.makedirs(self.dir, exist_ok=True)
        self.registry_path = os.path.join(self.dir, "registry.json")

    # -- registry ----------------------------------------------------------
    def _norm(self, slug: str, r: dict) -> dict:
        """Backfill defaults for brains registered before the store existed."""
        r.setdefault("state", "active")
        r.setdefault("shelf", categorize(r.get("topic", slug)))
        return r

    def registry(self) -> dict:
        if os.path.exists(self.registry_path):
            return {slug: self._norm(slug, r)
                    for slug, r in json.load(open(self.registry_path)).items()}
        return {}

    def _save_registry(self, reg: dict) -> None:
        json.dump(reg, open(self.registry_path, "w"), indent=1)

    # -- learn -------------------------------------------------------------
    def learn(self, topic: str, urls: list | None = None,
              sources: list | None = None, max_attempts: int = 3,
              audit_fn=None, force: bool = False,
              max_sents: int = 400) -> dict:
        t0 = time.time()
        slug = re.sub(r"[^a-z0-9]+", "-", topic.lower()).strip("-")[:40]

        # 0. CHECK OLD KNOWLEDGE FIRST — never retrain over a brain that
        #    already holds this topic (and its exam history) unless forced.
        if not force and slug in self.registry():
            prev = self.registry()[slug]
            return {"ok": True, "stage": "already_known", "merged": True,
                    "slug": slug,
                    "why": "a quiz-gated brain for this topic already "
                           "exists — consult it, or pass force=True to "
                           "retrain",
                    "existing": {k: prev.get(k) for k in
                                 ("ppl_brain", "win_rate", "ts", "sources")}}

        # 1. FETCH (internet) ------------------------------------------------
        if sources is None:
            if not urls:
                raise ValueError("give urls or pre-fetched sources")
            fetch = fetch_internet(urls)
            sources = fetch["sources"]
            fetch_report = {k: v for k, v in fetch.items() if k != "sources"}
            fetch_report["pages"] = [{"url": s["url"], "http": s["http"],
                                      "bytes": s["bytes"], "chars": s["chars"]}
                                     for s in sources]
        else:
            fetch_report = {"transport": "pre_fetched",
                            "pages": [{"url": s.get("url", "local"),
                                       "chars": len(s["text"])}
                                      for s in sources]}
        if not sources:
            return {"ok": False, "stage": "fetch",
                    "why": "no page reachable", "fetch": fetch_report}

        # 2. EXTRACT ----------------------------------------------------------
        sents, extract_report = extract_sentences(sources)
        # per-source sentence lists power CROSS-VERIFICATION: a fact seen
        # in >=2 distinct sources is trustworthy; single-source facts are
        # labeled as such (never silently trusted)
        sents_by_src = [[s for s in re.split(r"(?<=[.!?])\s+", src["text"])
                         if len(s) >= 30] for src in sources]
        if len(sents) < 40:
            return {"ok": False, "stage": "extract",
                    "why": f"only {len(sents)} usable sentences",
                    "extract": extract_report}
        # STUDY SELECTION: a whole novel is thousands of sentences — the
        # agent studies a deterministic, evenly-spread selection (like
        # reading sample chapters), never the raw firehose.
        if max_sents and len(sents) > max_sents:
            idx = np.linspace(0, len(sents) - 1, max_sents).astype(int)
            sents = [sents[i] for i in idx]
            extract_report["sampled_to"] = len(sents)

        # 3. AUDIT (QAI quality gate — no dirty data trains) ------------------
        from qai.data import quality_report
        try:
            audit = quality_report(sents)
        except Exception as e:
            audit = {"error": f"{type(e).__name__}: {str(e)[:120]}"}
        audit_ok = isinstance(audit, dict) and "error" not in audit
        if audit_fn is not None:
            audit_ok = audit_fn(audit)

        # 3.5 CONTRADICTION CLIP (learning-time law) --------------------------
        # "when it's learning and it sees something it knows but different,
        # that's a contradiction -> find out which is right -> if wrong,
        # clip it so the weights never learn the lie." Runs BEFORE the
        # split: both the training stream AND the held-out exam stay clean.
        # BUG-030 (fixed 2026-12-22): this block referenced `report`
        # before it existed — every learn() call died here, so the
        # learning-time clipper NEVER ran in the live local pipeline
        # (only the in-kernel copy ever fired). `report` is now created
        # before the clip stage and every later stage appends to it.
        report = {"stage_ts": time.strftime("%Y-%m-%d %H:%M:%S")}
        try:
            from contradictions_v3 import clip_learning_stream, knowledge_store
            sents, clip_report = clip_learning_stream(
                sents, knowledge_store(), source="web", domain=slug)
            report["contradiction_clip"] = clip_report
            journal.log_event("clip-out", stage="learnbrain", topic=topic,
                              clipped=clip_report["clipped"],
                              corrections=clip_report["corrections"],
                              unverified=clip_report["unverified_kept"])
        except Exception as e:
            clip_report = {"error": f"{type(e).__name__}: {str(e)[:120]}"}
            report["contradiction_clip"] = clip_report

        # 4. SPLIT (held-out = the exam; never trained on) --------------------
        rng = np.random.RandomState(42)
        order = rng.permutation(len(sents))
        n_hold = max(12, int(len(sents) * 0.2))
        held_idx, train_idx = order[:n_hold], order[n_hold:]
        train_sents = [sents[i] for i in train_idx]
        held_sents = [sents[i] for i in held_idx]

        tok = WordTokenizer(lowercase=True, min_freq=1, max_vocab=8000)
        # min_freq=1: a 300-sentence corpus mentions key facts ONCE — a
        # min_freq=2 tokenizer silently deletes exactly the facts we want
        # the brain to hold (learned the hard way: "mobius" and "2040"
        # vanished from vocab, then from every exam)
        tok.fit(train_sents)
        quiz_items = _build_quiz(train_sents, held_sents, tok)
        # multi-source defense against wrong training: label every exam
        # fact with whether >=2 independent sources state the same thing
        for it in quiz_items:
            it["cross_verified"] = _cross_verify(sents_by_src, it["sentence"])
        if len(quiz_items) < 6:
            return {"ok": False, "stage": "quiz_construction",
                    "why": f"only {len(quiz_items)} held-out quiz items",
                    "extract": extract_report}
        n_xv = sum(1 for it in quiz_items if it["cross_verified"])

        # 5-7. TRAIN + QUIZ + PERSIST via qai.TryLoop -------------------------
        report: dict = {}

        def attempt(strategy: str, failure_notes: str) -> dict:
            hp = dict(STRATEGIES[strategy])
            brain = _train_brain(train_sents, hp, tok)
            control = _untrained_control(hp, tok, train_sents,
                                         quiz_targets={it["target"]
                                                       for it in quiz_items})
            ppl_b = perplexity(brain, tok, held_sents)
            ppl_c = perplexity(control, tok, held_sents)
            rows = _quiz(brain, control, tok, quiz_items)
            for r_, it_ in zip(rows, quiz_items):
                r_["cross_verified"] = bool(it_["cross_verified"])
            win_rate = float(np.mean([r["win"] for r in rows])) if rows else 0.0
            hit_rate = float(np.mean([r["topk_hit"] for r in rows])) if rows else 0.0
            ctrl_hit = float(np.mean([r["control_topk_hit"] for r in rows])) if rows else 0.0
            ratio = ppl_b / max(ppl_c, 1e-9)
            gate = {
                "ppl_ratio": round(ratio, 3),
                "ppl_pass": bool(ratio < 0.85),
                "win_rate": round(win_rate, 3),
                "win_pass": bool(win_rate >= 0.40),
                "hit_rate": round(hit_rate, 3),
                "control_hit_rate": round(ctrl_hit, 3),
                "hit_pass": bool(hit_rate >= ctrl_hit + 0.10 and hit_rate >= 0.15),
            }
            passed = gate["ppl_pass"] and gate["win_pass"] and gate["hit_pass"]
            fails = [k for k, v in gate.items()
                     if k.endswith("_pass") and not v]
            gate.update({
                "pass": bool(passed),
                "why": "all gates passed" if passed
                       else "failed: " + ", ".join(fails),
                "seen_failure_notes": failure_notes[:200],
            })
            return {"strategy": strategy, "hp": hp,
                    "ppl_brain": round(ppl_b, 2), "ppl_control": round(ppl_c, 2),
                    "quiz": rows, "gate": gate,
                    "_model": brain, "_control": control}

        def verify(rep: dict):
            return bool(rep["gate"]["pass"]), rep["gate"]["why"]

        loop = qai.TryLoop(attempt, verify,
                           strategies=list(STRATEGIES)[:max_attempts],
                           max_attempts=max_attempts)
        result = loop.run()
        report = result.best_output or {}
        report.update({
            "topic": topic, "slug": slug, "ts": time.strftime("%Y-%m-%d %H:%M:%S"),
            "fetch": fetch_report, "extract": extract_report,
            "audit": audit, "audit_ok": bool(audit_ok),
            # BUG-030: keep the contradiction-clip evidence (set in stage 3.5)
            # alive across the report reassignment above
            "contradiction_clip": clip_report,
            "split": {"train_sents": len(train_sents),
                      "heldout_sents": len(held_sents),
                      "quiz_items": len(quiz_items)},
            "sources_used": len(sources),
            "cross_verified_facts": n_xv,
            "cross_verified_rate": round(n_xv / max(len(quiz_items), 1), 2),
            "hp_arch": {"d_model": report.get("hp", {}).get("d_model"),
                        "n_layers": report.get("hp", {}).get("n_layers")},
            "persistence": result.summary(),
            "attempts": result.history,
            "attempts_used": result.attempts,
            "elapsed_s": round(time.time() - t0, 1),
        })

        # 8. MERGE on proof, quarantine otherwise -----------------------------
        passed = bool(report.get("gate", {}).get("pass")) and audit_ok
        report["merged"] = passed
        dest = os.path.join(self.dir, slug) if passed else \
            os.path.join(QUARANTINE, f"{slug}-{int(time.time())}")
        os.makedirs(dest, exist_ok=True)
        brain = report.pop("_model", None)
        report.pop("_control", None)  # never serialize live models
        if brain is None:  # fallback: retrain with the winning strategy
            try:
                strat = report.get("strategy") if report.get("strategy") \
                    in STRATEGIES else "baseline"
                brain = _train_brain(train_sents, dict(STRATEGIES[strat]), tok)
            except Exception as e:
                report["save_error"] = f"{type(e).__name__}: {str(e)[:120]}"
        if brain is not None:
            try:
                brain.save(os.path.join(dest, "brain.qmodel"))
                tok.save(os.path.join(dest, "tokenizer.json"))
                # persist what it actually studied: makes corpus
                # corroboration measurable per brain (exam facts should
                # 6-gram-match the study text they were drawn from)
                with open(os.path.join(dest, "study_corpus.jsonl"), "w",
                          encoding="utf-8") as f:
                    for s_ in train_sents + held_sents:
                        f.write(json.dumps({"text": s_},
                                           ensure_ascii=False) + "\n")
            except Exception as e:
                report["save_error"] = f"{type(e).__name__}: {str(e)[:120]}"
        json.dump(report, open(os.path.join(dest, "report.json"), "w"),
                  indent=1, ensure_ascii=False)
        report["_model"] = brain  # keep for callers that want to use it now
        report["brain_dir"] = dest

        if passed:
            reg = self.registry()
            reg[slug] = {"topic": topic, "dir": dest,
                         "strategy": report.get("strategy"),
                         "ppl_brain": report.get("ppl_brain"),
                         "ppl_control": report.get("ppl_control"),
                         "win_rate": report.get("gate", {}).get("win_rate"),
                         "hit_rate": report.get("gate", {}).get("hit_rate"),
                         "attempts_used": report.get("attempts_used"),
                         "ts": report["ts"],
                         "sources": [s.get("url") for s in sources],
                         "shelf": categorize(topic),
                         "arch": report.get("hp_arch"),
                         "cross_verified_rate":
                             report.get("cross_verified_rate"),
                         "clipped_out": (report.get("contradiction_clip")
                                         or {}).get("clipped", 0),
                         "state": "active"}
            self._save_registry(reg)
        return report

    # ------------------------------------------------ shelf organization --
    def store(self) -> dict:
        """The brain store: every registered brain on its shelf, grouped
        by category — like well-organized aisles of information."""
        shelves: dict = {}
        for slug, r in self.registry().items():
            shelves.setdefault(r.get("shelf", "general"), {})[slug] = {
                k: r.get(k) for k in ("topic", "ppl_brain", "win_rate",
                                      "state", "cross_verified_rate")}
        return shelves

    def consult(self, question: str, options: list | None = None) -> dict:
        """Route a question to the RIGHT brain on the shelf (best token
        overlap), then answer it there. This is how a store of specialist
        brains behaves: the question walks to the correct aisle."""
        best, best_ov = None, 0
        qw = set(re.findall(r"[a-z0-9]{4,}", question.lower()))
        for slug, r in self.registry().items():
            tw = set(re.findall(r"[a-z0-9]{4,}",
                                (slug + " " + str(r.get("topic", ""))).lower()))
            ov = len(qw & tw)
            if ov > best_ov:
                best, best_ov = slug, ov
        if best is None:
            return {"ok": False, "why": "no registered brain overlaps this "
                                        "question — honest: not learned"}
        if options:
            res = self.answer_multiple_choice(best, question, options)
            # honesty: if the top-two margin is noise-level, say so —
            # a tiny brain should not bluff a ranking it cannot feel
            ranked = res.get("ranked") or []
            if len(ranked) >= 2:
                margin = ranked[0]["nll"] - ranked[1]["nll"]
                res["margin"] = round(margin, 3)
                res["strong"] = bool(margin >= 0.30)
        else:
            res = {"ok": True, "text": self.answer(best, question)}
        res["brain"] = best
        res["overlap"] = best_ov
        return res

    # ------------------------------------------------------- lifecycle --
    # a living brain library: attach, detach, reinstate, merge, retire
    def detach(self, slug: str, reason: str = "manual") -> str:
        reg = self.registry()
        if slug not in reg:
            return f"no registered brain '{slug}'"
        reg[slug]["state"] = "detached"
        reg[slug]["detached_reason"] = reason
        reg[slug]["detached_ts"] = time.strftime("%Y-%m-%d %H:%M:%S")
        self._save_registry(reg)
        return (f"brain '{slug}' DETACHED from active duty (kept safely on "
                f"the shelf; reason: {reason}). It can be reinstated later.")

    def reinstate(self, slug: str) -> str:
        reg = self.registry()
        if slug not in reg:
            return f"no registered brain '{slug}'"
        reg[slug]["state"] = "active"
        reg[slug]["detached_reason"] = ""
        self._save_registry(reg)
        return f"brain '{slug}' REINSTATED to active duty."

    def merge(self, slug_a: str, slug_b: str, new_slug: str | None = None) -> dict:
        """Merge two specialist brains of the SAME architecture by weight
        averaging, then EXAMINE the merged brain on both parents' held-out
        exam items. Only a merged brain that beats both parents' recorded
        hit rates is registered — otherwise the merge is quarantined."""
        reg = self.registry()
        for s in (slug_a, slug_b):
            if s not in reg:
                return {"ok": False, "why": f"no brain '{s}'"}
        ra, rb = reg[slug_a], reg[slug_b]
        if ra.get("arch") != rb.get("arch") or not ra.get("arch"):
            return {"ok": False,
                    "why": "architectures differ or unknown — weight "
                           "averaging is undefined; refusing (no mercy)"}
        ma = qai.load_model(os.path.join(ra["dir"], "brain.qmodel"))
        mb = qai.load_model(os.path.join(rb["dir"], "brain.qmodel"))
        neta, netb = ma.technique.net, mb.technique.net
        sd_a, sd_b = neta.state_dict(), netb.state_dict()
        avg = {k: (sd_a[k].float() + sd_b[k].float()) / 2.0
               for k in sd_a if sd_a[k].dtype.is_floating_point}
        neta.load_state_dict({**sd_a, **avg}, strict=False)
        new_slug = new_slug or f"{slug_a}+{slug_b}"[:40]
        dest = os.path.join(self.dir, re.sub(r"[^a-z0-9]+", "-",
                                             new_slug.lower()))
        os.makedirs(dest, exist_ok=True)
        ma.save(os.path.join(dest, "brain.qmodel"))
        # merged brain is examined on BOTH parents' stored exams
        exams_ok, detail = True, []
        for parent in (slug_a, slug_b):
            rep_path = os.path.join(reg[parent]["dir"], "report.json")
            if not os.path.exists(rep_path):
                continue
            rep = json.load(open(rep_path))
            rows = rep.get("quiz") or rep.get("gate", {}).get("quiz") or []
            items = [{"prefix": r["prefix"], "target": r["target"]}
                     for r in rows[:14]]
            if not items:
                continue
            tok = WordTokenizer.load(os.path.join(reg[parent]["dir"],
                                                  "tokenizer.json"))
            hits = 0
            for it, row in zip(items, rows[:14]):
                nll = _target_nll(ma, tok, it["prefix"], it["target"])
                # identical criterion to the original gate: the merged
                # brain must beat the SAME control the parent faced
                if nll < float(row.get("control_nll", 7.0)) - 0.30:
                    hits += 1
            rate = hits / len(items)
            parent_rate = reg[parent].get("hit_rate") or 0.0
            ok = rate >= parent_rate
            exams_ok = exams_ok and ok
            detail.append({"exam_from": parent, "merged_hit_rate":
                           round(rate, 3), "parent_hit_rate":
                           round(parent_rate, 3), "passed": ok})
        merged_reg = {"topic": f"merge of {slug_a} + {slug_b}",
                      "dir": dest, "strategy": "weight-average",
                      "ppl_brain": None, "ppl_control": None,
                      "win_rate": None, "hit_rate": None,
                      "attempts_used": 0, "ts": time.strftime(
                          "%Y-%m-%d %H:%M:%S"),
                      "sources": [], "shelf": categorize(new_slug),
                      "arch": ra.get("arch"), "cross_verified_rate": None,
                      "state": "active" if exams_ok else "quarantined",
                      "merge_exam": detail}
        reg[new_slug] = merged_reg
        self._save_registry(reg)
        return {"ok": exams_ok, "slug": new_slug, "exams": detail,
                "why": ("merged brain passed both parents' exams — registered"
                        if exams_ok else
                        "merged brain FAILED at least one parent exam — "
                        "registered as 'quarantined', not on active duty")}

    def health_check(self) -> list:
        """Sleep-time consolidation: re-run every active brain's OWN stored
        exam. A brain that no longer beats the control band is flagged as
        decaying — the living-brain equivalent of noticing you forgot."""
        out = []
        for slug, r in self.registry().items():
            if r.get("state") != "active":
                out.append({"slug": slug, "state": r.get("state"),
                            "checked": False})
                continue
            rep_path = os.path.join(r["dir"], "report.json")
            if not os.path.exists(rep_path):
                out.append({"slug": slug, "checked": False,
                            "why": "no stored exam report"})
                continue
            rep = json.load(open(rep_path))
            rows = rep.get("quiz") or []
            if not rows:
                out.append({"slug": slug, "checked": False,
                            "why": "stored exam has no quiz rows"})
                continue
            tok = WordTokenizer.load(os.path.join(r["dir"], "tokenizer.json"))
            model = qai.load_model(os.path.join(r["dir"], "brain.qmodel"))
            hits = 0
            for row in rows[:14]:
                nll = _target_nll(model, tok, row["prefix"], row["target"])
                if nll < float(row.get("control_nll", 7.0)) - 0.30:
                    hits += 1
            now_rate = round(hits / len(rows[:14]), 3)
            before_rate = r.get("hit_rate") or 0.0
            decayed = now_rate < max(before_rate * 0.6, 0.05)
            out.append({"slug": slug, "checked": True,
                        "recall_now": now_rate,
                        "recall_at_merge": before_rate,
                        "decayed": decayed})
            if decayed:
                r["state"] = "decaying"
                self._save_registry(self.registry())
        return out

    def brains_talk(self, slug_a: str, slug_b: str,
                    turns: int = 2) -> str:
        """Two specialist brains in dialogue: each completes a sentence
        about the other's topic. Cheap, honest demo of experts talking —
        the tiny models produce topic-flavored, not flawless, prose."""
        reg = self.registry()
        for s in (slug_a, slug_b):
            if s not in reg:
                return f"no brain '{s}'"
        lines = [f"dialogue: {slug_a} <-> {slug_b}"]
        prompts = [
            (slug_a, f"the most useful idea from {reg[slug_b]['topic']} is"),
            (slug_b, f"the most useful idea from {reg[slug_a]['topic']} is"),
            (slug_a, f"what {reg[slug_b]['topic']} and my own field share is"),
        ][: max(turns * 2, 2)]
        for who, p in prompts[:turns * 2]:
            ans = self.answer(who, p, max_new_tokens=28)
            body = ans.split("] ", 1)[-1]
            lines.append(f"  {who}: {body[:160]}")
        return "\n".join(lines)

    # -- answer with a learned brain ---------------------------------------
    def answer(self, slug: str, question: str, max_new_tokens: int = 48) -> str:
        reg = self.registry()
        if slug not in reg:
            return f"no registered brain '{slug}' — honest answer: not learned yet"
        d = reg[slug]["dir"]
        tok_path = os.path.join(d, "tokenizer.json")
        if os.path.exists(tok_path):
            tok = WordTokenizer.load(tok_path)   # classmethod: returns a fitted tokenizer
        else:
            tok = WordTokenizer(lowercase=True, min_freq=2, max_vocab=8000)
            tok.fit([question])
        model = qai.load_model(os.path.join(d, "brain.qmodel"))
        out = model.technique.generate(question, max_new_tokens=max_new_tokens,
                                       tokenizer=tok, temperature=0.7, top_k=40)
        if out.lower().startswith(question.lower()):
            out = out[len(question):].strip()
        return (f"[from the dedicated '{slug}' brain — trained on real "
                f"internet sources, quiz-gated] {out}")

    def answer_multiple_choice(self, slug: str, question: str,
                               options: list, control_model=None) -> dict:
        """Knowledge exam the right size for a tiny brain: score every
        candidate completion by NLL and rank. Genuine knowledge shows up
        as the learned fact ranking first, ahead of distractors.

        Sharp edge handled honestly: an option outside the brain's
        vocabulary collapses to <unk>, which a tiny LM finds cheap to
        emit — so OOV options are EXCLUDED from ranking and disclosed,
        never allowed to win by being unknown. When control_model is
        given, each option also reports the brain-vs-control NLL delta
        (negative = the brain learned this option specifically)."""
        reg = self.registry()
        if slug not in reg:
            return {"ok": False, "why": f"no registered brain '{slug}'"}
        d = reg[slug]["dir"]
        tok_path = os.path.join(d, "tokenizer.json")
        if os.path.exists(tok_path):
            tok = WordTokenizer.load(tok_path)
        else:
            tok = WordTokenizer(lowercase=True, min_freq=2, max_vocab=8000)
            tok.fit([question])
        model = qai.load_model(os.path.join(d, "brain.qmodel"))
        unk_id = tok.token_to_id_get(tok.unk_token) if hasattr(
            tok, "unk_token") else None
        scored, excluded = [], []
        for opt in options:
            ids = tok.encode(" " + opt)
            if not ids or (unk_id is not None
                           and all(int(t) == int(unk_id) for t in ids)):
                excluded.append({"option": opt,
                                 "why": "out-of-vocabulary — collapses to "
                                        "<unk>, excluded from ranking"})
                continue
            row = {"option": opt,
                   "nll": round(float(_target_nll(model, tok, question, opt)), 3)}
            if control_model is not None:
                cnll = float(_target_nll(control_model, tok, question, opt))
                row["control_nll"] = round(cnll, 3)
                row["delta"] = round(row["nll"] - cnll, 3)  # negative = learned
            scored.append(row)
        scored.sort(key=lambda x: x["nll"])
        return {"ok": True, "question": question, "ranked": scored,
                "excluded_oov": excluded,
                "best": scored[0]["option"] if scored else None}


def fetch_book(gutenberg_id: int) -> dict:
    """Fetch a REAL BOOK from Project Gutenberg (plain text, reachable
    from this sandbox). Strips the Gutenberg license header/footer."""
    import requests
    url = f"https://www.gutenberg.org/files/{gutenberg_id}/{gutenberg_id}-0.txt"
    r = requests.get(url, headers={"User-Agent": UA}, timeout=60)
    if r.status_code != 200:
        url = f"https://www.gutenberg.org/cache/epub/{gutenberg_id}/pg{gutenberg_id}.txt"
        r = requests.get(url, headers={"User-Agent": UA}, timeout=60)
    r.raise_for_status()
    text = r.text
    # strip the Gutenberg boilerplate *** START/END *** markers
    m = re.search(r"\*\*\*\s*START OF[\s\S]*?\*\*\*\n", text)
    if m:
        text = text[m.end():]
    m = re.search(r"\n\*\*\*\s*END OF", text)
    if m:
        text = text[:m.start()]
    return {"url": url, "title": f"gutenberg-{gutenberg_id}", "http": 200,
            "bytes": len(r.content), "chars": len(text), "text": text}


def ingest_pdf(path: str) -> dict:
    """Read a PDF from disk via the pdftotext binary — books, papers,
    reports: all fair learning material. Newlines are preserved so the
    sentence splitter can treat paragraph breaks as boundaries."""
    import subprocess
    out = subprocess.run(["pdftotext", "-q", path, "-"],
                         capture_output=True, text=True, timeout=120)
    if out.returncode != 0:
        raise RuntimeError(f"pdftotext failed: {out.stderr[:120]}")
    text = re.sub(r"[ \t]+", " ", out.stdout)
    return {"url": f"file:{path}", "title": os.path.basename(path),
            "http": 200, "bytes": os.path.getsize(path),
            "chars": len(text), "text": text}


SHELF_RULES = [
    ("technology", r"ink|display|screen|chip|battery|robot|electronic|"
                   r"computer|network|engine|software|device|led|sensor"),
    ("science", r"chemistry|biology|physics|cell|gene|atom|orbit|enzyme|"
                r"quantum|thermo|optics|astronomy|medicine|immune"),
    ("business", r"market|econom|finance|stock|company|startup|trade|"
                 r"supply|revenue|inflation"),
    ("culture", r"novel|history|art|music|philosophy|language|literature|"
                r"poem|empire|war"),
    ("mathematics", r"math|algebra|geometry|calculus|number|prime|"
                    r"probability|statistics"),
]


def categorize(topic: str) -> str:
    """Auto-shelve a topic so the brain store stays organized."""
    t = topic.lower()
    for shelf, pat in SHELF_RULES:
        if re.search(pat, t):
            return shelf
    return "general"


def _cross_verify(sents_by_source: list, target_sentence: str,
                  n_gram: int = 6, fuzzy: bool = True) -> bool:
    """A fact is CROSS-VERIFIED when its content appears in >=2 distinct
    sources (shared 6-gram overlap = the same statement seen twice).
    Wrong-single-source training is exactly what this defends against.

    BUG-034 (2026-12-23): exact 6-gram substring matching had a recall
    problem — two sources stating the SAME fact in different wording
    ("Use TLS 1.3 for all transport." vs "Deploy TLS 1.3 on every
    connection.") share no 6-gram and scored as uncorroborated, which
    pinned every brain's cross_verified_rate at 0.0. Tier 2 (fuzzy)
    fixes recall while staying strict: a source corroborates a fact
    when >=4 of the fact's stemmed content words appear in it AND that
    covers >=50% of the fact's content vocabulary. Boilerplate and
    unrelated text still fail (stopwords never count toward the match)."""
    words = re.findall(r"[a-z0-9]+", target_sentence.lower())
    if len(words) < n_gram:
        return False

    def _grams(seq, n):
        return [tuple(seq[i:i + n]) for i in range(len(seq) - n + 1)]

    grams = _grams(words, n_gram)[:40]
    hits = 0
    for src_sents in sents_by_source:
        blob = " ".join(src_sents).lower()
        if any(" ".join(g) in blob for g in grams):
            hits += 1
    if hits >= 2:
        return True
    if not fuzzy:
        return False

    # Tier 2: fuzzy corroboration (sentence-level, order-free).
    # Content words = non-stopword tokens, lightly stemmed (plural/
    # singular folded: connections->connection, services->service) so
    # re-worded facts still meet. A source corroborates the fact when
    # >=4 of the fact's content words appear there AND that is >=50% of
    # the fact's content vocabulary. Stopwords never count, so shared
    # boilerplate ("in order to complete the process ...") cannot fake
    # a match; and >=2 distinct sources must agree.
    _STOP = {
        "the", "a", "an", "of", "to", "in", "on", "for", "and", "or",
        "is", "are", "be", "that", "this", "it", "with", "as", "at",
        "by", "from", "should", "can", "may", "must", "will", "not",
        "do", "does", "when", "if", "you", "your", "we", "they",
        "always", "every", "all", "one", "two", "first", "use",
    }

    def _stem(w: str) -> str:
        if len(w) > 3 and w.endswith("s") and not w.endswith("ss"):
            return w[:-1]
        return w

    def _content(tokens):
        return {_stem(t) for t in tokens if t not in _STOP}

    t_content = _content(words)
    if not t_content:
        return False
    hits = 0
    for src_sents in sents_by_source:
        src_content = _content(re.findall(
            r"[a-z0-9]+", " ".join(src_sents).lower()))
        matched = t_content & src_content
        if len(matched) >= 4 and len(matched) / len(t_content) >= 0.5:
            hits += 1
    return hits >= 2


def requests_get(url: str) -> str:
    import requests
    return requests.get(url, headers={"User-Agent": UA}, timeout=25).text


if __name__ == "__main__":
    lb = LearnBrain()
    reg = lb.registry()
    print("registered brains:", json.dumps(reg, indent=1) if reg else "(none)")
