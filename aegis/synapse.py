#!/usr/bin/env python3
"""
AEGIS Synapse — the cross-domain idea mixer.

The user's requirement: topics should MIX. The agent should notice that
chemistry and biology share real knowledge (enzyme <-> catalyst), that
physics and economics both have equilibrium, that software's firewalls
and biology's immune systems are the same idea wearing different clothes —
and then use those bridges to come up with its OWN scenarios and ideas.

How it works (proof-gated, no word salad):
  1. Concept packs per domain (synapse_data/concepts.jsonl, textbook
     definitions written as evidence sentences).
  2. An abstract-role lexicon (speeds_up, balance_restore, store,
     transport, signal, key_lock, gradient_driven, defense, ...). A role
     only counts if its keywords literally appear in BOTH definitions —
     that is the proof the bridge is real, not vibes.
  3. QAI's TFIDFEmbedder scores definition similarity as a secondary
     signal (framework reuse, nothing hand-rolled).
  4. Bridges are ranked; hypotheses are generated from role-specific
     scenario templates. Every hypothesis carries its evidence quotes and
     an honest status line: "analogy hypothesis — untested".

Original AEGIS feature (not from any paper) — but built on QAI parts.
"""
from __future__ import annotations

import json
import os
import random
import re
import sys
import time
from itertools import combinations

QAI_DIR = "/home/z/my-project/qai-framework"
AEGIS_DIR = "/home/z/my-project/aegis"
if QAI_DIR not in sys.path:
    sys.path.insert(0, QAI_DIR)

from qai.memory import TFIDFEmbedder

DATA_PATH = os.path.join(AEGIS_DIR, "synapse_data", "concepts.jsonl")
BRIDGE_LOG = os.path.join(AEGIS_DIR, "artifacts", "synapse_bridges.jsonl")
SIM_ONLY_MIN = 0.35        # weak-bridge floor (no shared role, similarity only)

# --------------------------------------------------------------------------
# the role lexicon: an abstract role fires only if its pattern is IN the
# definition text of both concepts (that is the evidence gate)
# --------------------------------------------------------------------------
ROLES = {
    "speeds_up":       r"speeds up|speeds|accelerat|catalyz|faster|throttling down|lowering the activation",
    "slows_or_blocks": r"slows|blocks|prevents|inhibitor|barrier|resists change|resists motion|opposes|jamming",
    "balance_restore": r"balance|equilibrium|restores?|homeostasis|set point|corrects|oppose the change|steady state",
    "feedback_loop":   r"feedback|its own|self-|amplif|boom-bust|multiplier|chain reaction|autocatalysis",
    "store":           r"stores?|store of|holding|reserve|pools|stockpile|saved|saving",
    "transport":       r"transport|flows?|carries|carried|passes|transfer|spread|spreading|distributed",
    "signal":          r"signal|messages?|tells|inform|price signal|fingerprint|code both sides",
    "key_lock":        r"like a key|key in a lock|key fitting|key to its lock|binds? a specific|active site|lock to its key",
    "gradient_driven": r"gradient|potential difference|difference in concentration|difference across|from high to low|hot to cold",
    "defense":         r"defense|protect|immune|guards?|against impostors|against betrayal|hostile|pathogens",
}

TEMPLATES = {
    "speeds_up": ("What would a catalyst-equivalent for {b} be — something that "
                  "speeds {b} without being consumed? Design it, then verify it "
                  "is not depleted after use, the way a chemistry catalyst is not."),
    "slows_or_blocks": ("Deliberately block {b} the way an inhibitor blocks a "
                        "reaction. Predict what accumulates upstream of the "
                        "block and what starves downstream; then check the "
                        "prediction against the real system."),
    "balance_restore": ("Perturb {b} away from its balance point on purpose and "
                        "predict the correction path. Does it overshoot like a "
                        "buffer absorbing acid, or damp smoothly like friction? "
                        "State the prediction first, then test it."),
    "feedback_loop": ("Find the loop: does {b}'s output feed its own input? If "
                      "yes, predict the runaway growth or collapse BEFORE it "
                      "happens — the way autocatalysis or a boom-bust cycle "
                      "predicts its own explosion."),
    "store": ("Measure {b}'s storage capacity and refill rate. Predict failure "
              "when withdrawal outpaces deposit, exactly as a capacitor or a "
              "battery fails when drained faster than it recharges."),
    "transport": ("Map {b}'s flow from high potential to low. Add a pump or "
                  "valve equivalent and predict the new steady state — the way "
                  "diffusion reverses when a membrane pump pushes back."),
    "signal": ("Trace {b}'s signal from source to receiver. Predict what noise, "
               "delay or jamming does to the message, the way a hormone signal "
               "degrades when its receptor is blocked."),
    "key_lock": ("List everything that can bind {b} specifically. Then design a "
                 "false key that jams it without permanent damage — the "
                 "mechanism inhibitor drugs use on enzyme active sites."),
    "gradient_driven": ("Find {b}'s gradient (what is high, what is low?). "
                        "Reverse it artificially and predict whether the system "
                        "pumps against the reversal or simply stops — the way "
                        "the sodium-potassium pump spends energy against its "
                        "gradient."),
    "defense": ("Stress {b}'s defense with a novel attack it has never seen. "
                "Predict whether it adapts (immune-memory style) or fails like "
                "a static firewall facing a new packet shape."),
    "chain_amplify": ("Check whether {b} can self-amplify once past a "
                      "threshold. Estimate the critical point and the damage "
                      "if it runs uncontrolled — the physics of critical mass "
                      "applies to any chain reaction."),
}


def _load_concepts(path: str = DATA_PATH) -> list:
    out = []
    with open(path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            d = json.loads(line)
            out.append({"domain": d["domain"], "concept": d["concept"],
                        "def": d["def"]})
    return out


def _roles_fired(text: str) -> set:
    t = text.lower()
    return {role for role, pat in ROLES.items() if re.search(pat, t)}


class Synapse:
    """Finds evidence-backed bridges between domains and generates the
    agent's own hybrid scenarios from them."""

    def __init__(self, concepts_path: str = DATA_PATH):
        self.concepts = _load_concepts(concepts_path)
        self.domains = sorted({c["domain"] for c in self.concepts})
        self._embed = TFIDFEmbedder(dim=256)
        self._vecs = [self._embed.embed(c["def"]) for c in self.concepts]
        for c, v in zip(self.concepts, self._vecs):
            c["roles"] = _roles_fired(c["def"])
        self._bridges = None

    # ------------------------------------------------------------ bridges
    def find_bridges(self, top_k: int = 40,
                     allow_sim_only: bool = False) -> list:
        """Every concept pair from different domains that shares a role,
        with the role evidence and the definition-similarity score.

        allow_sim_only adds WEAK bridges: pairs with no shared role but
        definition similarity >= SIM_ONLY_MIN. They are labeled
        "sim-only" and ranked below every role-proven bridge — visible,
        but never dressed up as proven."""
        if self._bridges is not None:
            return self._bridges[:top_k]
        cos = self._cosine_matrix()
        out = []
        for i, j in combinations(range(len(self.concepts)), 2):
            a, b = self.concepts[i], self.concepts[j]
            if a["domain"] == b["domain"]:
                continue
            shared = a["roles"] & b["roles"]
            if shared:
                out.append({
                    "role": sorted(shared)[0],
                    "roles": sorted(shared),
                    "a": {"domain": a["domain"], "concept": a["concept"],
                          "evidence": a["def"]},
                    "b": {"domain": b["domain"], "concept": b["concept"],
                          "evidence": b["def"]},
                    "sim": round(float(cos[i][j]), 3),
                })
            elif allow_sim_only and float(cos[i][j]) >= SIM_ONLY_MIN:
                out.append({
                    "role": "sim-only",
                    "roles": [],
                    "weak": True,
                    "a": {"domain": a["domain"], "concept": a["concept"],
                          "evidence": a["def"]},
                    "b": {"domain": b["domain"], "concept": b["concept"],
                          "evidence": b["def"]},
                    "sim": round(float(cos[i][j]), 3),
                })
        out.sort(key=lambda x: (x.get("weak", False),
                                -len(x["roles"]), -x["sim"],
                                x["role"], x["a"]["concept"]))
        self._bridges = out
        return out[:top_k]

    def _cosine_matrix(self):
        import numpy as np
        V = np.asarray(self._vecs, dtype=float)
        n = np.linalg.norm(V, axis=1, keepdims=True)
        n[n == 0] = 1.0
        V = V / n
        return V @ V.T

    def bridges_between(self, domain_a: str, domain_b: str,
                        top_k: int = 10) -> list:
        return [b for b in self.find_bridges(top_k=400)
                if {b["a"]["domain"], b["b"]["domain"]} == {domain_a, domain_b}
                ][:top_k]

    # -------------------------------------------------------- hypotheses
    def hypothesize(self, domain_a: str, domain_b: str, n: int = 3,
                    seed: int | None = None) -> list:
        """Generate the agent's OWN scenarios from proven bridges between
        two domains. Every hypothesis carries evidence + honest status."""
        bridges = self.bridges_between(domain_a, domain_b, top_k=25)
        if not bridges:
            return []
        rng = random.Random(seed)
        picked = rng.sample(bridges, min(n, len(bridges)))
        hyps = []
        for br in picked:
            a, b, role = br["a"], br["b"], br["role"]
            tmpl = TEMPLATES.get(role, TEMPLATES["balance_restore"])
            scenario = tmpl.format(b=b["concept"])
            hyps.append({
                "type": "cross_domain_hypothesis",
                "role": role,
                "weak": bool(br.get("weak")),
                "domains": [a["domain"], b["domain"]],
                "bridge": f"{a['concept']} ({a['domain']}) <-> "
                          f"{b['concept']} ({b['domain']})",
                "scenario": scenario,
                "question": f"What is the {a['domain']} equivalent of "
                            f"{b['concept']} — and the {b['domain']} "
                            f"equivalent of {a['concept']}?",
                "evidence": [a["evidence"], b["evidence"]],
                "similarity": br["sim"],
                "status": ("weak analogy hypothesis — untested "
                           "(similarity only, no shared role)")
                          if br.get("weak")
                          else "analogy hypothesis — untested",
                "generated": time.strftime("%Y-%m-%d %H:%M:%S"),
            })
        return hyps

    # ------------------------------------------------- hypothesis testing
    def test_hypothesis(self, hyp: dict, epochs: int = 60) -> dict:
        """Pre/post learning test for one bridge hypothesis.

        The claim under test: the shared abstract role is a REAL shared
        structure. Falsifiable prediction: a tiny model that STUDIED the
        role's neighborhood (other role-firing concepts from both
        domains, bridge pair excluded from study) should find the
        bridge's own two evidence sentences more predictable than an
        untrained control does. That is genuine transfer of structure,
        not memorization — the tested sentences were never trained on.

        Honest outcomes only:
          transfer confirmed  -> post NLL < pre NLL by >= 10%
          no transfer         -> gain < 10%; the hypothesis STAYS unproven
        """
        import numpy as np
        from learnbrain import _train_brain, _untrained_control
        from improver import perplexity
        from qai.tokenizers import WordTokenizer
        role = hyp.get("role")
        a_dom, b_dom = hyp.get("domains") or (None, None)
        if not a_dom or not b_dom:
            return {"ok": False, "why": "hypothesis has no domain pair"}
        probe_sents = list(hyp["evidence"])
        if role and role != "sim-only":
            study = [c["def"] for c in self.concepts
                     if c["domain"] in (a_dom, b_dom)
                     and c["def"] not in probe_sents
                     and role in c["roles"]]
        else:
            study = [c["def"] for c in self.concepts
                     if c["domain"] in (a_dom, b_dom)
                     and c["def"] not in probe_sents]
        if len(study) < 4:
            return {"ok": False, "why": f"only {len(study)} study sentences "
                    "in the role neighborhood — not testable, status stays "
                    "untested"}
        study = study[:40]
        n_hold = max(2, int(len(study) * 0.2))
        rng = np.random.RandomState(7)
        hold = [study[i] for i in rng.permutation(len(study))[:n_hold]]
        train = [s for s in study if s not in hold]
        tok = WordTokenizer(lowercase=True, min_freq=1, max_vocab=4000)
        tok.fit(train + probe_sents)
        hp = dict(d_model=128, n_layers=2, epochs=epochs)
        brain = _train_brain(train, hp, tok)
        control = _untrained_control(hp, tok, train)
        pre = perplexity(control, tok, probe_sents)
        post = perplexity(brain, tok, probe_sents)
        gain = round((pre - post) / max(pre, 1e-9), 3)
        confirmed = bool(post < pre and gain >= 0.10)
        result = {
            "pre_nll": round(pre, 2), "post_nll": round(post, 2),
            "gain": gain, "transfer_confirmed": confirmed,
            "study_sents": len(train), "held_out_probe": True,
        }
        hyp["tested"] = result
        hyp["status"] = (
            f"tested: {'transfer confirmed' if confirmed else 'no transfer'} "
            f"(pre {result['pre_nll']} -> post {result['post_nll']}, "
            f"gain {gain:.0%}); probe sentences never trained on"
        ) + (" — weak sim-only bridge" if hyp.get("weak") else "")
        with open(BRIDGE_LOG, "a", encoding="utf-8") as f:
            f.write(json.dumps({"type": "hypothesis_test", "bridge":
                                hyp["bridge"], "role": role, **result,
                                "ts": time.strftime(
                                    "%Y-%m-%d %H:%M:%S")},
                               ensure_ascii=False) + "\n")
        return {"ok": True, **result, "status": hyp["status"]}

    def imagine(self, n: int = 5, domains: list | None = None,
                seed: int | None = None, log: bool = True) -> list:
        """Self-directed idea generation: pick domain pairs (or any), mix,
        produce scenarios, and append them to the idea ledger."""
        rng = random.Random(seed)
        pairs = list(combinations(self.domains, 2))
        if domains:
            pairs = [p for p in pairs
                     if p[0] in domains or p[1] in domains]
        hyps = []
        for i in range(n):
            da, db = pairs[i % len(pairs)] if len(pairs) >= n else \
                rng.choice(pairs)
            got = self.hypothesize(da, db, n=1, seed=None if seed is None
                                   else seed + i)
            hyps.extend(got)
        if log and hyps:
            os.makedirs(os.path.dirname(BRIDGE_LOG), exist_ok=True)
            with open(BRIDGE_LOG, "a", encoding="utf-8") as f:
                for h in hyps:
                    f.write(json.dumps(h, ensure_ascii=False) + "\n")
        return hyps

    # ------------------------------------------------------------ answers
    def explain_bridge(self, domain_a: str, domain_b: str, top_k: int = 3) -> str:
        """Human-readable answer for 'what do X and Y have in common?'."""
        bridges = self.bridges_between(domain_a, domain_b, top_k=top_k)
        if not bridges:
            return (f"No evidence-backed bridge found between '{domain_a}' "
                    f"and '{domain_b}' in the concept packs. Honest answer: "
                    "nothing proven yet — I will not invent one.")
        lines = [f"Proven shared structure between {domain_a} and "
                 f"{domain_b} ({len(bridges)} strongest bridges):", ""]
        for br in bridges:
            lines.append(f"- {br['a']['concept']} <-> {br['b']['concept']} "
                         f"[role: {br['role']}, sim {br['sim']}]")
            lines.append(f"    {domain_a}: \"{br['a']['evidence']}\"")
            lines.append(f"    {domain_b}: \"{br['b']['evidence']}\"")
        lines.append("")
        lines.append("Both definitions carry the same abstract role — that "
                     "overlap IS the evidence. Status: observed in source "
                     "definitions; the hypotheses built on it are untested.")
        return "\n".join(lines)


# ------------------------------------------------------------------ cli
if __name__ == "__main__":
    s = Synapse()
    print(f"loaded {len(s.concepts)} concepts across {s.domains}")
    brs = s.find_bridges(top_k=8)
    print(f"\ntop {len(brs)} evidence-backed bridges:")
    for b in brs:
        print(f"  {b['a']['concept']}({b['a']['domain']}) <-> "
              f"{b['b']['concept']}({b['b']['domain']}) role={b['role']} "
              f"sim={b['sim']} roles={b['roles']}")
    print("\nsample hypothesis (chemistry x biology):")
    h = s.hypothesize("chemistry", "biology", n=2, seed=7)
    for x in h:
        print(f"  bridge: {x['bridge']}")
        print(f"  scenario: {x['scenario']}")
        print(f"  status: {x['status']}\n")
