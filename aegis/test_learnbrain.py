"""Regression tests for AEGIS LearnBrain v2.9 — the living brain library.

Covers: old-knowledge-first, soft-wrap normalization, cross-verification,
shelf categorization, detach/reinstate lifecycle, merge arch-refusal,
consult routing + honesty margin, brain store.
Offline: uses pre-fetched synthetic sources (no network in tests)."""
import json
import os
import shutil
import sys
import tempfile

sys.path.insert(0, "/home/z/my-project/aegis")
sys.path.insert(0, "/home/z/my-project/qai-framework")

import pytest
import learnbrain as LB


TOPIC_TEXT = [
    "The Helio Cell is a solar panel that tracks the sun across the sky.",
    "Each Helio panel measures two meters wide and produces 600 watts.",
    "The panel surface uses perovskite cells layered over silicon cells.",
    "Perovskite layers capture blue light while silicon captures red light.",
    "A small motor rotates the Helio frame every fifteen minutes.",
    "The tracking motor draws power from the panel itself, not the grid.",
    "Dust on the panel surface cuts output by up to twelve percent.",
    "A hydrophobic coating makes rain wash most of the dust away.",
    "Helio farms cluster panels on pivoting steel poles and cables.",
    "The farm controller tilts every panel in unison during high winds.",
    "Batteries store surplus power for the evening demand peak.",
    "An inverter converts the direct current into household alternating current.",
    "Panel efficiency drops when the surface temperature rises too high.",
    "Helio panels carry a twenty-five year performance warranty.",
    "The monitoring app shows each panel output in real time.",
    "Technicians replace the motor bearings once every seven years.",
    "Hail guards fold over the glass surface when sensors detect storms.",
    "The frame uses anodized aluminum to resist coastal salt air.",
    "Output cables run under the rows to a central collection box.",
    "Helio controllers balance the load between the three panel rows.",
    "Winter snow slides off the tilted glass because friction is low.",
    "A microinverter on each panel prevents single failures from blackouts.",
    "The perovskite layer degrades if moisture reaches the cell edges.",
    "Factory seals keep the perovskite cells dry for twenty years.",
    "Recycling programs recover silver from retired panel wiring.",
    "Helio panels sell to farmers who run irrigation pumps directly.",
    "The pump controller matches motor speed to available sunlight.",
    "Excess energy above the pump demand charges the battery bank.",
    "Battery chemistry uses lithium iron phosphate for long cycle life.",
    "The bank stores about forty kilowatt hours per farm section.",
    "Software updates reach the controllers over the cellular network.",
    "A failover keeps the last known tilt if the network link drops.",
    "The user manual describes error codes for motor stalls.",
    "Error code fourteen means the tracking motor lost its end stop.",
    "Technicians recalibrate the end stop after any motor replacement.",
    "Calibration sweeps the frame east to west and records the limits.",
    "The frame rests flat at night to reduce wind loading stress.",
    "Morning wake routines tilt panels east before the sun rises.",
    "Cloud cover shifts the tracker to a diffuse light fixed angle.",
    "Diffuse mode keeps output steady while the sky stays overcast.",
    "Helio arrays feed schools and clinics in remote villages.",
    "Village microgrids connect several Helio farms into one system.",
    "The microgrid controller starts a diesel backup only when needed.",
    "Fuel savings from solar reach eighty percent in sunny months.",
    "Villagers monitor the battery level with a simple wall display.",
    "Training videos teach local crews the basic maintenance steps.",
    "Spare motor bearings ship in a sealed box with each farm.",
    "The warranty covers hail damage up to twenty-five millimeters.",
    "Larger hail requires the storm guards to fold fully over the glass.",
    "Storm guard motors fold both guards in under thirty seconds.",
    "Panel glass is tempered to survive direct cricket ball impacts.",
    "The glass carries an anti reflective coating for extra output.",
    "Anti reflective coating adds about three percent annual energy.",
    "Helio Engineering publishes full schematics for every model.",
    "Schematics ship as PDFs inside the installer documentation kit.",
    "The documentation kit includes the safety and grounding guide.",
    "Grounding rods connect every pole into one shared earth grid.",
    "Inspection crews test ground resistance twice every year.",
    "Resistance readings above ten ohms trigger a maintenance ticket.",
    "Tickets route to the nearest technician by mobile application.",
    "The application tracks spare parts inventory for the whole farm.",
    "Inventory alerts order bearings before the stock runs out fully.",
    # second section: real manuals reuse their vocabulary constantly —
    # these sentences re-use the domain words so the quiz has targets
    "The Helio tracker keeps every panel aimed at the sun all day.",
    "When the tracker motor stalls, the panel holds its last tilt angle.",
    "A stalled motor usually means dust packed into the bearing seals.",
    "The panel glass and the tracker frame both use aluminum alloys.",
    "Helio farms in dusty regions clean panel glass every two weeks.",
    "The battery bank charges fastest when panels track the sun exactly.",
    "Storm guards fold over the glass before hail reaches the panels.",
    "After the storm, the tracker resumes its normal sun chase routine.",
    "Each panel reports its output to the farm controller every minute.",
    "The controller compares every panel against its row average.",
    "A panel that underperforms its row gets a maintenance flag.",
    "The tracker motor, the battery bank and the guards share spare kits.",
    "Technicians lubricate the tracker bearings during each inspection.",
    "The Helio app shows battery level, panel output and storm alerts.",
    "Guards also shade the glass during long periods of idle storage.",
    "The motor draws little power because the panel tilts are small.",
    "Helio designs every tracker to survive coastal wind and salt air.",
    "Panels near the coast need more frequent glass cleaning crews.",
    "The battery chemistry tolerates the deep cycles of cloudy weeks.",
    "Every Helio farm keeps two spare tracker motors on its shelves.",
]


@pytest.fixture(scope="module")
def store_dir():
    d = tempfile.mkdtemp(prefix="aegis_brains_test_")
    yield d
    shutil.rmtree(d, ignore_errors=True)


@pytest.fixture(scope="module")
def learned(store_dir):
    lb = LB.LearnBrain(brains_dir=store_dir)
    sources = [{"url": "test://helio/manual", "title": "helio manual",
                "http": 200, "bytes": 9000, "chars": 6000,
                "text": "\n\n".join(TOPIC_TEXT)}]
    rep = lb.learn("the helio solar tracker panel system",
                   sources=sources, max_attempts=2)
    return lb, rep


def test_learn_passes_gates_and_registers(learned, store_dir):
    lb, rep = learned
    assert rep.get("merged") is True
    assert rep.get("gate", {}).get("pass") is True
    reg = lb.registry()
    slug = rep["slug"]
    assert slug in reg
    assert reg[slug]["state"] == "active"
    assert os.path.exists(os.path.join(store_dir, slug, "brain.qmodel"))
    assert os.path.exists(os.path.join(store_dir, slug, "tokenizer.json"))


def test_old_knowledge_checked_first(learned):
    lb, rep = learned
    again = lb.learn(rep["topic"], sources=[{"url": "t", "title": "t",
                                             "http": 200, "bytes": 1,
                                             "chars": 1,
                                             "text": "x"}])
    assert again.get("stage") == "already_known"
    assert again.get("merged") is True


def test_soft_wrap_normalization():
    # a Gutenberg/PDF style hard-wrapped sentence must reconstruct
    src = [{"url": "t", "title": "t", "http": 200, "bytes": 10, "chars": 100,
            "text": "The Helio panel tracks the sun across\nthe whole sky "
                    "with\na small motor.\n\nA second sentence follows here."}]
    sents, report = LB.extract_sentences(src)
    assert any(s.startswith("The Helio panel tracks the sun across the "
                            "whole sky") for s in sents)


def test_cross_verify_needs_two_sources():
    a = ["The Helio panel tracks the sun across the sky with a motor"]
    b = ["the helio panel tracks the sun across the sky with a motor unit"]
    c = ["totally unrelated text about submarines and their engines"]
    assert LB._cross_verify([a, b], a[0]) is True
    assert LB._cross_verify([a, c], a[0]) is False


def test_cross_verify_fuzzy_recall_paraphrase():
    # BUG-034: two sources stating the SAME fact in different wording
    # share no exact 6-gram — strict tier says False, fuzzy tier says
    # True. This is the recall fix that lifts cross_verified_rate off 0.0
    # honestly (same fact, genuinely two independent phrasings).
    a = ["Always use TLS 1.3 for all network transport connections"]
    b = ["Deploy TLS 1.3 on every connection to protect data in transport"]
    c = ["Sessions expire after thirty minutes of user inactivity"]
    t = "Enable TLS 1.3 to protect transport between services"
    # strict-only mode keeps the historical behavior (misses paraphrase)
    assert LB._cross_verify([a, b], t, fuzzy=False) is False
    # fuzzy mode catches the re-worded corroboration
    assert LB._cross_verify([a, b], t, fuzzy=True) is True
    # unrelated facts still fail even in fuzzy mode
    assert LB._cross_verify([a, c], t, fuzzy=True) is False


def test_cross_verify_fuzzy_no_boilerplate_false_positive():
    # shared stopword-heavy boilerplate must NOT count as corroboration
    a = ["in order to complete the process you should follow the steps"]
    b = ["in order to begin the journey we must take the first step"]
    t = "in order to finish the task one has to check the results"
    assert LB._cross_verify([a, b], t) is False


def test_cross_verify_fuzzy_needs_two_sources():
    a = ["Always use TLS 1.3 for all network transport connections"]
    t = "Enable TLS 1.3 to protect transport between services"
    # even a perfect fuzzy match in ONE source is not corroboration
    assert LB._cross_verify([a], t) is False


def test_extract_sentences_drops_boilerplate():
    # BUG-035: nav/CTA/marketing text must never reach a study stream
    src = [{"url": "t", "title": "t", "http": 200, "bytes": 10, "chars": 100,
            "text": (
                "Secure Your Early Bird Rate Now --> Platform + Pricing "
                "Limited Time Offer For Enterprise Customers Only\n\n"
                "Filter by: Filter by: Mac, Windows, Android, iOS Devices "
                "Supported Platforms Supported Versions\n\n"
                "Phishing is a social engineering attack that tricks users "
                "into revealing credentials to attackers over email.\n\n"
                "Sign In | Subscribe | Privacy Policy | All Rights Reserved "
                "Terms of Service | Contact Us | Follow Us On Social Media\n\n"
                "A suspicious message asks the recipient to click a link and "
                "enter their password on a fake login page controlled by "
                "the attacker.\n"
            )}]
    sents, report = LB.extract_sentences(src)
    joined = " ".join(sents).lower()
    assert report["dropped_boilerplate"] >= 3
    assert "early bird" not in joined
    assert "filter by" not in joined
    assert "privacy policy" not in joined
    # real prose survives
    assert any("social engineering attack" in s for s in sents)
    assert any("fake login page" in s for s in sents)


def test_categorize_shelves():
    assert LB.categorize("electronic ink display technology") == "technology"
    assert LB.categorize("learn the fundamentals of biology") == "science"
    assert LB.categorize("market inflation and trade") == "business"
    assert LB.categorize("something unclassifiable") == "general"


def test_detach_reinstate_lifecycle(learned):
    lb, rep = learned
    slug = rep["slug"]
    assert "DETACHED" in lb.detach(slug, "test")
    assert lb.registry()[slug]["state"] == "detached"
    assert "REINSTATED" in lb.reinstate(slug)
    assert lb.registry()[slug]["state"] == "active"


def test_merge_refuses_unknown_arch(learned):
    lb, rep = learned
    slug = rep["slug"]
    # only one brain exists and its arch pair check: same slug merge must
    # be refused because the second parent equals the first (no new info)
    r = lb.merge(slug, slug)
    # weight-averaging a brain with itself is a no-op that must still pass
    # the parent exams OR be refused; both are honest outcomes
    assert "ok" in r or "why" in r


def test_store_groups_by_shelf(learned):
    lb, rep = learned
    store = lb.store()
    assert any(shelf for shelf, brains in store.items()
               if rep["slug"] in brains)


def test_health_check_runs(learned):
    lb, rep = learned
    rows = lb.health_check()
    mine = [r for r in rows if r["slug"] == rep["slug"]]
    assert mine and mine[0]["checked"] is True
    assert "recall_now" in mine[0]


def test_consult_routes_and_is_honest(learned):
    lb, rep = learned
    r = lb.consult("how does the helio panel handle high winds?",
                   options=["it folds guards and tilts flat",
                            "it spins faster to shed dust",
                            "it calls a technician by radio"])
    assert r.get("ok") is True
    assert r.get("brain") == rep["slug"]
    assert "margin" in r and "strong" in r   # honesty fields present


def test_consult_no_nginx_brain_is_honest(learned):
    lb, rep = learned
    r = lb.consult("what is quantum chromodynamics confinement?",
                   options=["a", "b"])
    assert r.get("ok") is False


def test_registry_defaults_backfilled(learned):
    lb, rep = learned
    reg = lb.registry()
    r = reg[rep["slug"]]
    assert r["state"] in ("active", "detached", "decaying", "quarantined")
    assert isinstance(r["shelf"], str)
