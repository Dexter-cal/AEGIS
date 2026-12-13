#!/usr/bin/env python3
"""
QAI Wine-Quality Model — end-to-end build, train, explain, bundle.

Built with Dexter-cal's Quantum-Frame-work (QAI v1.8.20), following the
framework's own docs:
  - docs/guides/DATA.md      -> load + clean + stratified split
  - docs/guides/TRAINING.md  -> four beats: build -> train -> predict -> persist
                                 + Auto-ML (compare_techniques / auto_train)
  - docs/guides/EVALUATION.md-> metrics, confusion matrix, explainability
  - qai/bundle               -> signed .qmodel bundle (HMAC-SHA256)

Data: UCI Wine Quality (red), downloaded from the internet:
  https://archive.ics.uci.edu/ml/machine-learning-databases/wine-quality/winequality-red.csv

Task: binary classification — quality >= 6 is a "good" vintage (1), else 0.
"""

import json
import os
import sys
import zipfile

import numpy as np
import pandas as pd

# ---- make the cloned framework importable ------------------------------------
FRAMEWORK_DIR = "/home/z/my-project/qai-framework"
if FRAMEWORK_DIR not in sys.path:
    sys.path.insert(0, FRAMEWORK_DIR)

import qai  # single import — the whole framework lives under qai.*

DOWNLOAD_DIR = "/home/z/my-project/download"
RAW_CSV = os.path.join(DOWNLOAD_DIR, "winequality-red.csv")       # as downloaded from UCI
DATA_CSV = os.path.join(DOWNLOAD_DIR, "wine_data.csv")            # comma-separated, qai-ready
BUNDLE_PATH = os.path.join(DOWNLOAD_DIR, "wine_quality_model.qmodel")
REPORT_PATH = os.path.join(DOWNLOAD_DIR, "wine_training_report.json")

# Demo signing key for the HMAC-SHA256 bundle signature.
# NOTE: replace with your own secret for anything real.
SIGN_KEY = "dexter-qai-wine-2026"

TARGET = "good"
FEATURES = [
    "fixed acidity", "volatile acidity", "citric acid", "residual sugar",
    "chlorides", "free sulfur dioxide", "total sulfur dioxide", "density",
    "pH", "sulphates", "alcohol",
]

report = {"framework": f"QAI {qai.__version__}", "dataset": "UCI Wine Quality (red)"}


def banner(step: str) -> None:
    print(f"\n{'=' * 70}\n STEP {step}\n{'=' * 70}")


# ==============================================================================
# STEP 1 — Data: the CSV from the internet is semicolon-separated with quoted
# headers; convert it to a plain comma CSV so qai.Dataset.from_csv can read it.
# ==============================================================================
banner("1 · PREPARE DATA FROM THE INTERNET")
raw = pd.read_csv(RAW_CSV, sep=";")
print(f"[data] downloaded rows: {len(raw)}, columns: {len(raw.columns)}")
raw.to_csv(DATA_CSV, index=False)
print(f"[data] wrote qai-ready CSV -> {DATA_CSV}")
report["rows_raw"] = int(len(raw))

# ==============================================================================
# STEP 2 — Load with the framework (docs/guides/DATA.md §1)
# ==============================================================================
banner("2 · LOAD VIA qai.Dataset")
ds = qai.Dataset.from_csv(DATA_CSV, target_column="quality")
info = ds.info()
print(f"[qai.Dataset] rows={info['row_count']} cols={len(info['columns'])}")
print(f"[qai.Dataset] null values: {sum(info['null_counts'].values())}, "
      f"duplicate rows: {info['duplicate_rows']}")
print(f"[qai.Dataset] quality distribution: {ds.value_counts('quality')}")
report["duplicates_removed"] = info["duplicate_rows"]

# ==============================================================================
# STEP 3 — Clean (docs/guides/DATA.md §2)
# ==============================================================================
banner("3 · CLEAN")
ds.remove_duplicates()
ds.handle_missing(strategy="mean")
print(f"[clean] rows after cleaning: {ds.row_count()}")

# Task framing: quality >= 6 -> "good" (1), else 0.
ds.df[TARGET] = (ds.df["quality"] >= 6).astype(int)
ds = qai.Dataset(ds.df[FEATURES + [TARGET]], target_column=TARGET)
counts = ds.value_counts(TARGET)
print(f"[task] binary target '{TARGET}': {counts} "
      f"(0 = quality<6, 1 = quality>=6)")
report["rows_clean"] = ds.row_count()
report["class_balance"] = {str(k): int(v) for k, v in counts.items()}

# ==============================================================================
# STEP 4 — Stratified split (Section 111: stratified, avoiding a common mistake)
# ==============================================================================
banner("4 · STRATIFIED TRAIN/TEST SPLIT")
train_ds, test_ds = ds.split(train=0.8, stratify_by=TARGET, seed=42)
X_train, y_train = train_ds.to_arrays()
X_test, y_test = test_ds.to_arrays()
y_train = np.asarray(y_train, dtype=int)
y_test = np.asarray(y_test, dtype=int)
print(f"[split] train={len(X_train)}  test={len(X_test)}  features={X_train.shape[1]}")
report["n_train"] = int(len(X_train))
report["n_test"] = int(len(X_test))
report["features"] = FEATURES

# ==============================================================================
# STEP 5 — Auto-ML: model selection (docs/guides/TRAINING.md §4)
# ==============================================================================
banner("5 · MODEL SELECTION (compare_techniques + suggest_technique)")
suggestions = qai.suggest_technique(
    n_samples=len(X_train), n_features=X_train.shape[1],
    task="classification", n_classes=2,
)
print("[suggest_technique] recommended for this data shape:")
for s in suggestions[:4]:
    print(f"   - {s}")

CANDIDATES = ["random_forest", "gradient_boosting", "svm", "knn",
              "decision_tree", "naive_bayes", "classifier"]
results = qai.compare_techniques(X_train, y_train, techniques=CANDIDATES,
                                 task="classification", verbose=False)
print("\n[compare_techniques] leaderboard (on the training split):")
leaderboard = []
for r in sorted(results, key=lambda r: getattr(r, "accuracy", 0), reverse=True):
    print(f"   {r.technique:20s} accuracy={r.accuracy:.4f}")
    leaderboard.append({"technique": r.technique, "accuracy": float(r.accuracy)})
winner = leaderboard[0]["technique"]
report["leaderboard"] = leaderboard
print(f"   --> top of leaderboard: {winner}")

# --- deterministic finalist pick: cross-validate the top-2 (seeded) -----------
finalists = [entry["technique"] for entry in leaderboard[:2]]
if winner not in finalists:
    finalists = [winner] + finalists[:1]
print(f"\n[cv shootout] {finalists} — 5-fold CV on training data (seeded):")
cv_scores = {}
for tech in finalists:
    cv = qai.cross_validate(lambda t=tech: qai.build(technique=t),
                            X_train, y_train, k=5, verbose=False)
    cv_scores[tech] = (cv["mean_accuracy"], cv["std_accuracy"])
    print(f"   {tech:20s} mean={cv['mean_accuracy']:.4f} ± {cv['std_accuracy']:.4f}")
winner = max(cv_scores, key=lambda t: cv_scores[t][0])
report["cv_finalists"] = {t: {"mean": m, "std": s} for t, (m, s) in cv_scores.items()}
report["winner"] = winner
print(f"   --> final winner by CV: {winner}")

# Cross-check with one-call Auto-ML
try:
    auto = qai.auto_train(X_train, y_train, task="classification",
                          time_budget_s=60, verbose=False)
    print(f"[auto_train] {auto.summary()}")
    report["auto_train_summary"] = auto.summary()
except Exception as exc:  # keep going — compare_techniques already picked one
    print(f"[auto_train] skipped: {exc}")

# ==============================================================================
# STEP 6 — Final training: build -> train (docs/guides/TRAINING.md §1, four beats)
# ==============================================================================
banner("6 · TRAIN FINAL MODEL")
model = qai.build(technique=winner)
model.train(X_train, y_train)
print(f"[train] technique={winner} trained on {len(X_train)} samples")
report["cv_5fold_final"] = {"mean": cv_scores[winner][0], "std": cv_scores[winner][1]}

# ==============================================================================
# STEP 7 — Evaluate on the held-out test set (docs/guides/EVALUATION.md)
# ==============================================================================
banner("7 · EVALUATE ON HELD-OUT TEST SET")
scores = model.evaluate(X_test, y_test, metrics=["accuracy"])
test_acc = scores["accuracy"]
print(f"[evaluate] test accuracy = {test_acc:.4f} ({scores['n_samples']} samples)")

# Per-sample predictions -> confusion matrix -> precision / recall / F1
preds = np.array([model.predict(row) for row in X_test], dtype=int)
cm = np.asarray(qai.confusion_matrix(y_test, preds))
tn, fp, fn, tp = cm[0, 0], cm[0, 1], cm[1, 0], cm[1, 1]
precision = tp / (tp + fp) if (tp + fp) else 0.0
recall = tp / (tp + fn) if (tp + fn) else 0.0
f1 = 2 * precision * recall / (precision + recall) if (precision + recall) else 0.0
print(f"[confusion] TP={tp} FP={fp} FN={fn} TN={tn}")
print(f"[metrics]  precision={precision:.4f}  recall={recall:.4f}  f1={f1:.4f}")
report["test_accuracy"] = float(test_acc)
report["confusion"] = {"tp": int(tp), "fp": int(fp), "fn": int(fn), "tn": int(tn)}
report["precision"] = float(precision)
report["recall"] = float(recall)
report["f1"] = float(f1)

# ==============================================================================
# STEP 8 — Explainability (docs/guides/EVALUATION.md)
# ==============================================================================
banner("8 · EXPLAIN THE MODEL")
sample_idx = int(np.where(preds != y_test)[0][0]) if (preds != y_test).any() else 0
exp = model.explain(X_test[sample_idx])
print(f"[explain] prediction={exp.get('prediction')}  "
      f"confidence={exp.get('confidence')}  true={y_test[sample_idx]}")

fi = qai.feature_importance(model)
def _map_names(d):
    out = {}
    for k, v in d.items():
        key = str(k)
        # keys come back as "x0", "feature_10", or already-named
        if key.startswith("feature_") and key.split("_")[1].isdigit():
            key = FEATURES[int(key.split("_")[1])]
        elif key.startswith("x") and key[1:].isdigit():
            key = FEATURES[int(key[1:])]
        out[key] = float(v)
    return dict(sorted(out.items(), key=lambda kv: -abs(kv[1])))
fi_named = _map_names(fi)
print("[feature_importance] top drivers:")
for k, v in list(fi_named.items())[:5]:
    print(f"   {k:22s} {v:+.4f}")
report["feature_importance"] = fi_named

try:
    pi = _map_names(qai.permutation_importance(model, X_test, y_test, n_repeats=5))
    print("[permutation_importance] top 3:")
    for k, v in list(pi.items())[:3]:
        print(f"   {k:22s} {v:+.4f}")
    report["permutation_importance"] = pi
except Exception as exc:
    print(f"[permutation_importance] skipped: {exc}")

# Model health
try:
    hc = qai.health_check(model, X_test, y_test)
    print(f"[health_check] overall_status={hc.get('overall_status')}")
    report["health_check"] = str(hc.get("overall_status"))
except Exception as exc:
    print(f"[health_check] skipped: {exc}")

# ==============================================================================
# STEP 9 — Bundle: signed .qmodel with shipped @qai.logic (qai/bundle)
# ==============================================================================
banner("9 · BUNDLE AS SIGNED .qmodel")


@qai.logic(name="wine_verdict")
def wine_verdict(good_probability: float) -> str:
    """Human verdict from P(good). Ships INSIDE the .qmodel bundle."""
    if good_probability >= 0.70:
        return "premium vintage"
    if good_probability >= 0.50:
        return "good vintage"
    return "everyday wine"


qai.save_bundle(
    model,
    BUNDLE_PATH,
    logic_fns=[wine_verdict],
    sign_key=SIGN_KEY,
    description=("Binary wine-quality classifier (quality>=6 = good). UCI red wine, "
                 f"{ds.row_count()} samples, 11 physicochemical features. "
                 f"Technique: {winner} (Auto-ML winner). Test accuracy "
                 f"{test_acc:.4f}. Built with QAI {qai.__version__}."),
    author="Dexter-cal",
)
size_kb = os.path.getsize(BUNDLE_PATH) / 1024
print(f"[bundle] wrote {BUNDLE_PATH} ({size_kb:.1f} KB)")

info = qai.inspect_bundle(BUNDLE_PATH)
print(f"[inspect] technique={info['manifest'].get('technique')}  "
      f"contents={info.get('contents')}")
report["bundle_contents"] = info.get("contents")

valid = qai.verify_bundle(BUNDLE_PATH, sign_key=SIGN_KEY)
print(f"[verify] signature valid with correct key: {valid}")
report["signature_valid"] = bool(valid)

wrong_key_ok = qai.verify_bundle(BUNDLE_PATH, sign_key="wrong-key")
print(f"[verify] signature valid with wrong key: {wrong_key_ok} (should be False)")

# --- tamper test: flip one byte of weights.npy in a copy -----------------------
tampered = BUNDLE_PATH.replace(".qmodel", "_tampered.qmodel")
with zipfile.ZipFile(BUNDLE_PATH, "r") as zin:
    items = [(item, zin.read(item.filename)) for item in zin.infolist()]
with zipfile.ZipFile(tampered, "w", zipfile.ZIP_DEFLATED) as zout:
    for item, payload in items:
        if item.filename == "weights.npy":
            payload = bytearray(payload)
            payload[0] ^= 0xFF  # flip one byte
            payload = bytes(payload)
        zout.writestr(item, payload)
tamper_ok = qai.verify_bundle(tampered, sign_key=SIGN_KEY)
print(f"[verify] tampered copy valid: {tamper_ok} (should be False)")
report["tamper_detected"] = not bool(tamper_ok)

# ==============================================================================
# STEP 10 — Round-trip: load the bundle back and predict
# ==============================================================================
banner("10 · LOAD BUNDLE BACK AND PREDICT")
bundle = qai.load_bundle(BUNDLE_PATH, sign_key=SIGN_KEY)
loaded = bundle.model
print(f"[load] model type={type(loaded).__name__} "
      f"technique={getattr(loaded, 'technique_name', '?')}")

loaded_preds = np.array([loaded.predict(row) for row in X_test], dtype=int)
agreement = float((loaded_preds == preds).mean())
print(f"[round-trip] original vs loaded predictions agree on {agreement * 100:.1f}% "
      f"of test samples")

# show a few real predictions through the loaded model + shipped logic
print("\n[sample predictions] (loaded bundle, logic shipped inside):")
n_show = 5
rows = list(range(min(n_show, len(X_test))))
if (preds != y_test).any():
    rows[0] = sample_idx  # lead with an interesting (misclassified) one
for i in rows:
    p_good = loaded.predict_proba(X_test[i])[0][1]
    verdict = bundle.logic_fns["wine_verdict"](p_good)
    truth = "good" if y_test[i] == 1 else "not good"
    print(f"   P(good)={p_good:.3f} -> {verdict:15s} (true label: {truth})")
report["round_trip_agreement"] = agreement

# diff two bundles (v1 vs re-saved v2) — provenance tooling demo
temp_v2 = BUNDLE_PATH.replace(".qmodel", "_v2.qmodel")
try:
    qai.save_bundle(model, temp_v2, logic_fns=[wine_verdict], sign_key=SIGN_KEY,
                    description="identical re-save for diff demo")
    diff = qai.diff_bundles(BUNDLE_PATH, temp_v2)
    print(f"[diff_bundles v1 vs v2] weights_changed={diff.get('weights_changed')} "
          f"logic_changed={diff.get('logic_changed')}")
except Exception as exc:
    print(f"[diff_bundles] skipped: {exc}")
finally:
    if os.path.exists(temp_v2):
        os.remove(temp_v2)

os.remove(tampered)  # clean up the throwaway tampered copy

# ==============================================================================
# Save report
# ==============================================================================
with open(REPORT_PATH, "w") as f:
    json.dump(report, f, indent=2)
print(f"\n[report] wrote {REPORT_PATH}")
print(f"[done] winner={winner}  test_accuracy={test_acc:.4f}  f1={f1:.4f}")
