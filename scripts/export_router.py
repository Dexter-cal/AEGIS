#!/usr/bin/env python3
"""Export the fitted TF-IDF + LogisticRegression router to a JSON artifact
so the cloud brain (no sklearn/scipy) can run it with numpy only."""
import base64
import json
import os
import sys

import numpy as np

sys.path.insert(0, "/home/z/my-project/qai-framework")
sys.path.insert(0, "/home/z/my-project/aegis")

AEGIS = "/home/z/my-project/aegis"
data_path = os.path.join(AEGIS, "corpus", "router_data_v3.jsonl")
texts, labels = [], []
for line in open(data_path, encoding="utf-8"):
    rec = json.loads(line)
    texts.append(rec["text"])
    labels.append(rec["label"])

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline

pipe = make_pipeline(
    TfidfVectorizer(ngram_range=(1, 2), min_df=2, sublinear_tf=True,
                    max_features=20000),
    LogisticRegression(max_iter=300, C=8.0, random_state=42),
)
pipe.fit(texts, labels)
acc = pipe.score(texts, labels)
print(f"router train acc: {acc:.4f}")

vec = pipe.named_steps["tfidfvectorizer"]
clf = pipe.named_steps["logisticregression"]
vocab = {str(k): int(v) for k, v in vec.vocabulary_.items()}   # gram -> idx
idf = vec.idf_.astype(np.float32)
W = clf.coef_.astype(np.float32)             # (n_classes, n_features)
b = clf.intercept_.astype(np.float32)
classes = [str(c) for c in clf.classes_]

def b64(a):
    return base64.b64encode(a.tobytes()).decode()

out = {
    "format": "aegis-router-npz-v1",
    "params": {"ngram_range": [1, 2], "sublinear_tf": True, "lowercase": True,
               "max_features": int(len(vocab))},
    "classes": classes,
    "vocab": vocab,
    "idf_shape": list(idf.shape),
    "idf_b64": b64(idf),
    "W_shape": list(W.shape),
    "W_b64": b64(W),
    "b_b64": b64(b),
    "train_accuracy": round(float(acc), 4),
}
dest = os.path.join(AEGIS, "corpus", "router_model.json")
json.dump(out, open(dest, "w"))
print("saved", dest, os.path.getsize(dest), "bytes",
      "| vocab:", len(vocab), "| classes:", classes)
