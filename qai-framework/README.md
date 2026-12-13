# QAI — Quantum AI Framework

> A unified, single-import machine learning and artificial intelligence framework.
> Build, train, predict, explain, serve, and deploy — all from `import qai`.

**Version:** 1.8.20 — *"New Horizons"*
**Status:** Stable (with known gaps) · 270 Python modules · ~143,000 LOC · 108 spec sections implemented · 10 new features from the v1.8.19 backlog

> **Honesty note:** Earlier versions of this README claimed "100%" completion.
> That was inaccurate — the focus list in `docs/UNBUILT_FEATURES.md` lists
> items that are still partial or known-broken. The current status is
> "stable core, with a tracked list of known gaps." Treat the framework as
> production-ready for the techniques you've actually tested, and read
> `docs/FINDINGS.md` for the known issues before relying on anything else.
>
> **v1.8.19** adds a systematic audit of 16 previously-untested modules,
> finding and fixing 43 real bugs. 542 fuzzer payloads blocked (0 bypasses).
> See [`docs/RELEASE_NOTES_v1.8.19.md`](docs/RELEASE_NOTES_v1.8.19.md) for
> the full changelog.

```python
import qai

# Build, train, predict — one import, no boilerplate
model = qai.build(technique="regression")
model.train(X=[[1.0], [2.0], [3.0]], y=[2.0, 4.0, 6.0])
print(model.predict([4.0]))   # 8.0
print(model.formula())        # y = 2.000*x0 + 0.000
```

---

## Why QAI

- **Single import.** Classical ML, deep learning, RL, generative models, alignment, serving, MLOps, governance, security — all under `qai.*`.
- **Universal interface.** Every technique — from logistic regression to Mamba — exposes the same `build / train / predict / explain / save` API.
- **Graceful degradation.** The framework runs even if 90% of optional dependencies are missing. Lazy imports everywhere.
- **Backward compatible.** No breaking changes since v0.4.0. Your v0.4 scripts still work on v1.8.
- **Production-aware.** Versioning, A/B testing, cryptographic signing, drift detection, runtime bundling built in.

---

## Install

```bash
pip install -r requirements.txt
```

Or install only what you need:

```bash
qai install --vision       # CV stack (Pillow, opencv, torch vision)
qai install --nlp          # NLP stack (tokenizers, transformers)
qai install --serving      # Production serving (Flask, gunicorn)
qai install --all          # Everything
```

Check what's installed and what's missing:

```bash
qai doctor
```

---

## Quickstart

```python
import qai

# Load real data
X, y = qai.load_iris()                 # 150 samples, 4 features, 3 classes

# Build + train + predict
m = qai.build(technique="classifier")
m.train(X, y)
print(m.predict(X[0]))                 # → 0
print(m.predict_proba(X[0]))           # → [[0.98, 0.02, 0.0]]
print(m.predict_top_k(X[0], k=2))      # → [(0, 0.98), (1, 0.02)]

# Evaluate
print(m.evaluate(X, y, metrics=["accuracy"]))

# Save + load
m.save("model.qmodel")
loaded = qai.Model.load("model.qmodel")
```

For the full walkthrough see [docs/TUTORIAL.md](docs/TUTORIAL.md).

---

## Feature Map

| Area | Highlights |
|---|---|
| **Classical ML** | Regression, Classifier, Decision Tree, KNN, SVM, Naive Bayes, Random Forest, Gradient Boosting, plus 50+ sklearn-wrapped variants |
| **Deep Learning** | MLP, Transformer (RoPE, KV cache), CNN (aug + transfer learning), RNN/LSTM/GRU, Seq2Seq, GAN, VAE, Diffusion (DDPM), MoE, GNN, **Mamba/SSM** |
| **Reinforcement Learning** | TabularPolicy + GridWorld, DQN (PER + target net), PPO (clipped surrogate, actor-critic) |
| **Fine-Tuning** | LoRA, QLoRA, Adapter, IA³, Prefix, Prompt |
| **Alignment** | DPO, GRPO, RLHF, KTO, IPO, SimPO, ORPO, RLVR |
| **Inference** | Streaming, speculative, beam search, min-p, typical sampling, best-of-N, FastInferenceEngine |
| **Test-Time Scaling** | ChainOfThought, SelfConsistency, TreeOfThoughts, VerificationGuided, ReasoningChain |
| **Agents** | ReAct, ToolUse, Planner, MultiAgent, AIAgent + one canonical LLM-backed `AgentPlanner` |
| **Auto-ML** | `qai.auto_train()`, `compare_techniques()`, `suggest_technique()` |
| **Pipelines** | classification / regression / clustering / NLP / LLM / time_series / auto |
| **Data** | `qai.data` — CSV / JSON / Parquet / Excel / PDF / DOCX / EPUB, quality reports, PII detection |
| **Serving** | `qai.ProductionServer` (dynamic batching, SSE streaming), `FastInferenceEngine` |
| **Quantization** | int8, int4 (NF4), GPTQ, AWQ, GGUF, EXL2, QAT, dequantization |
| **MLOps** | `MLOpsPipeline`: train → track → register → quantize → serve → monitor |
| **Memory** | `qai.memory`: WorkingMemory, RetrievalMemory, WeightsMemory with auto-promotion |
| **Bundle Format** | `.qmodel` ZIP with weights + tokenizer + logic, HMAC-SHA256 signed |
| **MCP Server** | `qai.mcp` — 14 built-in tools, JSON-RPC over stdio/HTTP |
| **Security** | `qai.security` — poisoning detection, prompt-injection guard, PII scan, secret scan, sandbox, APIKeyVault |
| **Networking** | `qai.network` — HTTP client (retry/cache/rate-limit), WebSocket, OAuth (5 providers), CircuitBreaker, HMAC signing |
| **Federated Learning** | `qai.federation` — FedAvg, FedProx, Weighted, DP-SGD, secure aggregation |
| **Knowledge Distillation** | `qai.distillation_v2` — single/multi-teacher, feature-based, online distillation |
| **Explainability** | `feature_importance`, `permutation_importance`, `partial_dependence`, SHAP approximation |
| **Governance** | Drift detection, fairness audit, model watermarking, model cards |
| **Quantum** | Kronecker-product statevector simulator (H, X, Y, Z, S, T gates) |
| **Visual Workspace** | `qai.workspace(model)` — interactive model microscope (pure HTML/CSS/JS) |

Full feature inventory: [docs/MODULE_REGISTRY.md](docs/MODULE_REGISTRY.md) (every module, A–Z).
What's still open: [docs/UNBUILT_FEATURES.md](docs/UNBUILT_FEATURES.md) (the short focus list).

---

## Project Layout

```
Quantum-Frame-work/
├── README.md                  ← you are here
├── CHANGELOG.md               ← version history
├── CONTRIBUTING.md            ← contributor guide
├── LICENSE                    ← MIT
├── requirements.txt
├── .env.example               ← env-var template (copy to .env)
├── .gitignore
│
├── qai/                       ← framework source (269 modules)
│   ├── __init__.py            ← single-import surface
│   ├── __main__.py            ← `python -m qai` entry
│   ├── core/                  ← build(), Model, logic, pipeline, metrics, ...
│   ├── techniques/            ← technique registry + training enhancements
│   ├── learning/              ← layers, schedulers, early stopping
│   ├── mechanics/             ← objectives, training loops
│   ├── preprocessing/         ← scalers, encoders, transformers
│   ├── tokenizers/            ← Char / Word / BPE
│   ├── memory/                ← Working / Retrieval / Weights memory tiers
│   ├── bundle/                ← .qmodel format
│   ├── mcp/                   ← Model Context Protocol server + 14 tools
│   ├── security/              ← poisoning, PII, secrets, sandbox, APIKeyVault
│   ├── network/               ← HTTP, WebSocket, OAuth, CircuitBreaker
│   ├── runtime/               ← versioning, A/B, signing, CLI
│   ├── governance/            ← drift, fairness, watermarking
│   ├── vision/  audio/  nlp/  ← multimodal feature suites
│   ├── graph/  time_series/
│   ├── data/                  ← DataDataset, format detection, quality reports
│   ├── agents/                ← ReAct, ToolUse, Planner, MultiAgent
│   ├── creative/              ← 118 experimental research ideas
│   └── math/  system/  tracking/
│
├── docs/                      ← documentation
│   ├── guides/                ← THE TASK MANUAL — "I want to ___" chapters
│   │   ├── README.md          ← index: pick your task
│   │   ├── DATA.md            ← load / clean / manipulate / export
│   │   ├── TRAINING.md        ← build, train, Trainer, Auto-ML
│   │   ├── MODEL_CATALOG.md   ← all 229 techniques, by family
│   │   ├── EVALUATION.md      ← metrics, explainability, benchmarks
│   │   ├── FINETUNING_ALIGNMENT.md  ← LoRA/QLoRA + DPO/KTO/RLVR
│   │   ├── SERVE_DEPLOY.md    ← serving, versioning, A/B
│   │   ├── COMPRESS.md        ← quantize, distill, prune, NAS
│   │   ├── DISTRIBUTED.md     ← DDP/FSDP/federation
│   │   ├── AGENTS_MCP.md      ← agents, tools, MCP
│   │   ├── MEMORY_RAG.md      ← memory tiers, RAG
│   │   ├── SECURITY_GOVERNANCE.md
│   │   ├── MULTIMODAL.md      ← vision/audio/nlp/graph/time series
│   │   ├── MLOPS.md           ← tracking, registry, monitoring
│   │   ├── VISUAL_WORKSPACE.md
│   │   └── TROUBLESHOOTING.md
│   ├── USER_MANUAL.md         ← full API reference (~5,000 lines)
│   ├── TUTORIAL.md            ← 16-section walkthrough
│   ├── ROADMAP.md             ← development roadmap & decision log
│   ├── PROGRESS.md            ← implementation progress tracker
│   ├── FINDINGS.md            ← engineering findings & architecture notes
│   ├── VISUAL_DESIGN.md       ← visual workspace UI design
│   ├── MODULE_REGISTRY.md     ← every module A–Z (generated from source)
│   └── UNBUILT_FEATURES.md    ← focus list: the only remaining gaps
│
├── tests/                     ← pytest test suite
└── showcase/                  ← example apps (oracle, prism, evolve, nexus, atlas)
```

---

## Documentation

**Start here → [docs/guides/README.md](docs/guides/README.md) — the task manual.**
Pick what you want to *do* ("load data", "train a model", "serve it") and open
that chapter. Like a real-life appliance manual, organized by task:

| Guide | For when you want to... |
|---|---|
| [guides/DATA.md](docs/guides/DATA.md) | load, clean, manipulate, export data |
| [guides/TRAINING.md](docs/guides/TRAINING.md) | build and train any model |
| [guides/MODEL_CATALOG.md](docs/guides/MODEL_CATALOG.md) | learn one technique at a time (all 229, by family) |
| [guides/EVALUATION.md](docs/guides/EVALUATION.md) | metrics, explainability, benchmarks |
| [guides/FINETUNING_ALIGNMENT.md](docs/guides/FINETUNING_ALIGNMENT.md) | LoRA/QLoRA + DPO/KTO/SimPO/RLVR |
| [guides/SERVE_DEPLOY.md](docs/guides/SERVE_DEPLOY.md) | production serving, versioning, A/B |
| [guides/COMPRESS.md](docs/guides/COMPRESS.md) | quantization, distillation, pruning, NAS |
| [guides/DISTRIBUTED.md](docs/guides/DISTRIBUTED.md) | DDP/FSDP + federated learning |
| [guides/AGENTS_MCP.md](docs/guides/AGENTS_MCP.md) | agents, tools, MCP server |
| [guides/MEMORY_RAG.md](docs/guides/MEMORY_RAG.md) | memory tiers, RAG |
| [guides/SECURITY_GOVERNANCE.md](docs/guides/SECURITY_GOVERNANCE.md) | security, fairness, drift |
| [guides/MULTIMODAL.md](docs/guides/MULTIMODAL.md) | vision/audio/text/graph/time-series |
| [guides/MLOPS.md](docs/guides/MLOPS.md) | tracking, registry, monitoring |
| [guides/VISUAL_WORKSPACE.md](docs/guides/VISUAL_WORKSPACE.md) | the model microscope UI |
| [guides/TROUBLESHOOTING.md](docs/guides/TROUBLESHOOTING.md) | fix errors, check setup |

**Reference docs:**

| Document | Purpose |
|---|---|
| [docs/TUTORIAL.md](docs/TUTORIAL.md) | 16-section start-to-finish walkthrough |
| [docs/USER_MANUAL.md](docs/USER_MANUAL.md) | Full API reference for every public class/function |
| [docs/ROADMAP.md](docs/ROADMAP.md) | Development roadmap, decision log, blind-spot review, idea backlog |
| [docs/PROGRESS.md](docs/PROGRESS.md) | Section-by-section implementation tracker |
| [docs/FINDINGS.md](docs/FINDINGS.md) | Engineering findings, gotchas, architecture notes |
| [docs/VISUAL_DESIGN.md](docs/VISUAL_DESIGN.md) | Visual Workspace UI design spec |
| [docs/MODULE_REGISTRY.md](docs/MODULE_REGISTRY.md) | Every module A–Z with one-liners — generated from real docstrings |
| [docs/UNBUILT_FEATURES.md](docs/UNBUILT_FEATURES.md) | The focus list: the only genuinely unbuilt/partial spots left |
| [CHANGELOG.md](CHANGELOG.md) | Version history (latest: v1.8.13) |
| [CONTRIBUTING.md](CONTRIBUTING.md) | How to contribute — code style, tests, PRs |

---

## Examples

```python
# Auto-ML — let qai pick the best model
result = qai.auto_train(X, y, task="classification", time_budget_s=30)
print(result.summary())             # "Winner: classifier (accuracy=0.83)"
result.best_model.predict(X_new)

# Transformer from scratch
m = qai.build(technique="transformer",
    vocab_size=1000, d_model=256, n_heads=8, n_layers=6,
    norm_type="rmsnorm", attention_impl="auto")
m.train(corpus, epochs=10)

# Fine-tune with LoRA
m.finetune(X_new, y_new, method="lora", rank=8, alpha=16)

# Align with DPO
dpo = qai.DPOTrainer(model=m, beta=0.1)
dpo.train(preference_data, epochs=1)

# Quantize + serve
qai.quantize_dynamic(m)             # int8
server = qai.ProductionServer(model=m, port=8000, enable_streaming=True)
server.start()
```

More examples in [docs/TUTORIAL.md](docs/TUTORIAL.md) and the `showcase/` apps.

---

## Tests

```bash
pytest tests/ -v
```

The suite covers classical techniques, deep learning, alignment, federated learning, MCP, security, networking, bundle round-trips, and end-to-end sweeps on real HuggingFace iris data.

---

## Contributing

See [CONTRIBUTING.md](CONTRIBUTING.md). The short version:

1. Fork → branch → PR against `main`
2. Add tests for any new technique or feature
3. Keep the single-import surface stable — no breaking changes
4. Run `pytest tests/` before submitting

---

## License

MIT — see [LICENSE](LICENSE).

---

## Acknowledgements

Built on top of excellent open-source work: NumPy, scikit-learn, PyTorch, HuggingFace Transformers, Flask, and many others. QAI is the unified layer on top — it does not reinvent what those libraries do well.
