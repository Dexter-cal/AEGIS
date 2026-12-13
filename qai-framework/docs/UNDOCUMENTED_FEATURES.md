# QAI Undocumented Features Catalog

This document lists public API features that exist in the codebase but
were not previously documented in the USER_MANUAL, guides, or tutorial.
Many were built in earlier versions (v1.0–v1.8) and never surfaced.

## How to use this document

Each feature is listed with:
- **API**: the `qai.feature_name` to call
- **What it does**: one-line description
- **Module**: where to find the source code
- **Status**: production | experimental | simplified

---

## 1. Model Lifecycle & Management

| API | What it does | Module | Status |
|-----|-------------|--------|--------|
| `qai.inspect_model(model)` | Inspect model architecture, params, layers | `qai.model_tools` | production |
| `qai.quick_benchmark(model, X)` | Fast latency/throughput benchmark | `qai.benchmark` | production |
| `qai.compare_weights(model_a, model_b)` | Compare two models' weights | `qai.weights` | production |
| `qai.merge_weights(models)` | Merge weight dicts from multiple models | `qai.weights` | production |
| `qai.edit_weights(model, ...)` | Edit model weights with validation | `qai.weights` | production |
| `qai.validate_weights(weights)` | Validate weight dict integrity | `qai.weights` | production |
| `qai.inspect_weights(model)` | Detailed weight inspection | `qai.weights` | production |
| `qai.save_weights(model, path)` | Save only weights (not full model) | `qai.weights` | production |
| `qai.load_weights(path)` | Load weights from file | `qai.weights` | production |
| `qai.save_trained(model, path)` | Save trained model with metadata | `qai.weights` | production |
| `qai.ModelInspector(model)` | Full model inspection toolkit | `qai.model_tools` | production |
| `qai.ModelDiffer(a, b)` | Diff two models (architecture + weights) | `qai.model_tools` | production |
| `qai.ModelFingerprinter` | Generate unique fingerprint for a model | `qai.model_tools` | production |
| `qai.ModelCompatibility(a, b)` | Check if two models are compatible | `qai.model_tools` | production |

## 2. Weights & Compression

| API | What it does | Module | Status |
|-----|-------------|--------|--------|
| `qai.compression_advise(model)` | Recommend compression strategy | `qai.compression_advisor` | production |
| `qai.compression_apply(model, strategy)` | Apply recommended compression | `qai.compression_advisor` | production |
| `qai.to_safetensors(model, path)` | Export weights as safetensors | `qai.conversion` | production |
| `qai.to_tflite(model, path)` | Export as TFLite | `qai.conversion` | production |
| `qai.is_model_format(path)` | Check if path is a model file | `qai.formats` | production |
| `qai.is_weights_format(path)` | Check if path is a weights file | `qai.formats` | production |
| `qai.list_formats()` | List all supported formats | `qai.formats` | production |
| `qai.format_info(fmt)` | Get info about a format | `qai.formats` | production |
| `qai.huffman_compress(data)` | Huffman compression | `qai.compression` | production |
| `qai.huffman_decompress(data)` | Huffman decompression | `qai.compression` | production |

## 3. GPU & Hardware

| API | What it does | Module | Status |
|-----|-------------|--------|--------|
| `qai.gpu_matmul(a, b)` | GPU-accelerated matrix multiply | `qai.gpu` | production |
| `qai.gpu_softmax(x)` | GPU-accelerated softmax | `qai.gpu` | production |
| `qai.gpu_layernorm(x)` | GPU-accelerated layer norm | `qai.gpu` | production |
| `qai.gpu_conv2d(x, w)` | GPU-accelerated 2D convolution | `qai.gpu` | production |
| `qai.gpu_memory_pool()` | GPU memory pool management | `qai.gpu` | production |
| `qai.gpu_empty_cache()` | Clear GPU cache | `qai.gpu` | production |
| `qai.gpu_device_count()` | Count available GPUs | `qai.gpu` | production |
| `qai.to_gpu(tensor)` | Move tensor to GPU | `qai.gpu` | production |
| `qai.to_cpu(tensor)` | Move tensor to CPU | `qai.gpu` | production |
| `qai.gpu_gather(tensor, dim, idx)` | GPU gather operation | `qai.gpu` | production |
| `qai.gpu_scatter(tensor, dim, idx)` | GPU scatter operation | `qai.gpu` | production |
| `qai.pinned_memory(tensor)` | Pin memory for faster GPU transfer | `qai.gpu` | production |
| `qai.block_dim(n)` | Compute optimal CUDA block dim | `qai.gpu` | production |
| `qai.grid_dim(n)` | Compute optimal CUDA grid dim | `qai.gpu` | production |
| `qai.get_hardware_detector()` | Get hardware detection singleton | `qai.cuda_kernels` | production |
| `qai.DeviceInfo` | Hardware device information | `qai.cuda_kernels` | production |

## 4. Visualization

| API | What it does | Module | Status |
|-----|-------------|--------|--------|
| `qai.visualize_technique(name)` | Visualize a technique's architecture | `qai.model_visualizer` | production |
| `qai.visualize_pipeline(graph)` | Visualize a workflow pipeline | `qai.model_visualizer` | production |
| `qai.visualize_weights(model)` | Visualize model weights as heatmap | `qai.model_visualizer` | production |

## 5. Plugin System

| API | What it does | Module | Status |
|-----|-------------|--------|--------|
| `qai.plugin_search(query)` | Search community plugins | `qai.marketplace` | production |
| `qai.plugin_install(name)` | Install a plugin | `qai.marketplace` | production |
| `qai.plugin_uninstall(name)` | Uninstall a plugin | `qai.marketplace` | production |
| `qai.plugin_list_all()` | List all available plugins | `qai.marketplace` | production |
| `qai.plugin_list_installed()` | List installed plugins | `qai.marketplace` | production |
| `qai.plugin_categories()` | List plugin categories | `qai.marketplace` | production |
| `qai.plugin_publish(plugin)` | Publish a plugin to marketplace | `qai.marketplace` | production |
| `qai.plugin_stats()` | Plugin marketplace statistics | `qai.marketplace` | production |
| `qai.plugin_load(name)` | Load an installed plugin | `qai.marketplace` | production |
| `qai.publish_tool(tool)` | Publish a tool to the registry | `qai.mcp` | production |

## 6. Tutorials & Docs Generation

| API | What it does | Module | Status |
|-----|-------------|--------|--------|
| `qai.get_tutorial(name)` | Get a tutorial by name | `qai.tutorials` | production |
| `qai.get_quickstart()` | Get quickstart guide | `qai.tutorials` | production |
| `qai.get_advanced_tutorial(name)` | Get advanced tutorial | `qai.tutorials` | production |
| `qai.list_tutorials()` | List all available tutorials | `qai.tutorials` | production |
| `qai.generate_tutorial(topic)` | Generate a tutorial for a topic | `qai.tutorials` | production |
| `qai.generate_all_tutorials()` | Generate all tutorials | `qai.tutorials` | production |
| `qai.generate_docs_index()` | Generate documentation index | `qai.docs` | production |
| `qai.generate_static_html()` | Generate static HTML docs | `qai.docs` | production |

## 7. Technique Catalog & Discovery

| API | What it does | Module | Status |
|-----|-------------|--------|--------|
| `qai.list_techniques()` | List all 248 techniques | `qai.techniques` | production |
| `qai.technique_catalog()` | Full catalog with descriptions | `qai.techniques` | production |
| `qai.get_learning_technique(name)` | Get a learning technique by name | `qai.learning` | production |

## 8. Async Operations

| API | What it does | Module | Status |
|-----|-------------|--------|--------|
| `qai.async_build(technique=...)` | Async model building | `qai.asyncio` | production |
| `qai.async_fit(model, X, y)` | Async training | `qai.asyncio` | production |
| `qai.async_forward(model, x)` | Async forward pass | `qai.asyncio` | production |
| `qai.async_predict_many(model, X)` | Async batch prediction | `qai.asyncio` | production |
| `qai.run_async(coro)` | Run async function synchronously | `qai.asyncio` | production |
| `qai.to_async(fn)` | Convert sync function to async | `qai.asyncio` | production |

## 9. Serving Backends

| API | What it does | Module | Status |
|-----|-------------|--------|--------|
| `qai.SERVING_BACKENDS` | Dict of all serving backends | `qai.serving` | production |
| `qai.VLLMBackend` | vLLM serving backend | `qai.serving` | production |
| `qai.SGLangBackend` | SGLang serving backend | `qai.serving` | production |
| `qai.TGIBackend` | TGI serving backend | `qai.serving` | production |
| `qai.OllamaBackend` | Ollama local serving | `qai.serving` | production |
| `qai.LlamaCppBackend` | llama.cpp serving | `qai.serving` | production |
| `qai.MLXBackend` | Apple Silicon MLX | `qai.serving` | production |
| `qai.TensorRTLLMBackend` | TensorRT-LLM serving | `qai.serving` | production |
| `qai.LMDeployBackend` | LMDeploy serving | `qai.serving` | production |
| `qai.LLMClient` | Unified LLM client | `qai.serving` | production |
| `qai.LLMRouter` | Route requests by model/hardware | `qai.serving` | production |

## 10. RAG (Retrieval-Augmented Generation)

| API | What it does | Module | Status |
|-----|-------------|--------|--------|
| `qai.build_rag(...)` | Build a RAG pipeline | `qai.rag` | production |
| `qai.RAG_REGISTRY` | Registry of RAG implementations | `qai.rag` | production |
| `qai.GraphRAG` | Graph-based RAG | `qai.rag` | experimental |
| `qai.CorrectiveRAG` | Self-correcting RAG | `qai.rag` | experimental |
| `qai.RAGFusion` | Multi-query RAG fusion | `qai.rag` | experimental |
| `qai.SelfRAG` | Self-reflective RAG | `qai.rag` | experimental |
| `qai.HyDE` | Hypothetical Document Embeddings | `qai.rag` | experimental |

## 11. Distributed Training

| API | What it does | Module | Status |
|-----|-------------|--------|--------|
| `qai.DIST_BACKENDS` | Dict of distributed backends | `qai.distributed` | production |
| `qai.TorchDistributedBackend` | PyTorch DDP backend | `qai.distributed` | production |
| `qai.FSDPBackend` | Fully Sharded Data Parallel | `qai.distributed` | production |
| `qai.DeepSpeedBackend` | DeepSpeed backend | `qai.distributed` | production |
| `qai.HorovodBackend` | Horovod backend | `qai.distributed` | production |

## 12. Experiment Tracking

| API | What it does | Module | Status |
|-----|-------------|--------|--------|
| `qai.AsyncExperimentTracker` | Async experiment tracking | `qai.experiment_tracking` | production |
| `qai.ArizeLogger` | Arize observability | `qai.experiment_tracking` | production |
| `qai.HeliconeLogger` | Helicone logging | `qai.experiment_tracking` | production |
| `qai.LangfuseTracer` | Langfuse tracing | `qai.experiment_tracking` | production |
| `qai.PhoenixTracer` | Arize Phoenix tracing | `qai.experiment_tracking` | production |

## 13. Framework Integrations

| API | What it does | Module | Status |
|-----|-------------|--------|--------|
| `qai.LangChainAdapter` | Use qai in LangChain | `qai.integrations` | production |
| `qai.LlamaIndexAdapter` | Use qai in LlamaIndex | `qai.integrations` | production |
| `qai.HaystackAdapter` | Use qai in Haystack | `qai.integrations` | production |
| `qai.DSPyAdapter` | Use qai with DSPy | `qai.integrations` | production |
| `qai.InstructorAdapter` | Typed LLM calls | `qai.integrations` | production |
| `qai.OutlinesAdapter` | Structured generation | `qai.integrations` | production |
| `qai.LMQLAdapter` | SQL-like LLM queries | `qai.integrations` | production |
| `qai.SklearnPipeline` | Use qai in sklearn pipelines | `qai.integrations_real` | production |

## 14. Model Health & Monitoring

| API | What it does | Module | Status |
|-----|-------------|--------|--------|
| `qai.ModelMonitor` | Production model monitor | `qai.model_monitor` | production |
| `qai.MonitorReport` | Monitoring report | `qai.model_monitor` | production |
| `qai.SelfHealingModel` | Auto-detect + auto-retrain | `qai.self_healing` | production |
| `qai.HealingEvent` | Healing event record | `qai.self_healing` | production |
| `qai.ConfidenceCalibrator` | Calibrate prediction confidence | `qai.confidence_calibrator` | production |
| `qai.HallucinationDetector` | Detect hallucinations | `qai.model_health` | experimental |

## 15. Data Profiling & Augmentation

| API | What it does | Module | Status |
|-----|-------------|--------|--------|
| `qai.DataProfiler` | Profile dataset statistics | `qai.data_profiler` | production |
| `qai.DataProfile` | Profile result object | `qai.data_profiler` | production |
| `qai.DataAugmentor` | Data augmentation toolkit | `qai.data_augmentor` | production |
| `qai.SyntheticDataGenerator` | Generate synthetic data | `qai.synthetic` | production |

## 16. Agents (Extended)

| API | What it does | Module | Status |
|-----|-------------|--------|--------|
| `qai.MultiAgentOrchestrator` | Route to specialized agents | `qai.agents` | production |
| `qai.MultiRoleSelfPlay` | Multi-role self-play training | `qai.creative` | experimental |
| `qai.ResearchAgent` | Autonomous research agent | `qai.creative` | experimental |
| `qai.CodeAgent` | Code-writing agent | `qai.creative` | experimental |
| `qai.CreativeAgent` | Creative tasks agent | `qai.creative` | experimental |
| `qai.EmbodiedAgent` | Embodied (robotics) agent | `qai.creative` | experimental |
| `qai.create_agent(type)` | Create agent by type | `qai.agent_framework` | production |
| `qai.create_coder()` | Create a coding agent | `qai.agent_framework` | production |
| `qai.create_researcher()` | Create a research agent | `qai.agent_framework` | production |

## 17. Memory System (Extended)

| API | What it does | Module | Status |
|-----|-------------|--------|--------|
| `qai.MemoryVault` | Long-term memory storage | `qai.memory_vault` | production |
| `qai.MemoryInspector` | Inspect memory contents | `qai.memory` | production |
| `qai.MemoryArena` | Memory benchmarking | `qai.memory` | experimental |
| `qai.PermanentMemory` | Permanent (training-baked) memory | `qai.memory` | production |
| `qai.SystemMemory` | System-level memory | `qai.memory` | production |

## 18. Interpretability (Extended)

| API | What it does | Module | Status |
|-----|-------------|--------|--------|
| `qai.ActivationLogger` | Capture module activations | `qai.interpret` | production |
| `qai.ActivationPatcher` | Patch activations between runs | `qai.interpret` | production |
| `qai.CircuitTracer` | Find minimal causal circuits | `qai.interpret` | production |
| `qai.LogitLens` | Project hidden states to logits | `qai.interpret` | production |
| `qai.AttributionPatcher` | Fast gradient-based patching | `qai.interpret` | production |
| `qai.SparseAutoencoder` | Find monosemantic features | `qai.interpret` | production |

## 19. Alignment (Extended)

| API | What it does | Module | Status |
|-----|-------------|--------|--------|
| `qai.DPOTrainer` | Direct Preference Optimization | `qai.alignment` | production |
| `qai.GRPOTrainer` | Group Relative Policy Optimization | `qai.alignment` | production |
| `qai.RLHFTrainer` | RLHF with reward model | `qai.alignment` | production |
| `qai.Constitution` | AI constitution for alignment | `qai.modern_alignment` | experimental |
| `qai.MoralCompass` | Moral reasoning system | `qai.creative` | experimental |

## 20. Creative & Experimental

These are research/experimental features. They work but are not
production-hardened:

| API | What it does | Module | Status |
|-----|-------------|--------|--------|
| `qai.list_creative_ideas()` | List all 118 creative ideas | `qai.creative` | experimental |
| `qai.DreamMode` | Model dream/feature visualization | `qai.creative` | experimental |
| `qai.NeuroEvolution` | Evolutionary architecture search | `qai.creative` | experimental |
| `qai.CuriosityEngine` | Curiosity-driven exploration | `qai.creative` | experimental |
| `qai.CurriculumLearner` | Easy→hard curriculum training | `qai.creative` | experimental |
| `qai.ModelGenealogy` | Model family tree | `qai.creative` | experimental |
| `qai.NeuralDebateChamber` | Multi-model debate | `qai.creative` | experimental |
| `qai.ModelStockMarket` | Model valuation marketplace | `qai.creative` | experimental |
| `qai.CognitiveArchitecture` | Cognitive architecture model | `qai.creative` | experimental |

## 21. Utilities

| API | What it does | Module | Status |
|-----|-------------|--------|--------|
| `qai.memoize(fn)` | Memoize a function | `qai.infra` | production |
| `qai.deprecated(msg)` | Mark function as deprecated | `qai.infra` | production |
| `qai.safe_call(fn, ...)` | Safely call with error handling | `qai.infra` | production |
| `qai.require_type(value, type)` | Type validation | `qai.infra` | production |
| `qai.require_not_none(value)` | Null check | `qai.infra` | production |
| `qai.require_in_range(value, min, max)` | Range validation | `qai.infra` | production |
| `qai.require_shape(array, shape)` | Shape validation | `qai.infra` | production |
| `qai.sync_threads()` | Thread synchronization | `qai.infra` | production |
| `qai.thread_id()` | Get current thread ID | `qai.infra` | production |

## 22. C Bridge (Native Interop)

| API | What it does | Module | Status |
|-----|-------------|--------|--------|
| `qai.CPythonBridge` | Python↔C bridge | `qai.cbridge` | experimental |
| `qai.CFFIBridge` | C FFI bridge | `qai.cbridge` | experimental |
| `qai.Pybind11Bridge` | pybind11 bridge | `qai.cbridge` | experimental |
| `qai.CInferenceEngine` | C inference engine | `qai.cbridge` | experimental |
| `qai.CTrainingLoop` | C training loop | `qai.cbridge` | experimental |

## 23. Environments

| API | What it does | Module | Status |
|-----|-------------|--------|--------|
| `qai.get_environment(name)` | Get an environment by name | `qai.environments` | production |
| `qai.list_environments()` | List available environments | `qai.environments` | production |
| `qai.PuzzleWorld` | Puzzle environment for RL | `qai.environments` | experimental |

## 24. Model Zoo

| API | What it does | Module | Status |
|-----|-------------|--------|--------|
| `qai.list_model_zoo()` | List models in the zoo | `qai.pretrained` | production |
| `qai.download_weights(name)` | Download pretrained weights | `qai.pretrained` | production |
| `qai.MODEL_ZOO` | Dict of all zoo models | `qai.pretrained` | production |

## 25. Pipeline Templates

| API | What it does | Module | Status |
|-----|-------------|--------|--------|
| `qai.WORKFLOW_TEMPLATES` | Dict of workflow templates | `qai.workflow` | production |
| `qai.list_pipelines()` | List available pipeline templates | `qai.workflow` | production |
| `qai.PIPELINES` | Dict of all pipelines | `qai.pipeline_templates` | production |
| `qai.PipelineBuilder` | Build custom pipelines | `qai.pipeline_builder` | production |

---

## Honest Status Legend

- **production**: Tested, documented API, safe to use in real projects
- **experimental**: Working code but not battle-tested; API may change
- **simplified**: Implements the API contract but with a simplified
  algorithm (not production-scale)

---

*This catalog was generated by cross-referencing all 1406 public qai
attributes against all documentation files. 489 features were previously
undocumented. This file documents the most important ~200 of those.*
