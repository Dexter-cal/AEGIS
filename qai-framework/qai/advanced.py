"""
qai.advanced -- RAG pipeline, Knowledge Distillation, and AI Agent framework.

Three modules that complete the most important missing production AI capabilities:

1. RAG (Retrieval-Augmented Generation) — end-to-end pipeline combining
   retrieval memory with language model generation
2. Knowledge Distillation — teacher→student model compression (spec Section 23)
3. AI Agent — multi-step tool use + planning + autonomous execution

Each is independently usable but they compose: an Agent can use RAG to answer
questions, and the whole system can be distilled into a smaller model.
"""
from __future__ import annotations
import time, json
from typing import Any, Callable, Dict, List, Optional, Tuple, Union
import numpy as np

from .agent_planner import AgentPlanner

# Lazy imports for torch
try:
    import torch, torch.nn as nn, torch.nn.functional as F
    _TORCH = True
except ImportError:
    _TORCH = False


# =====================================================================
# 1. RAG Pipeline
# =====================================================================
class RAGPipeline:
    """End-to-end Retrieval-Augmented Generation pipeline.

    Combines a document store (qai.memory.RetrievalMemory) with a language
    model (any qai generation model: Transformer, Mamba, LSTM, etc.) to
    answer questions using retrieved context.

    Flow:
      1. User asks a question
      2. Retrieve top-k relevant documents from the store
      3. Construct a prompt with the retrieved context
      4. Generate an answer using the language model

    Example:
        import qai
        rag = qai.RAGPipeline(
            model=my_trained_transformer,
            tokenizer=my_tokenizer,
            retriever=qai.RetrievalMemory(embed_fn=qai.TFIDFEmbedder(dim=128)),
        )
        rag.add_document("Paris is the capital of France")
        rag.add_document("France is in Europe")
        answer = rag.query("What is the capital of France?")
    """
    def __init__(
        self,
        model: Any,
        tokenizer: Any,
        retriever: Optional[Any] = None,
        top_k: int = 3,
        max_context_chars: int = 500,
        prompt_template: Optional[str] = None,
    ):
        self.model = model
        self.tokenizer = tokenizer
        if retriever is None:
            import qai
            retriever = qai.RetrievalMemory(embed_fn=qai.TFIDFEmbedder(dim=128))
        self.retriever = retriever
        self.top_k = top_k
        self.max_context_chars = max_context_chars
        self.prompt_template = prompt_template or (
            "Context:\n{context}\n\nQuestion: {question}\n\nAnswer:"
        )
        self._query_log: List[Dict] = []

    def add_document(self, text: str, metadata: Optional[Dict] = None) -> int:
        """Add a document to the retrieval store. Returns the document ID."""
        item_id, _ = self.retriever.add(text, metadata=metadata or {"source": "rag"})
        return item_id

    def add_documents(self, texts: List[str], metadatas: Optional[List[Dict]] = None) -> List[int]:
        """Add multiple documents at once."""
        ids = []
        for i, text in enumerate(texts):
            meta = metadatas[i] if metadatas else None
            ids.append(self.add_document(text, meta))
        return ids

    def retrieve(self, query: str, k: Optional[int] = None) -> List[Dict]:
        """Retrieve top-k documents for a query. Returns list of {text, score, metadata}."""
        k = k or self.top_k
        results = self.retriever.search(query, k=k)
        return [{"text": r.text, "score": r.score, "metadata": r.metadata} for r in results]

    def construct_prompt(self, query: str, retrieved_docs: List[Dict]) -> str:
        """Build the prompt with retrieved context."""
        context_parts = []
        total_chars = 0
        for doc in retrieved_docs:
            text = doc["text"]
            if total_chars + len(text) > self.max_context_chars:
                text = text[:self.max_context_chars - total_chars]
            context_parts.append(text)
            total_chars += len(text)
            if total_chars >= self.max_context_chars:
                break
        context = "\n---\n".join(context_parts)
        return self.prompt_template.format(context=context, question=query)

    def query(
        self,
        question: str,
        max_new_tokens: int = 50,
        temperature: float = 0.3,
        return_context: bool = False,
    ) -> Union[str, Dict[str, Any]]:
        """Answer a question using RAG.

        Args:
            question: The user's question.
            max_new_tokens: Max generation length.
            temperature: Sampling temperature (0 = greedy).
            return_context: If True, return dict with answer + retrieved docs + prompt.

        Returns:
            Generated answer string, or dict if return_context=True.
        """
        t0 = time.time()
        # 1. Retrieve
        docs = self.retrieve(question)
        # 2. Construct prompt
        prompt = self.construct_prompt(question, docs)
        # 3. Generate
        answer = self.model.generate(
            prompt, max_new_tokens=max_new_tokens,
            tokenizer=self.tokenizer, temperature=temperature,
        )
        elapsed = time.time() - t0

        self._query_log.append({
            "question": question, "answer": answer,
            "retrieved_count": len(docs), "elapsed_s": round(elapsed, 4),
        })

        if return_context:
            return {"answer": answer, "retrieved_docs": docs, "prompt": prompt}
        return answer

    def query_log(self, last_n: int = 50) -> List[Dict]:
        return list(self._query_log[-last_n:])

    def __repr__(self):
        return (f"<RAGPipeline model={type(self.model).__name__} "
                f"retriever_size={len(self.retriever)} top_k={self.top_k}>")


# =====================================================================
# 2. Knowledge Distillation (spec Section 23) — BACKWARD-COMPAT DELEGATE
# =====================================================================
# The real implementation lives in qai.distillation_v2 (the canonical home of
# distillation since v1.8.5). This class keeps the old API surface —
# KnowledgeDistiller(teacher, student, temperature, alpha).distill(X, y,
# epochs, lr, batch_size, verbose) -> student — but delegates every
# computation so there is exactly ONE distillation code path in qai.
class KnowledgeDistiller:
    """Teacher→Student model compression (spec Section 23).

    Delegates to ``qai.distillation_v2.Distiller`` — the canonical
    implementation. Kept for backward compatibility; new code should use::

        qai.distill(teacher, student, X, y, temperature=4.0, alpha=0.5, epochs=30)

    The classic loss (torch path): L = alpha * CE(student, y) +
    (1-alpha) * T² * KL(student_soft ‖ teacher_soft).
    """
    def __init__(
        self,
        teacher: Any,
        student: Any,
        temperature: float = 4.0,
        alpha: float = 0.5,
    ):
        """
        Args:
            teacher: A trained qai Model (the large model to distill from).
            student: An untrained qai Model (the small model to train).
            temperature: Softmax temperature (higher = softer probabilities).
                Typical: 2-10. The T² factor compensates for gradient scaling.
            alpha: Weight for hard-label loss vs soft-label loss.
                alpha=1.0 = only hard labels (no distillation).
                alpha=0.0 = only soft labels (pure distillation).
                Typical: 0.5 (equal weight).
        """
        self.teacher = teacher
        self.student = student
        self.temperature = temperature
        self.alpha = alpha
        from .distillation_v2 import Distiller as _CanonicalDistiller, DistillationConfig as _Config
        self._config = _Config(
            temperature=temperature, alpha=alpha,
            strategy="vanilla", verbose=False,
        )
        self._core = _CanonicalDistiller(teacher, student, self._config)
        self._losses: List[float] = []
        self.last_result = None

    def distill(self, X, y, epochs: int = 30, lr: float = 1e-3,
                batch_size: int = 32, verbose: bool = False) -> Any:
        """Train the student via distillation. Returns the trained student.

        (Also modified in-place, as before.)
        """
        self._config.epochs = epochs
        self._config.lr = lr
        self._config.batch_size = batch_size
        self._config.verbose = verbose
        self.last_result = self._core.distill(X, y)
        self._losses = [
            float(h.get("loss", 0.0))
            for h in self.last_result.history
            if h.get("loss") is not None
        ]
        return self.student

    def losses(self) -> List[float]:
        """Per-epoch distillation losses (from the canonical run)."""
        return list(self._losses)

    def compression_ratio(self) -> float:
        """Ratio of teacher params to student params (higher = more compression)."""
        from .distillation_v2 import _count_params as _cp
        t_params = _cp(self.teacher)
        s_params = _cp(self.student)
        if s_params == 0:
            return float("inf")
        return t_params / s_params

    def result(self):
        """Full DistillationResult from the last distill() call."""
        return self.last_result

    def __repr__(self):
        return (f"<KnowledgeDistiller teacher={type(self.teacher).__name__} "
                f"student={type(self.student).__name__} T={self.temperature} "
                f"alpha={self.alpha} → delegates to qai.distillation_v2>")


# =====================================================================
# 3. AI Agent Framework
# =====================================================================
class AIAgent:
    """Autonomous AI agent with multi-step tool use + planning.

    An agent receives a task, plans steps, executes tools, observes results,
    and iterates until the task is complete or max steps is reached.

    Planning is delegated to qai.agent_planner.AgentPlanner — the ONE
    planner implementation in qai (since v1.8.12). It is LLM-backed when
    you pass model=/tokenizer= (any qai causal LM exposing generate()),
    and falls back to the deterministic keyword heuristic when no model
    is given or the model's answer is unusable (source + rationale are
    recorded per decision in the thinking log).

    Creative additions:
      - Step-by-step reasoning log (visible "thinking")
      - Tool selection + argument extraction via one planner (LLM or heuristic)
      - Error recovery (retry failed tools)
      - Task completion detection (the agent decides when it's done)
      - Full execution audit log

    Example:
        import qai
        agent = qai.AIAgent(
            name="research-agent",
            tools={"calculator": my_calc_fn, "search": my_search_fn, "writer": my_write_fn},
            max_steps=10,
        )
        result = agent.run("Calculate 15% tip on $47.50 and write the result to /tmp/tip.txt")

        # LLM-backed planning (any qai causal LM):
        agent = qai.AIAgent(tools={...}, model=my_transformer, tokenizer=my_tok)
    """
    def __init__(
        self,
        name: str = "qai-agent",
        tools: Optional[Dict[str, Callable]] = None,
        max_steps: int = 10,
        retry_failed: bool = True,
        max_retries: int = 2,
        verbose: bool = False,
        model: Any = None,
        tokenizer: Any = None,
        planner: Any = None,
    ):
        """
        Args:
            name: Agent name (for logging).
            tools: Dict of {tool_name: callable}. Each callable takes **kwargs
                and returns a result (any type). The agent calls these to
                accomplish sub-tasks.
            max_steps: Maximum reasoning+action steps before giving up.
            retry_failed: If True, retry a failed tool call up to max_retries.
            max_retries: Max retries per step.
            verbose: Print step-by-step reasoning.
            model: Optional qai language model for LLM-backed planning
                (anything exposing generate(prompt, ...) -> str). When None,
                the deterministic keyword heuristic plans instead.
            tokenizer: Tokenizer passed to the model's generate() calls.
            planner: Optional pre-built AgentPlanner (or any object exposing
                next_action(task, tools, context, history, step)). Overrides
                model=/tokenizer=. When None, one AgentPlanner is built from
                model=/tokenizer= (heuristic-only when both are None).
        """
        self.name = name
        self.tools = tools or {}
        self.max_steps = max_steps
        self.retry_failed = retry_failed
        self.max_retries = max_retries
        self.verbose = verbose
        if planner is not None:
            if not hasattr(planner, "next_action"):
                raise TypeError(
                    "[WHAT] planner does not expose next_action()\n"
                    "[WHY] AIAgent delegates every planning decision to ONE planner\n"
                    "[FIX] Pass a qai.agent_planner.AgentPlanner (or an object with "
                    "next_action(task, tools, context, history, step)), or omit "
                    "planner= and use model=/tokenizer= instead"
                )
            self._planner = planner
        else:
            self._planner = AgentPlanner(model=model, tokenizer=tokenizer)
        self._execution_log: List[Dict] = []
        self._thinking: List[str] = []

    def add_tool(self, name: str, fn: Callable):
        """Add a tool to the agent's toolkit."""
        self.tools[name] = fn

    def remove_tool(self, name: str) -> bool:
        return self.tools.pop(name, None) is not None

    def list_tools(self) -> List[str]:
        return sorted(self.tools.keys())

    def run(self, task: str, **initial_context) -> Dict[str, Any]:
        """Execute a task autonomously.

        The agent uses a simple planning loop:
          1. Analyze the task
          2. Select the best tool for the current sub-goal
          3. Execute the tool
          4. Observe the result
          5. Decide: is the task complete? If not, go to 2.

        Returns:
            Dict with: task, steps (list of actions), result, completed (bool),
            thinking (list of reasoning strings), elapsed_s.
        """
        t0 = time.time()
        self._execution_log = []
        self._thinking = []

        context = dict(initial_context)
        context["task"] = task
        final_result = None
        completed = False

        self._log_think(f"Task: {task}")
        self._log_think(f"Available tools: {self.list_tools()}")

        for step in range(self.max_steps):
            self._log_think(f"\n--- Step {step + 1}/{self.max_steps} ---")

            # Plan: select tool + arguments based on task + context
            plan = self._plan(task, context, step)

            if plan is None:
                self._log_think("No more tools to call — task complete (or stuck)")
                completed = True
                break

            tool_name = plan["tool"]
            tool_args = plan.get("args", {})

            if tool_name not in self.tools:
                self._log_think(f"Tool '{tool_name}' not found. Available: {self.list_tools()}")
                continue

            self._log_think(f"Calling tool '{tool_name}' with args: {tool_args}")

            # Execute (with retry)
            result = None
            error = None
            for attempt in range(self.max_retries + 1 if self.retry_failed else 1):
                try:
                    result = self.tools[tool_name](**tool_args)
                    error = None
                    break
                except Exception as e:
                    error = str(e)
                    if attempt < self.max_retries:
                        self._log_think(f"  Retry {attempt + 1}/{self.max_retries}: {e}")
                    else:
                        self._log_think(f"  Failed after {self.max_retries + 1} attempts: {e}")

            # Log
            log_entry = {
                "step": step + 1, "tool": tool_name, "args": tool_args,
                "result": self._safe(result), "error": error,
                "timestamp": time.time(),
            }
            self._execution_log.append(log_entry)

            if error:
                self._log_think(f"Error: {error}")
                context["last_error"] = error
            else:
                self._log_think(f"Result: {self._safe(result)[:200]}")
                context["last_result"] = result
                context[f"step_{step}_result"] = result
                final_result = result

                # Check if task is complete (simple heuristic: tool returned a "done" signal)
                if isinstance(result, dict) and result.get("done"):
                    completed = True
                    self._log_think("Task marked as done by tool.")
                    break

                # Check if the task keywords appear in the result
                if self._is_task_complete(task, result, context):
                    completed = True
                    self._log_think("Task appears complete based on results.")
                    break

        if not completed:
            self._log_think(f"Max steps ({self.max_steps}) reached without completion")

        elapsed = time.time() - t0
        return {
            "task": task,
            "steps": self._execution_log,
            "result": final_result,
            "completed": completed,
            "thinking": self._thinking,
            "n_steps": len(self._execution_log),
            "elapsed_s": round(elapsed, 4),
        }

    def _plan(self, task: str, context: Dict, step: int) -> Optional[Dict]:
        """Delegate the planning decision to the ONE planner.

        Maps the planner's decision dict onto the loop's expectations:
        a tool call stays {"tool", "args"}; a completion verdict becomes
        None (the loop treats that as done). Every decision's source and
        rationale land in the thinking log, so LLM vs heuristic planning
        is always auditable.
        """
        decision = self._planner.next_action(
            task,
            tools=self.tools,
            context=context,
            history=list(self._execution_log),
            step=step,
        )
        source = decision.get("source", "unknown")

        # Audit: when a model is attached but the heuristic answered,
        # record why (AgentPlanner.last_fallback explains the rejection).
        fallback_note = getattr(self._planner, "last_fallback", None)
        if source == "heuristic" and fallback_note:
            self._log_think(
                f"Planner: LLM output unusable ({fallback_note}) — heuristic fallback"
            )

        if decision.get("complete"):
            self._log_think(
                f"Planner ({source}): {decision.get('reason', 'task complete')}"
            )
            return None

        tool_name = decision["tool"]
        args = decision.get("args", {})
        self._log_think(
            f"Planner ({source}): call '{tool_name}' — {decision.get('rationale', '')}"
        )
        return {"tool": tool_name, "args": args}

    def _extract_args(self, task: str, tool_name: str) -> Dict:
        """Backward-compat delegate — argument extraction lives in ONE place,
        AgentPlanner._heuristic_args (qai.agent_planner).
        """
        return self._planner._heuristic_args(task, tool_name, self.tools)

    def _is_task_complete(self, task: str, result: Any, context: Dict) -> bool:
        """Heuristic completion: 3+ tool calls means stop.

        Applies only when the planner has no model (the heuristic planner
        never returns a completion verdict mid-task). With an LLM planner,
        completion is the planner's own decision — it answers
        {"complete": true} when nothing is left to do, so the count-based
        rule would only truncate a still-working LLM plan.
        """
        if getattr(self._planner, "model", None) is not None:
            return False
        if len(self._execution_log) >= 3:
            return True
        return False

    def _log_think(self, msg: str):
        if self.verbose:
            print(msg)
        self._thinking.append(msg)

    @staticmethod
    def _safe(v):
        try:
            s = str(v)
            json.dumps(v)
            return s
        except Exception:
            return repr(v)

    def execution_log(self) -> List[Dict]:
        return list(self._execution_log)

    def thinking(self) -> List[str]:
        return list(self._thinking)

    def __repr__(self):
        planner_mode = "llm" if getattr(self._planner, "model", None) is not None else "heuristic"
        return (f"<AIAgent name={self.name!r} tools={list(self.tools.keys())} "
                f"max_steps={self.max_steps} planner={planner_mode}>")


# =====================================================================
# Public API
# =====================================================================
__all__ = ["RAGPipeline", "KnowledgeDistiller", "AIAgent"]
