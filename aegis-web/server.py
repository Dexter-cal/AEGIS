#!/usr/bin/env python3
"""
AEGIS web — FastAPI + uvicorn on 0.0.0.0:3000.

Endpoints:
  GET  /            -> index.html (CHAT / ASK·GROUNDED / DEFINE modes)
  POST /chat        {message}  -> conversational reply (MoE chat brain)
  POST /ask         {question} -> grounded answer (BM25 knowledge + honesty gate)
  GET  /define      ?word=...  -> dictionary-artifact lookup (WordNet, 48k words)
  GET  /status      -> model + framework status card

Run:  python aegis-web/server.py   (or uvicorn server:app --port 3000)
"""
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, os.path.join(ROOT, "aegis"))
sys.path.insert(0, os.path.join(ROOT, "qai-framework"))

from fastapi import FastAPI
from fastapi.responses import FileResponse, JSONResponse
from pydantic import BaseModel

import uvicorn

app = FastAPI(title="AEGIS", version="2.7.0")
_agent = None


def agent():
    global _agent
    if _agent is None:
        from agent_v2 import AEGIS2
        _agent = AEGIS2()
    return _agent


class Msg(BaseModel):
    message: str


class Q(BaseModel):
    question: str


@app.get("/")
def index():
    return FileResponse(os.path.join(HERE, "index.html"))


@app.post("/chat")
def chat(m: Msg):
    try:
        return {"ok": True, "reply": agent().chat(m.message)}
    except Exception as e:
        return JSONResponse({"ok": False, "error": f"{type(e).__name__}: {e}"},
                            status_code=500)


@app.post("/ask")
def ask(q: Q):
    try:
        return {"ok": True, "reply": agent().ask(q.question)}
    except Exception as e:
        return JSONResponse({"ok": False, "error": f"{type(e).__name__}: {e}"},
                            status_code=500)


@app.get("/define")
def define(word: str):
    """Grounded dictionary lookup — the same artifact the agent uses.
    Zero hallucination: answers come from WordNet, not model weights."""
    try:
        from tools import tool_lookup_word
        return {"ok": True, "result": tool_lookup_word(word)}
    except Exception as e:
        return JSONResponse({"ok": False, "error": f"{type(e).__name__}: {e}"},
                            status_code=500)


@app.get("/status")
def status():
    try:
        a = agent()
        return {"ok": True, "status": a.status()}
    except Exception as e:
        return JSONResponse({"ok": False, "error": f"{type(e).__name__}: {e}"},
                            status_code=500)


if __name__ == "__main__":
    uvicorn.run(app, host="0.0.0.0", port=3000, log_level="info")
