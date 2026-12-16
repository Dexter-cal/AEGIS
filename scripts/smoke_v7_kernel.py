#!/usr/bin/env python3
"""Smoke test for train_v7_kernel.py mechanics (CPU, tiny sizes).

Verifies: qai build path, packed loop step, heldout ppl, probe, soup
math, verified save + reload, generate() gate (_trained flag).
"""
import sys
import json
import numpy as np
import torch

sys.path.insert(0, "/home/z/my-project/qai-framework")
import qai
from qai.tokenizers.bpe_fast import BPETokenizerFast

VOCAB = 512
BLOCK = 64
BATCH = 4

# --- build model the same way the kernel does ---
model = qai.build(technique="transformer", task_type="causal_lm",
                  d_model=32, n_heads=4, n_layers=2, max_seq_len=BLOCK,
                  vocab_size=VOCAB, epochs=1, lr=6e-4, dropout=0.1)
tech = model.technique
tech._build_model(vocab_size=VOCAB)
print("net built:", type(tech.net).__name__,
      "params:", sum(p.numel() for p in tech.net.parameters()))

# --- fake packed blocks ---
rng = np.random.default_rng(0)
blocks = rng.integers(4, VOCAB, size=(16, BLOCK), dtype=np.uint16)

# --- one mini run_epoch (CPU path mirrors kernel: autocast cpu disabled) ---
DEVICE = "cpu"
net = tech.net
opt = torch.optim.AdamW(net.parameters(), lr=1e-3, betas=(0.9, 0.95))
for i in range(3):
    x = torch.from_numpy(blocks[i * BATCH:(i + 1) * BATCH].astype(np.int64))
    logits = net(x)
    loss = torch.nn.functional.cross_entropy(
        logits[:, :-1].reshape(-1, logits.shape[-1]).float(),
        x[:, 1:].reshape(-1))
    opt.zero_grad(set_to_none=True)
    loss.backward()
    torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
    opt.step()
print("loop OK, loss:", float(loss))

# --- heldout ppl ---
tech.net.eval()
with torch.no_grad():
    x = torch.from_numpy(blocks[0:1].astype(np.int64))
    lg = net(x)[0].float()
    logp = torch.log_softmax(lg[:-1], -1)
    tgt = x[0, 1:]
    nll = -logp[torch.arange(len(tgt)), tgt].sum().item()
print("ppl path OK:", float(np.exp(nll / len(tgt))))

# --- probe path (manual sampling loop) ---
ids = tok_probe = list(range(5, 25))
x = torch.tensor([ids])
with torch.no_grad():
    lg = net(x)[0][-1].float()
nid = int(torch.multinomial(torch.softmax(lg / 0.8, -1), 1))
print("probe step OK, next id:", nid)

# --- soup math ---
sd_pre = {k: v.detach().clone() for k, v in net.state_dict().items()}
for i in range(2):
    x = torch.from_numpy(blocks[i * BATCH:(i + 1) * BATCH].astype(np.int64))
    net(x)
    opt.zero_grad(); loss2 = net(x).float().sum() * 1e-6; loss2.backward(); opt.step()
sd_sft = {k: v.detach().clone() for k, v in net.state_dict().items()}
with torch.no_grad():
    avg = {k: 0.5 * sd_pre[k].float() + 0.5 * sd_sft[k].float() for k in sd_pre}
    net.load_state_dict(avg)
print("soup avg OK")

# --- _trained flag + generate gate ---
tech._trained = True
model.save("/tmp/smoke_v7.qmodel")
import os
print("saved:", os.path.getsize("/tmp/smoke_v7.qmodel"), "bytes")
m2 = qai.load_model("/tmp/smoke_v7.qmodel")
t2 = m2.technique
print("reloaded:", type(t2.net).__name__, "_trained:", getattr(t2, "_trained", None))
t2.tokenizer = None
_tok = BPETokenizerFast(vocab_size=VOCAB)
_tok.fit(["hello world test", "more filler text for the tokenizer"])
out = t2.generate("hello world test", max_new_tokens=6, tokenizer=_tok)
print("generate OK:", repr(out[:60]))
print("SMOKE PASS")
