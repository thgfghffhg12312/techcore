#!/usr/bin/env python3
"""
PyTorch reference for the TechCore engine.

Builds the exact architecture implemented in techcore-engine
(pre-RMSNorm, half-split RoPE, GQA, SwiGLU, tied LM head), saves:

  * test.safetensors        -- float32 weights
  * expected_logits.json    -- last-position logits for tokens [1, 42, 7]

Tensor names match the .tc4 layout expected by the engine:
  embed_tokens.weight, layers.{i}.ln1.weight, layers.{i}.wq.weight,
  ..., layers.{i}.w3.weight, ln_final.weight

Mini config: d_model=128, n_layers=2, n_heads=4, n_kv_heads=2,
             d_ff=256, vocab=512
"""

import json
import math

import torch
import torch.nn as nn
import torch.nn.functional as F

# ---- mini config (must match ModelConfig::mini() in techcore-common) -------
D_MODEL = 128
N_LAYERS = 2
N_HEADS = 4
N_KV_HEADS = 2
D_FF = 256
VOCAB = 512
ROPE_THETA = 100_000.0
EPS = 1e-5
HEAD_DIM = D_MODEL // N_HEADS          # 32
KV_DIM = N_KV_HEADS * HEAD_DIM         # 64
N_GROUPS = N_HEADS // N_KV_HEADS       # 2

TOKENS = [1, 42, 7]


def rmsnorm(x: torch.Tensor, weight: torch.Tensor) -> torch.Tensor:
    # identical to kernels::rmsnorm: mean + eps INSIDE the sqrt
    return x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + EPS) * weight


def rope_vec(x: torch.Tensor, pos: int, theta: float) -> torch.Tensor:
    """Half-split RoPE on a single head vector of size HEAD_DIM."""
    d = x.shape[-1]
    half = d // 2
    i = torch.arange(half, dtype=torch.float32, device=x.device)
    freq = pos * torch.pow(torch.tensor(theta, dtype=torch.float32, device=x.device),
                           -2.0 * i / d)
    cos, sin = freq.cos(), freq.sin()
    x0, x1 = x[..., :half], x[..., half:]
    return torch.cat([x0 * cos - x1 * sin, x0 * sin + x1 * cos], dim=-1)


class Layer(nn.Module):
    def __init__(self):
        super().__init__()
        self.ln1 = nn.Parameter(torch.ones(D_MODEL))
        self.wq = nn.Linear(D_MODEL, D_MODEL, bias=False)
        self.wk = nn.Linear(D_MODEL, KV_DIM, bias=False)
        self.wv = nn.Linear(D_MODEL, KV_DIM, bias=False)
        self.wo = nn.Linear(D_MODEL, D_MODEL, bias=False)
        self.ln2 = nn.Parameter(torch.ones(D_MODEL))
        self.w1 = nn.Linear(D_MODEL, D_FF, bias=False)   # gate
        self.w3 = nn.Linear(D_MODEL, D_FF, bias=False)   # up
        self.w2 = nn.Linear(D_FF, D_MODEL, bias=False)   # down

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        T = x.shape[0]

        # ---- attention (pre-norm) ----
        h = rmsnorm(x, self.ln1)
        q = self.wq(h).view(T, N_HEADS, HEAD_DIM)        # [T, H, hd]
        k = self.wk(h).view(T, N_KV_HEADS, HEAD_DIM)
        v = self.wv(h).view(T, N_KV_HEADS, HEAD_DIM)

        # RoPE per position per head
        q = torch.stack([rope_vec(q[t], t, ROPE_THETA) for t in range(T)])
        k = torch.stack([rope_vec(k[t], t, ROPE_THETA) for t in range(T)])

        # GQA: expand KV heads -> query heads
        k = k.repeat_interleave(N_GROUPS, dim=1)         # [T, H, hd]
        v = v.repeat_interleave(N_GROUPS, dim=1)

        # [T, H, hd] -> [H, T, hd] so scores are [H, T, T]
        q = q.permute(1, 0, 2)
        k = k.permute(1, 0, 2)
        v = v.permute(1, 0, 2)

        # scaled dot-product with causal mask
        scores = torch.matmul(q, k.transpose(1, 2)) / math.sqrt(HEAD_DIM)  # [H, T, T]
        mask = torch.triu(torch.ones(T, T, dtype=torch.bool), diagonal=1)
        scores = scores.masked_fill(mask.unsqueeze(0), float("-inf"))
        attn = F.softmax(scores, dim=-1)                 # [H, T, T]

        ctx = torch.matmul(attn, v)                      # [H, T, hd]
        ctx = ctx.permute(1, 0, 2).reshape(T, D_MODEL)
        x = x + self.wo(ctx)

        # ---- SwiGLU FFN (pre-norm) ----
        h = rmsnorm(x, self.ln2)
        x = x + self.w2(F.silu(self.w1(h)) * self.w3(h))
        return x


class TechCoreMini(nn.Module):
    def __init__(self):
        super().__init__()
        self.embed_tokens = nn.Embedding(VOCAB, D_MODEL)
        self.layers = nn.ModuleList([Layer() for _ in range(N_LAYERS)])
        self.ln_final = nn.Parameter(torch.ones(D_MODEL))

    def forward(self, tokens: torch.Tensor) -> torch.Tensor:
        x = self.embed_tokens(tokens)                    # [T, D]
        for layer in self.layers:
            x = layer(x)
        x = rmsnorm(x, self.ln_final)
        # tied LM head
        return torch.matmul(x, self.embed_tokens.weight.t())  # [T, VOCAB]


def main():
    torch.manual_seed(42)
    model = TechCoreMini().float()

    tokens = torch.tensor(TOKENS, dtype=torch.long)
    with torch.no_grad():
        logits = model(tokens)                          # [3, VOCAB]

    # ---- save weights ------------------------------------------------------
    # nn.Parameter attrs are stored without ".weight"; rename to match
    # the tensor names the engine looks up in .tc4
    def fix(name: str) -> str:
        if name == "ln_final":
            return "ln_final.weight"
        if name.endswith(".ln1"):
            return name + ".weight"
        if name.endswith(".ln2"):
            return name + ".weight"
        return name

    state = {fix(k): v.contiguous() for k, v in model.state_dict().items()}
    from safetensors.torch import save_file
    save_file(state, "test.safetensors")

    # ---- save reference logits (last position) ----------------------------
    last = logits[-1].tolist()
    with open("expected_logits.json", "w") as f:
        json.dump(last, f)

    print(f"saved test.safetensors ({len(state)} tensors)")
    print(f"saved expected_logits.json ({len(last)} values)")
    print(f"logits[0:5] = {[round(v, 6) for v in last[:5]]}")


if __name__ == "__main__":
    main()
