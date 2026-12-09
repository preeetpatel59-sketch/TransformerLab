# Q2.1: complete the MHA/GQA/MQA attention implementation in this cell.
"""Attention supporting MHA / MQA / GQA via n_kv_heads, plus Multi-Head Latent Attention
(joint low-rank KV compression).  All arithmetic is manual (no nn.MultiheadAttention /
scaled_dot_product_attention / nn.Transformer*).

"""
import math
import torch
import torch.nn as nn
import torch.nn.functional as F

_MASK_FILL = torch.finfo(torch.float32).min


def _causal_scaled_attention(q, k, v, scale, allowed, attn_dropout):
    """Shared causal scaled-dot-product core.  q:(B,H,T,d), k/v:(B,H,T,d) -> (B,H,T,d)."""
    scores = (q @ k.transpose(-2, -1)) * scale
    scores = torch.where(allowed, scores, scores.new_full((), _MASK_FILL))
    return attn_dropout(torch.softmax(scores, dim=-1)) @ v


class CausalSelfAttention(nn.Module):
    def __init__(self, d_model: int, n_heads: int, n_kv_heads: int, max_seq_len: int,
                 dropout: float = 0.0, attention_scale=None):
        super().__init__()
        assert d_model % n_heads == 0
        assert n_heads % n_kv_heads == 0, "n_heads must be divisible by n_kv_heads"
        self.n_heads = n_heads
        self.n_kv_heads = n_kv_heads
        self.n_rep = n_heads // n_kv_heads
        self.d_head = d_model // n_heads
        self.attention_scale = (1.0 / math.sqrt(self.d_head)) if attention_scale is None else float(attention_scale)

        # q keeps one projection per query head; k/v are SMALLER when n_kv_heads < n_heads.
        self.q_proj = nn.Linear(d_model, n_heads * self.d_head, bias=False)
        self.k_proj = nn.Linear(d_model, n_kv_heads * self.d_head, bias=False)
        self.v_proj = nn.Linear(d_model, n_kv_heads * self.d_head, bias=False)
        self.out_proj = nn.Linear(n_heads * self.d_head, d_model, bias=False)

        self.attn_dropout = nn.Dropout(dropout)
        self.resid_dropout = nn.Dropout(dropout)
        mask = torch.ones(max_seq_len, max_seq_len, dtype=torch.bool).tril()
        self.register_buffer("causal_mask", mask, persistent=False)

    def _split_heads(self, t, n):
        return torch.movedim(t.unflatten(-1, (n, self.d_head)), 1, 2)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, T, C = x.shape
        q = self._split_heads(self.q_proj(x), self.n_heads)     # (B, H,   T, d_head)
        k = self._split_heads(self.k_proj(x), self.n_kv_heads)  # (B, Hkv, T, d_head)
        v = self._split_heads(self.v_proj(x), self.n_kv_heads)

        if self.n_rep > 1:
            shape = (B, self.n_kv_heads, self.n_rep, T, self.d_head)
            k = k.unsqueeze(2).expand(shape).reshape(B, self.n_heads, T, self.d_head)
            v = v.unsqueeze(2).expand(shape).reshape(B, self.n_heads, T, self.d_head)

        allowed = self.causal_mask[:T, :T]
        context = _causal_scaled_attention(q, k, v, self.attention_scale, allowed, self.attn_dropout)
        merged = torch.movedim(context, 1, 2).flatten(-2)       # (B, T, C)
        return self.resid_dropout(self.out_proj(merged))


class MultiHeadLatentAttention(nn.Module):
    """Q2-only joint low-rank KV compression with direct queries (DeepSeek-V2 style).

        C = X W_D            (B, T, r)        -- one shared latent for both K and V
        Q = X W_Q            (B, T, D)
        K = C W_UK           (B, T, D)
        V = C W_UV           (B, T, D)
    then standard per-head causal scaled-dot-product attention and output projection.
    No positional information is injected here (Q2 uses sinusoidal PE at the input).
    """

    def __init__(self, d_model, n_heads, kv_latent_dim, max_seq_len,
                 dropout=0.0, attention_scale=None):
        super().__init__()
        assert d_model % n_heads == 0, "d_model must be divisible by n_heads"
        assert 0 < kv_latent_dim < d_model, "require 0 < kv_latent_dim < d_model"
        self.n_heads = n_heads
        self.d_head = d_model // n_heads
        self.kv_latent_dim = kv_latent_dim
        self.attention_scale = (1.0 / math.sqrt(self.d_head)) if attention_scale is None else float(attention_scale)

        self.q_proj = nn.Linear(d_model, d_model, bias=False)              # D -> D
        self.kv_down_proj = nn.Linear(d_model, kv_latent_dim, bias=False)  # D -> r (shared)
        self.k_up_proj = nn.Linear(kv_latent_dim, d_model, bias=False)     # r -> D
        self.v_up_proj = nn.Linear(kv_latent_dim, d_model, bias=False)     # r -> D
        self.out_proj = nn.Linear(d_model, d_model, bias=False)            # D -> D

        self.attn_dropout = nn.Dropout(dropout)
        self.resid_dropout = nn.Dropout(dropout)
        mask = torch.ones(max_seq_len, max_seq_len, dtype=torch.bool).tril()
        self.register_buffer("causal_mask", mask, persistent=False)

    def _split_heads(self, t):
        return torch.movedim(t.unflatten(-1, (self.n_heads, self.d_head)), 1, 2)

    def forward(self, x):
        B, T, C = x.shape
        latent = self.kv_down_proj(x)                       # (B, T, r) -- compress once
        q = self._split_heads(self.q_proj(x))               # (B, H, T, d_head)
        k = self._split_heads(self.k_up_proj(latent))       # reconstruct K per head
        v = self._split_heads(self.v_up_proj(latent))       

        allowed = self.causal_mask[:T, :T]
        context = _causal_scaled_attention(q, k, v, self.attention_scale, allowed, self.attn_dropout)
        merged = torch.movedim(context, 1, 2).flatten(-2)
        return self.resid_dropout(self.out_proj(merged))