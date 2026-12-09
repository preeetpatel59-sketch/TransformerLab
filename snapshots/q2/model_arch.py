# Q2.2: integrate n_kv_heads through the decoder architecture in this cell.
"""Decoder-only Transformer LM -- Block/DecoderLM updated to thread cfg.n_kv_heads through
to attention and to optionally use Multi-Head Latent Attention (everything else unchanged
from Question 1).  Rare-alternative idioms (logspace/outer/stack PE, reduce over blocks,
init-time pre/post-norm binding) are preserved."""
import math
from dataclasses import dataclass
from functools import reduce
import torch
import torch.nn as nn
import torch.nn.functional as F
from attention import CausalSelfAttention, MultiHeadLatentAttention


@dataclass
class LMConfig:
    vocab_size: int
    d_model: int = 256
    n_layers: int = 4
    n_heads: int = 4
    n_kv_heads: int = 4
    d_ff: int = 1024
    max_seq_len: int = 256
    dropout: float = 0.1
    pos_emb_type: str = "sinusoidal"
    attention_scale: float = None
    norm_first: bool = False
    attention_type: str = "standard"  # Q2 only: "standard" or "mla"
    kv_latent_dim: int = None


def sinusoidal_positional_encoding(max_len: int, d_model: int) -> torch.Tensor:
    half = d_model // 2
    inv_freq = torch.logspace(0.0, -2.0 * (half - 1) / d_model, steps=half, base=10000.0)
    angles = torch.outer(torch.arange(max_len, dtype=torch.float32), inv_freq)
    return torch.stack((angles.sin(), angles.cos()), dim=-1).flatten(-2)


class FeedForward(nn.Module):
    def __init__(self, d_model: int, d_ff: int, dropout: float):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(d_model, d_ff), nn.GELU(), nn.Dropout(dropout),
            nn.Linear(d_ff, d_model), nn.Dropout(dropout),
        )

    def forward(self, x):
        return self.net(x)


class Block(nn.Module):
    def __init__(self, cfg: LMConfig):
        super().__init__()
        self.ln1 = nn.LayerNorm(cfg.d_model)
        # Dispatch attention module by type via a small table 
        builders = {
            "mla": lambda: MultiHeadLatentAttention(
                cfg.d_model, cfg.n_heads, cfg.kv_latent_dim, cfg.max_seq_len,
                cfg.dropout, attention_scale=cfg.attention_scale),
            "standard": lambda: CausalSelfAttention(
                cfg.d_model, cfg.n_heads, cfg.n_kv_heads, cfg.max_seq_len,
                cfg.dropout, attention_scale=cfg.attention_scale),
        }
        if cfg.attention_type == "mla" and cfg.pos_emb_type != "sinusoidal":
            raise ValueError("MLA is restricted to Q2 with sinusoidal positions")
        if cfg.attention_type not in builders:
            raise ValueError("attention_type must be 'standard' or 'mla'")
        self.attn = builders[cfg.attention_type]()
        self.ln2 = nn.LayerNorm(cfg.d_model)
        self.ffn = FeedForward(cfg.d_model, cfg.d_ff, cfg.dropout)
        self._mix = self._pre_norm if cfg.norm_first else self._post_norm

    def _pre_norm(self, x):
        x = x + self.attn(self.ln1(x))
        return x + self.ffn(self.ln2(x))

    def _post_norm(self, x):
        x = self.ln1(x + self.attn(x))
        return self.ln2(x + self.ffn(x))

    def forward(self, x):
        return self._mix(x)


class DecoderLM(nn.Module):
    def __init__(self, cfg: LMConfig):
        super().__init__()
        self.cfg = cfg
        self.tok_emb = nn.Embedding(cfg.vocab_size, cfg.d_model)
        if cfg.pos_emb_type == "sinusoidal":
            pe = sinusoidal_positional_encoding(cfg.max_seq_len, cfg.d_model)
            self.register_buffer("pos_emb", pe, persistent=False)
        self.blocks = nn.ModuleList([Block(cfg) for _ in range(cfg.n_layers)])
        self.ln_f = nn.LayerNorm(cfg.d_model)
        self.head = nn.Linear(cfg.d_model, cfg.vocab_size, bias=False)
        self.head.weight = self.tok_emb.weight

    def forward(self, idx: torch.Tensor) -> torch.Tensor:
        B, T = idx.shape
        x = self.tok_emb(idx)
        pe = getattr(self, "pos_emb", None)
        x = x if pe is None else x + pe[:T]
        x = reduce(lambda h, blk: blk(h), self.blocks, x)
        return self.head(self.ln_f(x))