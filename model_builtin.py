# Q5.1: complete the built-in causal decoder implementation in this cell.
import math
from dataclasses import dataclass
import torch
import torch.nn as nn


@dataclass
class BuiltinLMConfig:
    vocab_size: int
    d_model: int = 256
    n_layers: int = 4
    n_heads: int = 4
    d_ff: int = 1024
    max_seq_len: int = 256
    dropout: float = 0.1
    norm_first: bool = False


def sinusoidal_positional_encoding(max_len: int, d_model: int) -> torch.Tensor:
    half = d_model // 2
    inv_freq = torch.logspace(0.0, -2.0 * (half - 1) / d_model, steps=half, base=10000.0)
    angles = torch.outer(torch.arange(max_len, dtype=torch.float32), inv_freq)
    return torch.stack((angles.sin(), angles.cos()), dim=-1).flatten(-2)


class BuiltinDecoderLM(nn.Module):
    """GPT-style decoder-only LM on nn.TransformerEncoder + a causal mask.
    The autograder imports this class directly for Question 5 -- do not rename it."""

    def __init__(self, cfg: BuiltinLMConfig):
        super().__init__()
        self.cfg = cfg
        self.tok_emb = nn.Embedding(cfg.vocab_size, cfg.d_model)
        pe = sinusoidal_positional_encoding(cfg.max_seq_len, cfg.d_model)
        self.register_buffer("pos_emb", pe, persistent=False)

        layer = nn.TransformerEncoderLayer(
            d_model=cfg.d_model, nhead=cfg.n_heads, dim_feedforward=cfg.d_ff,
            dropout=cfg.dropout, activation="gelu", batch_first=True,
            norm_first=cfg.norm_first,
        )
        self.encoder = nn.TransformerEncoder(layer, num_layers=cfg.n_layers)

        self.ln_f = nn.LayerNorm(cfg.d_model)
        self.head = nn.Linear(cfg.d_model, cfg.vocab_size, bias=False)
        self.head.weight = self.tok_emb.weight

    def forward(self, idx: torch.Tensor) -> torch.Tensor:
        B, T = idx.shape
        x = self.tok_emb(idx) + self.pos_emb[:T].unsqueeze(0)
        # Float causal mask: 0 where attention is allowed, -inf above the diagonal.
        causal_mask = nn.Transformer.generate_square_subsequent_mask(T, device=x.device)
        x = self.encoder(x, mask=causal_mask)
        return self.head(self.ln_f(x))
