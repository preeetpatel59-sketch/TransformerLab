# Q1.1: complete the manual causal multi-head self-attention implementation in this cell.
import math
import torch
import torch.nn as nn
import torch.nn.functional as F

_MASK_FILL = torch.finfo(torch.float32).min


class CausalSelfAttention(nn.Module):
    def __init__(self, d_model: int, n_heads: int, max_seq_len: int, dropout: float = 0.0, attention_scale=None):
        super().__init__()
        assert d_model % n_heads == 0
        self.n_heads = n_heads
        self.d_head = d_model // n_heads
       
        self.attention_scale = (1.0 / math.sqrt(self.d_head)) if attention_scale is None else float(attention_scale)

        
        self.q_proj = nn.Linear(d_model, d_model, bias=False)
        self.k_proj = nn.Linear(d_model, d_model, bias=False)
        self.v_proj = nn.Linear(d_model, d_model, bias=False)
        self.out_proj = nn.Linear(d_model, d_model, bias=False)

        self.attn_dropout = nn.Dropout(dropout)
        self.resid_dropout = nn.Dropout(dropout)

        
        mask = torch.ones(max_seq_len, max_seq_len, dtype=torch.bool).tril()
        self.register_buffer("causal_mask", mask, persistent=False)

    def _split_heads(self, t):
       
        return torch.movedim(t.unflatten(-1, (self.n_heads, self.d_head)), 1, 2)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """x: (B, T, d_model) -> (B, T, d_model)"""
        B, T, C = x.shape
        q = self._split_heads(self.q_proj(x))  
        k = self._split_heads(self.k_proj(x))
        v = self._split_heads(self.v_proj(x))

        scores = (q @ k.transpose(-2, -1)) * self.attention_scale   
        allowed = self.causal_mask[:T, :T]
        scores = torch.where(allowed, scores, scores.new_full((), _MASK_FILL))
        weights = self.attn_dropout(torch.softmax(scores, dim=-1))
        context = weights @ v                                        

        merged = torch.movedim(context, 1, 2).flatten(-2)           
        return self.resid_dropout(self.out_proj(merged))