# Q3.1: complete the RoPE cache / rotate-half / apply-RoPE implementation in this cell.

import torch


def build_rope_cache(max_seq_len: int, d_head: int, base: float = 10000.0):
    assert d_head % 2 == 0, "RoPE requires an even head dimension"
    half = d_head // 2

   
    exponents_end = -2.0 * (half - 1) / d_head
    inv_freq = torch.logspace(0.0, exponents_end, steps=half, base=base, dtype=torch.float32)

    positions = torch.arange(max_seq_len, dtype=torch.float32)
    freqs = torch.outer(positions, inv_freq)          # (T, d_head/2)
    angles = torch.cat((freqs, freqs), dim=-1)         # (T, d_head), split-half layout
    return angles.cos(), angles.sin()


def rotate_half(x: torch.Tensor) -> torch.Tensor:
    x1, x2 = torch.tensor_split(x, 2, dim=-1)
    return torch.cat((-x2, x1), dim=-1)


def apply_rope(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    cos = cos.unsqueeze(0).unsqueeze(0)  # (1, 1, T, d_head)
    sin = sin.unsqueeze(0).unsqueeze(0)
    return torch.addcmul(x * cos, rotate_half(x), sin)
