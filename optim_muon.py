# Q4.1: complete Newton--Schulz orthogonalization and the Muon optimizer step in this cell.
from functools import reduce
import torch


@torch.no_grad()
def newton_schulz_orthogonalize(G: torch.Tensor, steps: int = 5, eps: float = 1e-7) -> torch.Tensor:
    """Push the singular values of a 2D matrix G toward 1 (orthogonalize) using a few
    quintic Newton-Schulz iterations -- only matmuls, no SVD / inverse.

        X_0 = G / ||G||_F
        X_{k+1} = a*X + b*(X X^T) X + c*(X X^T)^2 X,   a,b,c = 3.4445, -4.7750, 2.0315
    """
    assert G.ndim == 2
    a, b, c = 3.4445, -4.7750, 2.0315
    X = G / (G.norm() + eps)
    transposed = G.size(0) > G.size(1)
    if transposed:
        X = X.T  # operate on the wide orientation; transpose back at the end

    def _iterate(M, _):
        gram = M @ M.T
        return a * M + b * (gram @ M) + c * (gram @ gram @ M)

    X = reduce(_iterate, range(steps), X)
    return X.T if transposed else X


class Muon(torch.optim.Optimizer):
    def __init__(self, params, lr: float = 0.02, momentum: float = 0.95, ns_steps: int = 5):
        defaults = dict(lr=lr, momentum=momentum, ns_steps=ns_steps)
        super().__init__(params, defaults)

    @torch.no_grad()
    def step(self):
        for group in self.param_groups:
            lr, momentum, ns_steps = group["lr"], group["momentum"], group["ns_steps"]
            for p in group["params"]:
                if p.grad is None:
                    continue
                assert p.ndim == 2, "Muon is only defined for 2D weight matrices here"
                state = self.state[p]
                buf = state.setdefault("momentum_buffer", torch.zeros_like(p.grad))
                # 1) momentum:   buf <- momentum*buf + g
                buf.mul_(momentum).add_(p.grad)
                # 2) orthogonalize the buffer
                update = newton_schulz_orthogonalize(buf, steps=ns_steps)
                # 3) scale by sqrt(max(1, rows/cols)) to normalize the update magnitude
                scale = (max(1.0, p.size(0) / p.size(1))) ** 0.5
                # 4) descend:  p <- p - lr*scale*update
                p.add_(update, alpha=-lr * scale)
