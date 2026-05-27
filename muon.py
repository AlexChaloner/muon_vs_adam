# Muon optimizer — adapted from Keller Jordan's modded-nanogpt
# https://github.com/KellerJordan/modded-nanogpt
#
# Muon applies to 2D weight matrices only (including conv weights flattened to 2D).
# All other params (biases, BN/LN scale+shift, classifier head, embeddings) must be
# passed via adamw_params and will be updated with the inner AdamW.

import torch
from torch import Tensor


def zeropower_via_newtonschulz5(G: Tensor, steps: int = 5, eps: float = 1e-7) -> Tensor:
    """Newton-Schulz iteration to compute the zeroth power / orthogonalization of G."""
    assert G.ndim == 2
    a, b, c = (3.4445, -4.7750, 2.0315)
    X = G.bfloat16()
    if G.size(0) > G.size(1):
        X = X.T
    # Ensure spectral norm <= 1
    X = X / (X.norm() + eps)
    for _ in range(steps):
        A = X @ X.T
        X = a * X + b * (A @ X) + c * (A @ A @ X)
    if G.size(0) > G.size(1):
        X = X.T
    return X.to(G.dtype)


class Muon(torch.optim.Optimizer):
    """
    Muon — MomentUm Orthogonalized by Newton-schulz.

    Muon runs standard SGD-momentum on the parameters, then orthogonalizes the
    update via Newton-Schulz before applying it. This yields an approximately
    steepest-descent update under the spectral norm.

    Params:
        muon_params  — 2D weight tensors (hidden linear / conv, reshaped 2D)
        lr           — Muon learning rate (default 0.02; typically 10-50x Adam's)
        momentum     — SGD momentum (default 0.95)
        nesterov     — Use Nesterov momentum (default True)
        ns_steps     — Newton-Schulz iterations (default 5)
        adamw_params — Everything else: biases, BN/LN, head, embeddings
        adamw_lr     — AdamW learning rate (default 3e-4)
        adamw_betas  — AdamW betas (default (0.95, 0.95))
        adamw_eps    — AdamW eps (default 1e-8)
        adamw_wd     — AdamW weight decay (default 0.01)
    """

    def __init__(
        self,
        muon_params,
        lr: float = 0.02,
        momentum: float = 0.95,
        nesterov: bool = True,
        ns_steps: int = 5,
        adamw_params=None,
        adamw_lr: float = 3e-4,
        adamw_betas: tuple[float, float] = (0.95, 0.95),
        adamw_eps: float = 1e-8,
        adamw_wd: float = 0.01,
    ):
        muon_params = list(muon_params)
        defaults = dict(
            lr=lr,
            momentum=momentum,
            nesterov=nesterov,
            ns_steps=ns_steps,
            use_muon=True,
        )
        param_groups = [dict(params=muon_params, use_muon=True)]
        if adamw_params is not None:
            adamw_params = list(adamw_params)
            if adamw_params:
                param_groups.append(dict(
                    params=adamw_params,
                    use_muon=False,
                    lr=adamw_lr,
                    betas=adamw_betas,
                    eps=adamw_eps,
                    weight_decay=adamw_wd,
                ))
        super().__init__(param_groups, defaults)

    @torch.no_grad()
    def step(self):
        for group in self.param_groups:
            if group.get("use_muon", True):
                self._muon_step(group)
            else:
                self._adamw_step(group)

    def _muon_step(self, group):
        lr = group["lr"]
        momentum = group["momentum"]
        nesterov = group["nesterov"]
        ns_steps = group["ns_steps"]

        for p in group["params"]:
            if p.grad is None:
                continue
            g = p.grad
            state = self.state[p]
            if "momentum_buffer" not in state:
                state["momentum_buffer"] = torch.zeros_like(g)
            buf = state["momentum_buffer"]
            buf.mul_(momentum).add_(g)
            # Nesterov: look ahead by one momentum step
            g = g.add(buf, alpha=momentum) if nesterov else buf.clone()

            # Flatten to 2D, orthogonalize, reshape back
            shape = g.shape
            g_2d = g.view(g.size(0), -1)
            g_ortho = zeropower_via_newtonschulz5(g_2d, steps=ns_steps)
            # Scale to maintain consistent update norm across matrix shapes
            scale = max(1.0, g_2d.size(0) / g_2d.size(1)) ** 0.5
            p.data.add_(g_ortho.view(shape) * scale, alpha=-lr)

    def _adamw_step(self, group):
        betas = group["betas"]
        eps = group["eps"]
        lr = group["lr"]
        wd = group["weight_decay"]

        for p in group["params"]:
            if p.grad is None:
                continue
            g = p.grad
            state = self.state[p]
            if "step" not in state:
                state["step"] = 0
                state["exp_avg"] = torch.zeros_like(p)
                state["exp_avg_sq"] = torch.zeros_like(p)
            state["step"] += 1
            exp_avg, exp_avg_sq = state["exp_avg"], state["exp_avg_sq"]
            exp_avg.mul_(betas[0]).add_(g, alpha=1 - betas[0])
            exp_avg_sq.mul_(betas[1]).addcmul_(g, g, value=1 - betas[1])
            bc1 = 1 - betas[0] ** state["step"]
            bc2 = 1 - betas[1] ** state["step"]
            step_size = lr * (bc2 ** 0.5) / bc1
            if wd > 0:
                p.data.mul_(1 - lr * wd)
            p.data.addcdiv_(exp_avg, exp_avg_sq.sqrt().add_(eps), value=-step_size)
