"""IDEC objective helpers: full-population DEC target and KL(P || Q).

The registered objective is ``L_total = L_rec + 0.1 * L_KL`` where
``L_KL = KL(P || Q)`` with P the detached sharpened target distribution and Q
the model Student-t soft assignment. Gradients flow through Q only.
"""

from __future__ import annotations

import torch
import torch.nn.functional as F

TARGET_EPS = 1e-12
KL_EPS = 1e-12


def compute_dec_target_distribution(
    q: torch.Tensor,
    *,
    eps: float = TARGET_EPS,
    detach: bool = True,
) -> torch.Tensor:
    """Compute the frequency-normalized DEC target from full-population q.

    Exact registered formula over the full eligible population:
    ``f_k = sum_i q_ik`` and
    ``p_ik = (q_ik^2 / f_k) / sum_j (q_ij^2 / f_j)``.
    Rows of P sum to one. The returned target is detached by default so it
    cannot receive gradients.
    """
    if not isinstance(q, torch.Tensor):
        raise TypeError("q must be a torch tensor.")
    if q.ndim != 2 or q.size(0) == 0 or q.size(1) == 0:
        raise ValueError("q must be a non-empty 2D tensor.")
    if not torch.isfinite(q).all():
        raise ValueError("q contains NaN or infinity.")
    q_values = q.clamp_min(0.0)
    frequencies = q_values.sum(dim=0, keepdim=True).clamp_min(eps)
    numerator = q_values.pow(2) / frequencies
    denominator = numerator.sum(dim=1, keepdim=True).clamp_min(eps)
    target = numerator / denominator
    if not torch.isfinite(target).all():
        raise FloatingPointError("Target distribution contains NaN or infinity.")
    return target.detach() if detach else target


def kl_divergence_pq(
    p: torch.Tensor,
    q: torch.Tensor,
    *,
    eps: float = KL_EPS,
    reduction: str = "batchmean",
) -> torch.Tensor:
    """Compute KL(P || Q) using PyTorch's log-input probability convention.

    PyTorch's ``F.kl_div(input, target)`` expects ``input`` to be
    log-probabilities (here ``log(Q)``) and ``target`` to be probabilities
    (here detached ``P``). With ``reduction='batchmean'`` the loss is the
    row-wise sum over clusters averaged over observations in the batch:
    ``(1 / B) * sum_i sum_k p_ik * (log(p_ik) - log(q_ik))``.
    Gradients flow through Q (input), never through P (target).
    """
    if not isinstance(p, torch.Tensor) or not isinstance(q, torch.Tensor):
        raise TypeError("p and q must be torch tensors.")
    if p.shape != q.shape:
        raise ValueError("p and q must have identical shapes.")
    if p.ndim != 2 or p.size(0) == 0 or p.size(1) == 0:
        raise ValueError("p and q must be non-empty 2D tensors.")
    if not (torch.isfinite(p).all() and torch.isfinite(q).all()):
        raise ValueError("p and q must contain only finite values.")
    if (p < 0).any() or (q < 0).any():
        raise ValueError("p and q must be non-negative probabilities.")
    if reduction not in {"batchmean", "none", "sum", "mean"}:
        raise ValueError(f"Unsupported KL reduction: {reduction!r}.")
    p_detached = p.detach()
    log_q = torch.log(q.clamp_min(eps))
    return F.kl_div(log_q, p_detached, reduction=reduction)
