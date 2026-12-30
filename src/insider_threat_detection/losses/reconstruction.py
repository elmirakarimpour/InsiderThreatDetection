from __future__ import annotations

from collections.abc import Sequence

import torch
import torch.nn.functional as F

DAY_MASK_INVALID = 0
DAY_MASK_INACTIVE = 1
DAY_MASK_ACTIVE = 2
DAY_WEIGHT_BY_CODE = (0.0, 0.25, 1.0)
EXPECTED_GROUP_COUNT = 7
SCORE_1_LIMITATION = (
    "Score 1 measures reconstruction deviation on active days only. "
    "It does not directly score inactivity."
)


def _validate_tensor_inputs(
    reconstruction: torch.Tensor,
    target: torch.Tensor,
    group_feature_indices: Sequence[Sequence[int]],
) -> tuple[tuple[int, ...], list[torch.Tensor]]:
    if not isinstance(reconstruction, torch.Tensor) or not isinstance(
        target, torch.Tensor
    ):
        raise TypeError("reconstruction and target must be torch tensors.")
    if reconstruction.ndim != 3:
        raise ValueError(
            "reconstruction and target must have shape (batch, days, features)."
        )
    if reconstruction.shape != target.shape:
        raise ValueError(
            "reconstruction and target shapes must match; got "
            f"{tuple(reconstruction.shape)} and {tuple(target.shape)}."
        )
    if len(group_feature_indices) != EXPECTED_GROUP_COUNT:
        raise ValueError(
            f"Expected exactly {EXPECTED_GROUP_COUNT} behavioral groups; "
            f"got {len(group_feature_indices)}."
        )
    feature_count = reconstruction.shape[-1]
    seen: set[int] = set()
    prepared: list[torch.Tensor] = []
    for group_position, raw_indices in enumerate(group_feature_indices):
        if isinstance(raw_indices, torch.Tensor):
            if raw_indices.ndim != 1 or raw_indices.numel() == 0:
                raise ValueError(
                    f"Behavioral group {group_position} must contain at least one "
                    "feature."
                )
            index_values = [
                int(value) for value in raw_indices.detach().cpu().tolist()
            ]
        else:
            index_values = [int(value) for value in raw_indices]
            if not index_values:
                raise ValueError(
                    f"Behavioral group {group_position} must contain at least one "
                    "feature."
                )
        if (
            min(index_values) < 0
            or max(index_values) >= feature_count
        ):
            raise ValueError(
                f"Behavioral group {group_position} contains an out-of-range feature "
                f"index for feature dimension {feature_count}."
            )
        if len(set(index_values)) != len(index_values):
            raise ValueError(
                f"Behavioral group {group_position} contains duplicate feature indices."
            )
        overlap = seen.intersection(index_values)
        if overlap:
            raise ValueError(
                "Behavioral groups must be disjoint; overlapping indices: "
                f"{sorted(overlap)}."
            )
        seen.update(index_values)
        prepared.append(
            torch.as_tensor(
                index_values,
                dtype=torch.long,
                device=reconstruction.device,
            )
        )
    return tuple(reconstruction.shape), prepared


def _validate_day_mask(
    day_mask: torch.Tensor,
    reconstruction: torch.Tensor,
) -> torch.Tensor:
    if not isinstance(day_mask, torch.Tensor):
        raise TypeError("day_mask must be a torch tensor.")
    expected_shape = reconstruction.shape[:2]
    if tuple(day_mask.shape) != expected_shape:
        raise ValueError(
            "day_mask shape must match reconstruction batch and day dimensions; "
            f"expected {expected_shape}, got {tuple(day_mask.shape)}."
        )
    if day_mask.is_floating_point() or day_mask.is_complex():
        raise ValueError("day_mask must contain integer day-status codes.")
    codes = day_mask.to(dtype=torch.long)
    if codes.numel() and (
        bool((codes < DAY_MASK_INVALID).any().item())
        or bool((codes > DAY_MASK_ACTIVE).any().item())
    ):
        raise ValueError("day_mask contains codes outside the frozen set {0, 1, 2}.")
    return codes


def group_balanced_huber_error_per_day(
    reconstruction: torch.Tensor,
    target: torch.Tensor,
    group_feature_indices: Sequence[Sequence[int]],
    *,
    delta: float = 1.0,
) -> torch.Tensor:
    """Return per-window/day group-balanced unreduced Huber error.

    Context features are never passed to this function: only the explicit
    seven behavioral groups contribute. Each group is averaged over its own
    members, then the seven group means are averaged with equal weight.
    """
    if delta <= 0:
        raise ValueError("Huber delta must be positive.")
    _, prepared_groups = _validate_tensor_inputs(
        reconstruction,
        target,
        group_feature_indices,
    )
    elementwise = F.huber_loss(
        reconstruction,
        target,
        delta=float(delta),
        reduction="none",
    )
    group_errors = [
        elementwise.index_select(-1, indices).mean(dim=-1)
        for indices in prepared_groups
    ]
    return torch.stack(group_errors, dim=-1).mean(dim=-1)


def group_balanced_huber_weighted_terms(
    reconstruction: torch.Tensor,
    target: torch.Tensor,
    day_mask: torch.Tensor,
    group_feature_indices: Sequence[Sequence[int]],
    *,
    delta: float = 1.0,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Return numerator and denominator for the frozen weighted loss.

    ``L = sum(w[b,t] * e[b,t]) / sum(w[b,t])`` with day-mask weights
    ``{0: 0.0, 1: 0.25, 2: 1.0}``. The caller decides how to handle a zero
    denominator; ``group_balanced_huber_loss`` raises a clear error.
    """
    codes = _validate_day_mask(day_mask, reconstruction)
    per_day_error = group_balanced_huber_error_per_day(
        reconstruction,
        target,
        group_feature_indices,
        delta=delta,
    )
    weight_table = torch.tensor(
        DAY_WEIGHT_BY_CODE,
        dtype=per_day_error.dtype,
        device=per_day_error.device,
    )
    weights = weight_table[codes]
    numerator = (weights * per_day_error).sum()
    denominator = weights.sum()
    return numerator, denominator


def group_balanced_huber_loss(
    reconstruction: torch.Tensor,
    target: torch.Tensor,
    day_mask: torch.Tensor,
    group_feature_indices: Sequence[Sequence[int]],
    *,
    delta: float = 1.0,
    return_denominator: bool = False,
) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
    """Compute the frozen group-balanced, day-weighted Huber loss."""
    numerator, denominator = group_balanced_huber_weighted_terms(
        reconstruction,
        target,
        day_mask,
        group_feature_indices,
        delta=delta,
    )
    if float(denominator.detach().item()) <= 0.0:
        raise ValueError(
            "Group-balanced Huber loss denominator is zero: the batch has no "
            "observed active or zero-activity days with positive day weight."
        )
    loss = numerator / denominator
    if return_denominator:
        return loss, denominator
    return loss


def score1_from_reconstruction(
    reconstruction: torch.Tensor,
    target: torch.Tensor,
    day_mask: torch.Tensor,
    group_feature_indices: Sequence[Sequence[int]],
    *,
    delta: float = 1.0,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Compute final-day Score 1 and its availability flag.

    Score 1 is the group-balanced Huber reconstruction error on the final day.
    It is defined only when the final day is active (mask code 2). Inactive
    (code 1) and invalid/unavailable (code 0) final days return NaN and
    ``available=False``. Inactive days are never zero-filled.
    """
    codes = _validate_day_mask(day_mask, reconstruction)
    per_day_error = group_balanced_huber_error_per_day(
        reconstruction,
        target,
        group_feature_indices,
        delta=delta,
    )
    final_day_error = per_day_error[:, -1]
    active = codes[:, -1] == DAY_MASK_ACTIVE
    unavailable_value = torch.full_like(final_day_error, float("nan"))
    scores = torch.where(active, final_day_error, unavailable_value)
    return scores, active


def seven_day_weighted_diagnostic(
    reconstruction: torch.Tensor,
    target: torch.Tensor,
    day_mask: torch.Tensor,
    group_feature_indices: Sequence[Sequence[int]],
    *,
    delta: float = 1.0,
) -> torch.Tensor:
    """Return a separate per-window seven-day weighted diagnostic.

    This helper is deliberately NOT Score 1. Windows with zero total day
    weight receive NaN; inactive days are never silently relabeled as active.
    """
    codes = _validate_day_mask(day_mask, reconstruction)
    per_day_error = group_balanced_huber_error_per_day(
        reconstruction,
        target,
        group_feature_indices,
        delta=delta,
    )
    weight_table = torch.tensor(
        DAY_WEIGHT_BY_CODE,
        dtype=per_day_error.dtype,
        device=per_day_error.device,
    )
    weights = weight_table[codes]
    denominator = weights.sum(dim=-1)
    numerator = (weights * per_day_error).sum(dim=-1)
    safe_denominator = torch.where(
        denominator > 0,
        denominator,
        torch.ones_like(denominator),
    )
    weighted = numerator / safe_denominator
    return torch.where(
        denominator > 0,
        weighted,
        torch.full_like(weighted, float("nan")),
    )
