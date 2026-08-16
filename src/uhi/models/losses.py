"""Loss terms for the physics-informed network.

Three ideas, in descending order of how much they matter.

**Gradient matching (``physics_gradient_loss``).** The energy balance yields
exact partial derivatives of surface temperature with respect to albedo and
emissivity at each pixel (decision D5). Those are the levers cool roofs and cool
pavements actually pull, so the network is trained to reproduce them. This is a
much stronger statement than matching a predicted temperature: it constrains how
the model *responds to change*, which is the only thing a scenario ever asks it.

**Monotonicity (``monotonicity_loss``).** Sign constraints on the remaining
drivers, enforced through input gradients. This exists because observational
data alone teaches the wrong lesson: in Chennai, as in most cities, vegetation
co-varies with affluent low-density neighbourhoods, so an unconstrained model
can conclude that planting trees warms the city and will then happily recommend
removing them. The constraint encodes physics the data cannot.

**Smoothness (``smoothness_loss``).** A light penalty on curvature, to keep
extrapolation into unobserved feature combinations from going wild — scenarios
routinely ask about combinations the city does not currently contain.
"""

from __future__ import annotations

import torch
import torch.nn.functional as F

#: Config keyword -> required sign of d(LST)/d(feature).
SIGN = {"negative": -1.0, "positive": 1.0}


def input_gradients(
    prediction: torch.Tensor, inputs: torch.Tensor, create_graph: bool = True
) -> torch.Tensor:
    """d(prediction)/d(inputs) for a batch, shape ``(batch, n_features)``."""
    (grads,) = torch.autograd.grad(
        outputs=prediction,
        inputs=inputs,
        grad_outputs=torch.ones_like(prediction),
        create_graph=create_graph,
        retain_graph=True,
    )
    return grads


def data_loss(prediction: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    """Huber loss on temperature.

    Huber rather than MSE because residual cloud edges and sensor artefacts
    produce a small population of extreme outliers, and squared error would let
    those dominate the gradient.
    """
    return F.huber_loss(prediction.squeeze(-1), target.squeeze(-1), delta=2.0)


def physics_gradient_loss(
    grads: torch.Tensor,
    targets: dict[str, torch.Tensor],
    column_index: dict[str, int],
    scale: dict[str, float],
) -> torch.Tensor:
    """Match the network's input gradients to the energy-balance partials.

    ``grads`` are taken with respect to *standardised* inputs, while the physics
    partials are in physical units, so each is divided by the feature's standard
    deviation before comparison. Getting that conversion wrong would silently
    scale the constraint by an arbitrary factor.
    """
    if not targets:
        return torch.zeros((), device=grads.device, dtype=grads.dtype)

    total = torch.zeros((), device=grads.device, dtype=grads.dtype)
    for name, physical_target in targets.items():
        col = column_index.get(name)
        if col is None:
            continue
        # d(LST)/d(standardised x) = d(LST)/d(x) * sigma_x
        predicted = grads[:, col] / max(scale.get(name, 1.0), 1e-8)
        finite = torch.isfinite(physical_target)
        if not finite.any():
            continue
        total = total + F.huber_loss(predicted[finite], physical_target[finite], delta=5.0)
    return total


def monotonicity_loss(
    grads: torch.Tensor,
    constraints: dict[str, str],
    column_index: dict[str, int],
) -> torch.Tensor:
    """Penalise gradients whose sign contradicts physics.

    Only violations are penalised, quadratically. A gradient of the correct sign
    costs nothing regardless of magnitude, so the constraint shapes direction
    without dictating strength — the data still decides how much vegetation
    cools, only never that it warms.
    """
    total = torch.zeros((), device=grads.device, dtype=grads.dtype)
    for name, direction in constraints.items():
        col = column_index.get(name)
        if col is None:
            continue
        want = SIGN.get(str(direction).lower())
        if want is None:
            continue
        # Violation is a gradient pointing the wrong way.
        violation = F.relu(-want * grads[:, col])
        total = total + (violation ** 2).mean()
    return total


def smoothness_loss(grads: torch.Tensor) -> torch.Tensor:
    """Penalise very large input gradients, discouraging brittle extrapolation."""
    return (grads ** 2).mean()


def count_violations(
    grads: torch.Tensor,
    constraints: dict[str, str],
    column_index: dict[str, int],
) -> dict[str, float]:
    """Fraction of samples violating each sign constraint.

    Reported at evaluation time as a hard gate: a model that violates
    monotonicity cannot be trusted to produce counterfactuals, whatever its R².
    """
    out: dict[str, float] = {}
    for name, direction in constraints.items():
        col = column_index.get(name)
        if col is None:
            continue
        want = SIGN.get(str(direction).lower())
        if want is None:
            continue
        violating = (-want * grads[:, col]) > 0
        out[name] = float(violating.float().mean().item())
    return out
