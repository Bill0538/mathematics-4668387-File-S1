"""Monotone integral PINN and jump-aligned forcing quadrature."""
from __future__ import annotations

from dataclasses import dataclass
from functools import cache
from typing import Protocol

import numpy as np
import torch
from numpy.typing import NDArray
from torch import Tensor, nn
from torch.nn import functional as F

Array = NDArray[np.float64]
torch.set_default_dtype(torch.float64)
torch.set_num_threads(2)


def tensor(values: Array) -> Tensor:
    return torch.tensor(values, dtype=torch.float64)


@cache
def gauss(nodes: int) -> tuple[Array, Array]:
    return np.polynomial.legendre.leggauss(nodes)


class IntegralNet(nn.Module):
    """Positive rate and coefficient; independent positive station anchors."""
    def __init__(self, first: Array) -> None:
        super().__init__()
        self.rate = nn.Sequential(nn.Linear(2, 8), nn.Tanh(), nn.Linear(8, 3))
        self.coefficient = nn.Sequential(nn.Linear(1, 8), nn.Tanh(), nn.Linear(8, 3))
        self.anchor = nn.Parameter(torch.log(torch.expm1(tensor(first))))
        self.register_buffer("x", torch.linspace(0, 1, 10))

    def b(self) -> Tensor:
        return F.softplus(self.anchor)

    def k(self) -> Tensor:
        return F.softplus(self.coefficient(self.x[:, None])).T

    def velocity(self, z: Tensor) -> Tensor:
        """Wear derivative in mm per normalized operating-time unit."""
        xx = self.x.expand(z.numel(), 10)
        zz = z[:, None].expand(z.numel(), 10)
        inputs = torch.stack((xx, zz), dim=-1)
        return F.softplus(self.rate(inputs)).permute(0, 2, 1)

    def increment(self, end: float, nodes: int) -> Tensor:
        points, weights = gauss(nodes)
        z = tensor((points + 1) * end / 2)
        return torch.sum(self.velocity(z) * tensor(weights * end / 2)[:, None, None], dim=0)

    def derivative_bounds(self) -> tuple[Array, Array]:
        """Global velocity and derivative bounds on any normalized-time range."""
        first, last = self.rate[0], self.rate[2]
        output_bound = torch.abs(last.bias) + torch.abs(last.weight).sum(dim=1)
        v_bound = F.softplus(output_bound)
        derivative = torch.abs(last.weight) @ torch.abs(first.weight[:, 1])
        return v_bound.detach().numpy(), derivative.detach().numpy()


@dataclass(frozen=True, slots=True)
class Forcing:
    edges: Array
    values: Array

    @property
    def horizon(self) -> float:
        return float(self.edges[-1])

    def integral(self, points: Array, power: int = 1) -> Array:
        lengths = np.diff(self.edges)
        cumulative = np.r_[0, np.cumsum(lengths * self.values**power)]
        indices = np.minimum(np.searchsorted(self.edges, points, side="right") - 1,
                             len(self.values) - 1)
        return cumulative[indices] + (points - self.edges[indices]) * self.values[indices]**power

    def moments(self, cells: int) -> tuple[Tensor, Tensor, Tensor, Tensor]:
        """Neural midpoint cells; forcing jumps are integrated, not interpolated."""
        edges = np.unique(np.r_[np.linspace(0, 1, cells // 2 + 1),
                                np.linspace(1, self.horizon, cells // 2 + 1)])
        widths = np.diff(edges)
        mean = np.diff(self.integral(edges)) / widths
        square = np.diff(self.integral(edges, 2)) / widths
        return (tensor((edges[:-1] + edges[1:]) / 2), tensor(widths / self.horizon),
                tensor(mean), tensor(square))


def residual_loss(model: IntegralNet, quadrature: tuple[Tensor, ...]) -> Tensor:
    z, weights, mean, square = quadrature
    rate, k = model.velocity(z), model.k()
    loss = rate**2 - 2 * rate * k * mean[:, None, None] + k**2 * square[:, None, None]
    return torch.sum(weights[:, None, None] * loss, dim=0).mean()


class VelocityModel(Protocol):
    def velocity(self, tau: Tensor, /) -> Tensor: ...

    def k(self) -> Tensor: ...


def independent_residual(model: VelocityModel, forcing: Forcing) -> float:
    """Two off-midpoint nodes in each original constant-forcing segment."""
    edges, values = forcing.edges, forcing.values
    total = 0.0
    with torch.no_grad():
        for start in range(0, len(values), 1024):
            stop = min(start + 1024, len(values))
            widths = np.diff(edges)[start:stop]
            left = edges[start:stop]
            for fraction in (0.25, 0.75):
                rate = model.velocity(tensor(left + fraction * widths)).numpy()
                error = rate - model.k().numpy() * values[start:stop, None, None]
                total += float(np.sum(widths * np.mean(error**2, axis=(1, 2))) / 2)
    return total / forcing.horizon
