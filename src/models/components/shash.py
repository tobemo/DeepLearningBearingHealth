"""Sinh-arcsinh (SHASH) distribution for scalar forecasting.

The SHASH family (Jones & Pewsey, 2009) is a four-parameter univariate
distribution with separate location, scale, skew and tail-weight controls.  It
is a flexible target distribution for regression: it can model heavy tails and
skew while remaining differentiable and cheap to evaluate.

This implementation uses the parameterisation

.. math::

    z = \\sinh(\\delta \\operatorname{asinh}(y_\\mathrm{std}) - \\epsilon),
    \\qquad y_\\mathrm{std} = \\frac{y - \\mu}{\\sigma}

where ``loc=mu``, ``scale=sigma > 0``, ``skew=epsilon`` and ``tail=delta > 0``.
At ``epsilon=0`` and ``delta=1`` the distribution is exactly
``Normal(mu, sigma**2)``.  Positive ``epsilon`` produces a right-skewed
distribution; ``delta > 1`` produces heavier tails than a normal.

The log-density is

.. math::

    \\log f(y) =
        -\\frac{z^2}{2} - \\frac{1}{2}\\log(2\\pi)
        + \\log(\\delta) - \\log(\\sigma)
        + \\log\\cosh(\\delta \\operatorname{asinh}(y_\\mathrm{std}) - \\epsilon)
        - \\frac{1}{2}\\log(1 + y_\\mathrm{std}^2).

The CDF is ``Phi(z)`` and the inverse CDF follows from inverting the two
hyperbolic transforms.
"""

from __future__ import annotations

import math
from typing import Any, ClassVar

import torch
import torch.nn.functional as F
from torch import Tensor, nn
from torch.distributions import Distribution, constraints

#: Clamp for the argument of ``sinh``.  This keeps extreme targets finite in
#: float16/float32 while leaving the density effectively unchanged in the tail.
_ARG_CLAMP = 30.0


def _log_cosh(x: Tensor) -> Tensor:
    """Numerically stable ``log(cosh(x))``."""
    abs_x = x.abs()
    return abs_x + torch.log1p(torch.exp(-2.0 * abs_x)) - math.log(2.0)


class SHASH(Distribution):
    """Sinh-arcsinh distribution with batch-shaped parameters.

    The distribution has support on the whole real line, so ``loc`` and samples
    are not bounded to the ``[0, 1]`` target range.

    Args:
        loc: Location ``mu``, broadcastable with the other parameters.
        scale: Positive scale ``sigma``.
        skew: Unconstrained skew parameter ``epsilon``.
        tail: Positive tail parameter ``delta``.
        validate_args: Forwarded to :class:`torch.distributions.Distribution`.
    """

    arg_constraints = {
        "loc": constraints.real,
        "scale": constraints.positive,
        "skew": constraints.real,
        "tail": constraints.positive,
    }
    support = constraints.real
    has_rsample = True

    def __init__(
        self,
        loc: Tensor,
        scale: Tensor,
        skew: Tensor,
        tail: Tensor,
        validate_args: bool | None = None,
    ) -> None:
        """Create a SHASH distribution with broadcast parameters."""
        loc, scale, skew, tail = torch.broadcast_tensors(  # type: ignore[no-untyped-call]
            loc, scale, skew, tail
        )
        self.loc = loc
        self.scale = scale
        self.skew = skew
        self.tail = tail
        super().__init__(
            batch_shape=loc.shape,
            event_shape=torch.Size(),
            validate_args=validate_args,
        )

    def __getitem__(self, _slice):
        """Return the distribution sliced along its batch dimension."""
        return SHASH(
            loc=self.loc[_slice],
            scale=self.scale[_slice],
            skew=self.skew[_slice],
            tail=self.tail[_slice],
        )

    def _standardize(self, value: Tensor) -> Tensor:
        """Map ``value`` to the standardized scale ``(value - loc) / scale``."""
        return (value - self.loc) / self.scale

    def _arg(self, value_std: Tensor) -> Tensor:
        """Apply the sinh-arcsinh transform to a standardized value."""
        return self.tail * torch.asinh(value_std) - self.skew

    def log_prob(self, value: Tensor) -> Tensor:
        """Per-sample log density."""
        value_std = self._standardize(value)
        arg = self._arg(value_std)
        z = torch.sinh(arg.clamp(-_ARG_CLAMP, _ARG_CLAMP))

        log_abs_det = (
            torch.log(self.tail)
            - torch.log(self.scale)
            - 0.5 * torch.log1p(value_std * value_std)
            + _log_cosh(arg)
        )
        return -0.5 * z * z - 0.5 * math.log(2.0 * math.pi) + log_abs_det

    def nll(self, value: Tensor) -> Tensor:
        """Per-sample negative log likelihood."""
        return -self.log_prob(value)

    def cdf(self, value: Tensor) -> Tensor:
        """CDF ``P(Y <= value)``."""
        value_std = self._standardize(value)
        arg = self._arg(value_std)
        z = torch.sinh(arg.clamp(-_ARG_CLAMP, _ARG_CLAMP))
        return torch.special.ndtr(z)  # type: ignore[no-any-return]

    def icdf(self, value: Tensor) -> Tensor:
        """Inverse CDF.

        ``value`` is expected to lie in ``(0, 1)``; values outside that range are
        clamped to the nearest representable probability.
        """
        eps = torch.finfo(value.dtype).eps
        p = value.clamp(min=eps, max=1.0 - eps)
        z = torch.special.ndtri(p)
        y_std = torch.sinh((torch.asinh(z) + self.skew) / self.tail)
        return self.loc + self.scale * y_std

    def rsample(
        self,
        sample_shape: torch.Size | list[int] | tuple[int, ...] = torch.Size(),
    ) -> Tensor:
        """Reparameterised sample with shape ``sample_shape + batch_shape``."""
        shape = self._extended_shape(torch.Size(sample_shape))
        p = torch.rand(shape, dtype=self.loc.dtype, device=self.loc.device)
        return self.icdf(p)

    def median(self) -> Tensor:
        """Distribution median."""
        return self.loc + self.scale * torch.sinh(self.skew / self.tail)



def shash_from_params(params: Tensor, min_scale: float, min_tail: float) -> SHASH:
    """Build a SHASH distribution from an unconstrained ``[B, 4]`` vector.

    Columns are ordered ``loc``, ``scale``, ``skew`` and ``tail``. ``scale`` and
    ``tail`` are passed through softplus (and shifted by ``min_scale`` /
    ``min_tail``) to keep them positive; ``loc`` and ``skew`` are used as-is.
    """
    loc = params[:, 0]
    scale = F.softplus(params[:, 1]) + min_scale
    skew = params[:, 2]
    tail = F.softplus(params[:, 3]) + min_tail
    return SHASH(loc=loc, scale=scale, skew=skew, tail=tail)


class BaseHead(nn.Module):
    """Common interface implemented by every prediction head.

    A head first produces an unconstrained parameter vector with
    :meth:`forward_params` and then maps it to its output type with
    :meth:`from_params`.  Keeping the raw parameter vector accessible lets
    auxiliary modules (for example Monte Carlo aggregation) operate on the
    parameters without knowing the concrete head.
    """

    task: ClassVar[str]
    param_dim: int

    def forward(self, z: Tensor) -> Any:
        """Map a ``[B, param_dim]`` vector to the head output."""
        return self.from_params(self.forward_params(z))

    def forward_params(self, z: Tensor) -> Tensor:
        """Return the unconstrained ``[B, param_dim]`` parameter vector."""
        raise NotImplementedError

    def from_params(self, params: Tensor) -> Any:
        """Turn a ``[B, param_dim]`` parameter vector into the head output."""
        raise NotImplementedError

    def compute_loss(self, output: Any, target: Tensor) -> Tensor:
        """Return the scalar training loss for a head output and target."""
        raise NotImplementedError

    def predict(self, output: Any) -> Tensor:
        """Return a point prediction from a head output."""
        raise NotImplementedError

    def metrics(self, output: Any, target: Tensor) -> dict[str, Tensor]:
        """Return evaluation metrics for a head output and target."""
        raise NotImplementedError


class SHASHHeadBase(BaseHead):
    """Shared SHASH output mapping for every prediction head.

    Subclasses only build their network and implement :meth:`forward_params`;
    the SHASH distribution glue (constraints, loss, prediction, metrics) lives
    here. Targets are expected as a raw ``[B]`` float vector; no normalization is
    applied.
    """

    task: ClassVar[str] = "shash"

    def __init__(self, min_scale: float = 1e-4, min_tail: float = 1e-3) -> None:
        """Initialize the head.

        :param min_scale: Minimum positive scale added after softplus. Defaults to ``1e-4``.
        :param min_tail: Minimum positive tail added after softplus. Defaults to ``1e-3``.
        """
        super().__init__()
        if min_scale <= 0.0:
            raise ValueError(f"min_scale must be positive, got {min_scale}")
        if min_tail <= 0.0:
            raise ValueError(f"min_tail must be positive, got {min_tail}")

        self.min_scale = min_scale
        self.min_tail = min_tail
        self.param_dim = 4

    def from_params(self, params: Tensor) -> SHASH:
        """Map the raw parameter vector to a SHASH distribution."""
        return shash_from_params(params, self.min_scale, self.min_tail)

    def forward_params(self, z):
        """Return ``z`` unchanged; the backbone already outputs the parameters."""
        assert z.ndim == 2
        assert z.shape[-1] == self.param_dim
        return z

    def compute_loss(self, output: SHASH, target: Tensor) -> Tensor:
        """Return the mean negative log-likelihood of ``target`` under ``output``."""
        return output.nll(target).mean()

    def predict(self, output: SHASH) -> Tensor:
        """Return the distribution median as the point prediction."""
        return output.median()

    def metrics(self, output: SHASH, target: Tensor) -> dict[str, Tensor]:
        """Return the NLL and probability-integral-transform summaries."""
        nll = output.nll(target).mean()
        pit = output.cdf(target)
        return {
            "nll": nll,
            "pit_mean": pit.mean(),
            "pit_std": pit.std(unbiased=False),
        }
