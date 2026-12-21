from __future__ import annotations

from typing import TYPE_CHECKING, Any

from botorch.acquisition import AcquisitionFunction
from botorch.acquisition.joint_entropy_search import qJointEntropySearch

if TYPE_CHECKING:
    from botorch.models.gpytorch import GPyTorchModel
    from botorch.models.model import Model
    from botorch.posteriors import Posterior
    from torch import Tensor

    from scalefm.optimizers.models.gp import LogCost


class MinimizingJointEntropySearch(qJointEntropySearch):
    """botorch's `qJointEntropySearch` for minimization, with the signs fixed.

    With `maximize=False`, botorch 0.12 negates the posterior mean in `forward()`, as it
    computes the information gain in the space of the maximum, but neither the sampled
    optimal values nor the Monte Carlo samples. The truncation `f(x) >= y*` then uses
    `(y* + mu) / sigma` instead of `(mu - y*) / sigma`: with the lower bound it hardly
    ever applies, and the Monte Carlo estimate is wrong. Here both are negated too, so
    the acquisition is the one of maximizing `-f`.

    The GP is conditioned on the optima `(x*, y*)` as given in `__init__` of the parent,
    before `optimal_outputs` is negated here, so the conditioning stays in the space of
    `f`.
    """

    def __init__(
        self,
        model: Model,
        optimal_inputs: Tensor,
        optimal_outputs: Tensor,
        **kwargs: Any,
    ) -> None:
        """Initialize the acquisition.

        Args:
            model: The GP of the objective, which is minimized.
            optimal_inputs: The sampled minimizers `(S, D)`.
            optimal_outputs: Their sampled minimum values `(S, 1)`.
            **kwargs: The other arguments of `qJointEntropySearch`, except `maximize`.
        """
        super().__init__(
            model=model,
            optimal_inputs=optimal_inputs,
            optimal_outputs=optimal_outputs,
            maximize=False,
            **kwargs,
        )
        # `forward()` compares them with the negated posterior mean
        self.optimal_outputs: Tensor = -self.optimal_outputs

    def _compute_monte_carlo_variables(
        self, posterior: Posterior
    ) -> tuple[Tensor, Tensor]:
        samples, samples_log_prob = super()._compute_monte_carlo_variables(posterior)
        # The log probabilities are those of the samples of `f`, which `-f` shares
        return -samples, samples_log_prob


class CostWeightedModifiedJES(AcquisitionFunction):
    """Modified JES with normalized log-cost weighting (GIBBON-style).

    alpha(λ) = IG(λ) / c_norm(λ)

    with `IG` the joint entropy search information gain about the optimum
    `(λ*, y*)`, `MinimizingJointEntropySearch`: the GP is conditioned on each sampled
    optimum and its posterior at `λ` truncated at `f(λ) >= y*`. The optima are sampled
    at C_target, over a candidate set restricted to configs near C_target, before
    instantiation. The cost weighting `c_norm` is `_normalized_log_cost`.
    """

    def __init__(
        self,
        model: GPyTorchModel,
        optimal_inputs: Tensor,
        optimal_outputs: Tensor,
        log_cost: LogCost | None,
        c_min_log: float,
        c_max_log: float,
        cost_offset: float = 1.0,
        num_samples: int = 128,
    ) -> None:
        """Initialize the acquisition.

        Args:
            model: The GP of the objective.
            optimal_inputs: The sampled optima `(S, D)`.
            optimal_outputs: Their sampled values `(S, 1)`.
            log_cost: The `log10` cost of encoded configs, `None` for no cost
                weighting.
            c_min_log: The `log10` of the smallest cost, `C_min`.
            c_max_log: The `log10` of the largest cost, `C_max`.
            cost_offset: The decades added to the `log10` cost above `C_min`, see
                `_normalized_log_cost`.
            num_samples: The Monte Carlo samples of the information gain, as for
                `"IT-JES"`.
        """
        super().__init__(model=model)  # type: ignore[arg-type]
        self.jes = MinimizingJointEntropySearch(
            model=model,
            optimal_inputs=optimal_inputs,
            optimal_outputs=optimal_outputs,
            condition_noiseless=True,
            estimation_type="MC",
            num_samples=num_samples,
        )
        self.log_cost = log_cost
        self.c_min_log = c_min_log
        self.c_max_log = c_max_log
        self.cost_offset = cost_offset

    def forward(self, X: Tensor) -> Tensor:
        """Evaluate the acquisition function.

        Args:
            X: (batch, q, D) — typically q=1 during joint optimization.

        Returns:
            Tensor of shape (batch,).
        """
        ig = self.jes(X).clamp(min=0.0)  # (batch,)

        if self.log_cost is None or abs(self.c_max_log - self.c_min_log) < 1e-8:
            return ig

        return ig / _normalized_log_cost(
            X, self.log_cost, self.c_min_log, self.c_max_log, self.cost_offset
        )


class CostWeightedModifiedMES(AcquisitionFunction):
    """Modified MES (GIBBON) with the normalized log-cost weighting of
    `CostWeightedModifiedJES`.

    alpha(λ) = IG(λ) / c_norm(λ)

    with `IG` the GIBBON lower bound of the information gain about the minimum value
    `y*`, `qLowerBoundMaxValueEntropy`. The minimum values `y*` are sampled at
    C_target, over a candidate set restricted to configs near C_target; unlike
    botorch's default, the training inputs are not added to it, so `y*` stays the
    minimum at C_target.
    """

    def __init__(
        self,
        model: GPyTorchModel,
        candidate_set: Tensor,
        log_cost: LogCost | None,
        c_min_log: float,
        c_max_log: float,
        cost_offset: float = 1.0,
    ) -> None:
        """Initialize the acquisition.

        Args:
            model: The GP of the objective.
            candidate_set: The (encoded) candidates `(N, D)` near C_target to sample
                the minimum values over.
            log_cost: The `log10` cost of encoded configs, `None` for no cost
                weighting.
            c_min_log: The `log10` of the smallest cost, `C_min`.
            c_max_log: The `log10` of the largest cost, `C_max`.
            cost_offset: The decades added to the `log10` cost above `C_min`, see
                `_normalized_log_cost`.
        """
        from botorch.acquisition.max_value_entropy_search import (
            qLowerBoundMaxValueEntropy,
        )

        super().__init__(model=model)  # type: ignore[arg-type]
        self.gibbon = qLowerBoundMaxValueEntropy(
            model=model,
            candidate_set=candidate_set,
            maximize=False,
            # Empty, else botorch adds the training inputs, of any cost, to the
            # candidates the minimum values are sampled over
            train_inputs=candidate_set[:0],
        )
        self.log_cost = log_cost
        self.c_min_log = c_min_log
        self.c_max_log = c_max_log
        self.cost_offset = cost_offset

    def forward(self, X: Tensor) -> Tensor:
        """Evaluate the acquisition function.

        Args:
            X: (batch, q, D) — typically q=1 during joint optimization.

        Returns:
            Tensor of shape (batch,).
        """
        ig = self.gibbon(X).clamp(min=0.0)  # (batch,)

        if self.log_cost is None or abs(self.c_max_log - self.c_min_log) < 1e-8:
            return ig

        return ig / _normalized_log_cost(
            X, self.log_cost, self.c_min_log, self.c_max_log, self.cost_offset
        )


def _normalized_log_cost(
    X: Tensor, log_cost: LogCost, c_min_log: float, c_max_log: float, offset: float
) -> Tensor:
    """`c_norm` of the first config of each q-batch of `X` `(batch, q, D)`, shape
    `(batch,)`:

    c_norm(λ) = (max(log C(λ) - log C_min, 0) + offset) / (log C_max - log C_min + offset)

    with `log C` the exact `log10` cost of `log_cost` and fixed bounds `C_min`, `C_max`,
    so the weighting does not move with the costs observed so far. It is 1 at `C_max`
    and `offset / (log C_max - log C_min + offset)` at `C_min` (and below, if the
    estimated `C_min` is not the cheapest config): the cheapest config weighs at most
    `1 + (log C_max - log C_min) / offset` times as much as one at `C_max`, instead of
    the pole a plain normalized log cost has at `C_min`. `C_max` only scales the
    acquisition, it does not change its maximizer.
    """
    # Without gradient, the cost is a black box of the config
    x_first = X[..., 0, :]  # (batch, D)
    log_c = log_cost.evaluate(x_first.reshape(-1, x_first.shape[-1]))
    log_c = log_c.view(x_first.shape[:-1])  # (batch,)

    above_min = (log_c - c_min_log).clamp(min=0.0)
    return (above_min + offset) / (c_max_log - c_min_log + offset)
