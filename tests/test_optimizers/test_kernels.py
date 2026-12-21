"""The `"matern_linear"` and `"cost_ml"` kernels of the numerical HPs."""

from __future__ import annotations

import pytest
import torch
from botorch.fit import fit_gpytorch_mll
from botorch.models import SingleTaskGP
from gpytorch import ExactMarginalLogLikelihood
from gpytorch.kernels import AdditiveKernel, LinearKernel, MaternKernel
from gpytorch.means import ZeroMean

from scalefm.optimizers import bayesian_optimization as bo_module
from scalefm.optimizers.algorithms import bayesian_optimization
from scalefm.optimizers.models import gp as gp_module
from scalefm.optimizers.models.gp import (
    CostKernel,
    LogCost,
    PowerLawMean,
    cost_geometry,
    make_single_obj_gp,
)
from scalefm.space import HPOCategorical, HPOFloat, HPOInteger
from scalefm.space.encoding import ConfigEncoder
from scalefm.state import BudgetInfo, Trial
from tests.test_optimizers.test_budget_schedule import _cost, _optimizer, _space, _trial

ENCODER = ConfigEncoder.from_parameters(_space().searchables)


def _data(n: int = 20, seed: int = 0) -> tuple[torch.Tensor, torch.Tensor]:
    x = torch.rand(
        n, 3, generator=torch.Generator().manual_seed(seed), dtype=torch.float64
    )
    configs = ENCODER.decode(x)
    y = torch.tensor(
        [1 + 10 / _cost(**c) ** 0.3 + (c["x"] - 0.3) ** 2 for c in configs],
        dtype=torch.float64,
    )
    return x, y.unsqueeze(-1)


def _gp(kernel: str, prior_mean: str = "zero", **kwargs) -> SingleTaskGP:
    x, y = _data()
    return make_single_obj_gp(
        x,
        y,
        ENCODER,
        prior_mean=prior_mean,  # type: ignore[arg-type]
        cost_estimator=kwargs.pop("cost_estimator", _cost),
        log_y=True,
        kernel=kernel,  # type: ignore[arg-type]
        **kwargs,
    )


@pytest.mark.parametrize("prior_mean", ["zero", "power_law"])
def test_matern_linear_builds(prior_mean: str) -> None:
    gp = _gp("matern_linear", prior_mean)
    kernel = gp.covar_module
    assert isinstance(kernel, AdditiveKernel)
    matern, linear = kernel.kernels
    assert isinstance(matern, MaternKernel)
    assert matern.nu == 2.5
    assert matern.ard_num_dims == 3
    assert isinstance(linear, LinearKernel)
    mean_type = ZeroMean if prior_mean == "zero" else PowerLawMean
    assert isinstance(gp.mean_module, mean_type)


@pytest.mark.parametrize("prior_mean", ["zero", "power_law"])
def test_cost_ml_builds_with_either_prior_mean(prior_mean: str) -> None:
    gp = _gp("cost_ml", prior_mean)
    kernel = gp.covar_module
    assert isinstance(kernel, CostKernel)
    mean_type = ZeroMean if prior_mean == "zero" else PowerLawMean
    assert isinstance(gp.mean_module, mean_type)
    if prior_mean == "power_law":
        # The kernel and the mean share the costs
        assert gp.mean_module.log_cost is kernel.log_cost
    fit_gpytorch_mll(ExactMarginalLogLikelihood(gp.likelihood, gp))
    with torch.no_grad():
        mean = gp.posterior(_data(50, seed=1)[0]).mean
    assert torch.isfinite(mean).all()


def _is_matern_linear(kernel: object) -> bool:
    if not isinstance(kernel, AdditiveKernel):
        return False
    return [type(k) for k in kernel.kernels[:2]] == [MaternKernel, LinearKernel]


def test_cost_ml_falls_back_to_matern_linear_without_a_cost_estimator() -> None:
    gp = _gp("cost_ml", cost_estimator=None)
    assert _is_matern_linear(gp.covar_module)


def test_cost_ml_falls_back_to_matern_linear_in_mixed_spaces() -> None:
    encoder = ConfigEncoder.from_parameters(
        {"n_params": HPOInteger(1, 1000, log=True), "c": HPOCategorical(["a", "b"])}
    )
    x = encoder.encode([{"n_params": 10 * i + 1, "c": "ab"[i % 2]} for i in range(6)])
    y = torch.rand(6, 1, dtype=torch.float64)

    def cost(n_params: float, **_: object) -> float:
        return n_params

    for kernel in ("cost_ml", "matern_linear"):
        gp = make_single_obj_gp(
            x, y, encoder, prior_mean="zero", cost_estimator=cost, kernel=kernel
        )
        # gpytorch flattens the sum of the numerical and the categorical kernel
        assert _is_matern_linear(gp.covar_module)
        fit_gpytorch_mll(ExactMarginalLogLikelihood(gp.likelihood, gp))


@pytest.mark.parametrize("kernel", ["matern_linear", "cost_ml"])
def test_a_purely_categorical_space_has_the_categorical_kernel(kernel: str) -> None:
    encoder = ConfigEncoder.from_parameters({"c": HPOCategorical(["a", "b", "c"])})
    x = encoder.encode([{"c": c} for c in "abcab"])
    gp = make_single_obj_gp(
        x,
        torch.rand(5, 1, dtype=torch.float64),
        encoder,
        prior_mean="zero",
        cost_estimator=lambda **_: 1.0,
        kernel=kernel,  # type: ignore[arg-type]
    )
    fit_gpytorch_mll(ExactMarginalLogLikelihood(gp.likelihood, gp))
    with torch.no_grad():
        assert torch.isfinite(gp.posterior(x).mean).all()


@pytest.mark.parametrize("kernel", ["rbf", "scan", "shear_ml", "matern"])
def test_unknown_kernel_raises(kernel: str) -> None:
    with pytest.raises(ValueError, match="Unknown kernel"):
        _gp(kernel)


@pytest.mark.parametrize("kernel", ["matern_linear", "cost_ml"])
def test_covariance_is_positive_semidefinite(kernel: str) -> None:
    gp = _gp(kernel)
    covar = gp.covar_module
    with torch.no_grad():
        # Away from the init, so that every term contributes
        for name, param in covar.named_parameters():
            param.copy_(torch.randn_like(param, dtype=param.dtype) * 0.5)
            assert torch.isfinite(param).all(), name
        x = torch.rand(4, 60, 3, generator=torch.Generator().manual_seed(1)).double()
        k = covar(x).to_dense()
        assert k.shape == (4, 60, 60)
        assert torch.allclose(k, k.transpose(-1, -2))
        eigenvalues = torch.linalg.eigvalsh(k)
        assert (eigenvalues > -1e-8 * eigenvalues.abs().max()).all()
        diag = covar(x, diag=True)
        assert torch.allclose(diag, k.diagonal(dim1=-2, dim2=-1))


def test_cost_geometry_is_fixed_and_keeps_the_global_rng() -> None:
    log_cost = LogCost(ENCODER, _cost)
    torch.manual_seed(0)
    first = cost_geometry(log_cost)
    after = torch.rand(1)
    torch.manual_seed(0)
    second = cost_geometry(LogCost(ENCODER, _cost))
    assert torch.equal(torch.rand(1), after)
    assert torch.equal(first.slope, second.slope)
    assert first.log_cost_range == second.log_cost_range

    lo, hi = first.log_cost_range
    assert 0.0 <= lo < hi <= 6.0  # cost = n_params * n_data in [1, 1e6]
    # The cost grows with both scaling HPs, not with `x`
    direction = first.direction
    assert torch.isclose(direction.norm(), torch.tensor(1.0, dtype=direction.dtype))
    n_params, n_data, x = (ENCODER.index_of[k] for k in ("n_params", "n_data", "x"))
    assert direction[n_params] > 0.6
    assert direction[n_data] > 0.6
    assert abs(direction[x]) < 0.05


def test_cost_ml_has_exact_values_and_the_gradient_of_the_linear_fit() -> None:
    calls = 0

    def cost(**config: float) -> float:
        nonlocal calls
        calls += 1
        return _cost(**config)

    kernel = _gp("cost_ml", cost_estimator=cost).covar_module
    assert isinstance(kernel, CostKernel)
    x = torch.rand(7, 3, generator=torch.Generator().manual_seed(2)).double()
    x.requires_grad_(requires_grad=True)
    t = kernel.log_cost_coordinate(x)
    exact = (LogCost(ENCODER, _cost).evaluate(x) - kernel.t_lo) / (
        kernel.t_hi - kernel.t_lo
    )
    assert torch.equal(t.detach(), exact)

    # No finite differences: no cost estimate in the backward pass
    calls_before = calls
    t.sum().backward()
    assert calls == calls_before
    assert x.grad is not None
    assert torch.allclose(x.grad, kernel.t_slope.expand_as(x))

    # The covariance with the training points is differentiable in x, as the
    # acquisition optimizer needs
    x_train = _data()[0]
    x_test = x.detach().clone().requires_grad_(requires_grad=True)
    k = kernel(x_test, x_train).to_dense()
    calls_before = calls
    k.sum().backward()
    assert calls == calls_before
    assert x_test.grad is not None
    assert torch.isfinite(x_test.grad).all()
    assert (x_test.grad != 0).any()


@pytest.mark.parametrize("kernel", ["matern_linear", "cost_ml"])
@pytest.mark.parametrize(
    ("acquisition", "prior_mean"),
    [
        ("IT-JES", "zero"),
        ("IT-MES", "zero"),
        ("IT-SCAN-JES", "power_law"),
        ("IT-SCAN-MES", "power_law"),
    ],
)
def test_bayesian_optimization_samples_with_the_kernel(
    kernel: str, acquisition: str, prior_mean: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    gps: list[SingleTaskGP] = []
    make_gp = bo_module.make_single_obj_gp

    def spy_gp(*args, **kwargs) -> SingleTaskGP:
        gps.append(make_gp(*args, **kwargs))
        return gps[-1]

    geometries = []
    geometry = gp_module.cost_geometry

    def spy_geometry(*args, **kwargs):
        geometries.append(geometry(*args, **kwargs))
        return geometries[-1]

    monkeypatch.setattr(bo_module, "make_single_obj_gp", spy_gp)
    monkeypatch.setattr(bo_module, "cost_geometry", spy_geometry)
    monkeypatch.setattr(gp_module, "cost_geometry", spy_geometry)
    torch.manual_seed(0)
    optimizer = _optimizer(
        "left_budget_contraction",
        max_cost=1e4,
        acquisition_func_type=acquisition,
        target_cost=1e5,
        prior_mean=prior_mean,
        kernel=kernel,
    )
    assert optimizer.kernel == kernel
    budget_info = BudgetInfo(worker_cost_to_spend=1e5)
    trials: dict[str, Trial] = {}
    for _ in range(6):
        sampled = optimizer(trials, budget_info)
        trials[sampled.id] = _trial(sampled)
        assert _cost(**sampled.config) <= 1e4

    assert len(gps) >= 2
    kernel_type = CostKernel if kernel == "cost_ml" else AdditiveKernel
    assert all(type(gp.covar_module) is kernel_type for gp in gps)
    mean_type = ZeroMean if prior_mean == "zero" else PowerLawMean
    assert all(isinstance(gp.mean_module, mean_type) for gp in gps)
    # The geometry of the space once per optimizer, not once per round
    assert len(geometries) == (1 if kernel == "cost_ml" else 0)


@pytest.mark.parametrize("kernel", ["rbf", "scan", "shear_ml", "matern"])
def test_unknown_kernel_of_the_optimizer_raises(kernel: str) -> None:
    with pytest.raises(ValueError, match="Unknown kernel"):
        _optimizer("none", kernel=kernel)


def test_the_defaults_of_bayesian_optimization() -> None:
    optimizer = bayesian_optimization(_space())
    assert optimizer.kernel == "cost_ml"
    assert optimizer.prior_mean == "power_law"
    assert optimizer.epsilon == 0.2


@pytest.mark.parametrize("prior_mean", ["zero", "power_law"])
def test_cost_ml_optimizer_falls_back_to_matern_linear_without_a_cost_estimator(
    prior_mean: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    gps: list[SingleTaskGP] = []
    make_gps = (bo_module.make_single_obj_gp, bo_module.make_default_single_obj_gp)

    def spy(make_gp):
        def inner(*args, **kwargs) -> SingleTaskGP:
            gps.append(make_gp(*args, **kwargs))
            return gps[-1]

        return inner

    monkeypatch.setattr(bo_module, "make_single_obj_gp", spy(make_gps[0]))
    monkeypatch.setattr(bo_module, "make_default_single_obj_gp", spy(make_gps[1]))
    optimizer = _optimizer("none", kernel="cost_ml", prior_mean=prior_mean)
    optimizer.cost_estimator = None
    trials: dict[str, Trial] = {}
    for _ in range(5):  # The initial design of 4, then the GP
        sampled = optimizer(trials, BudgetInfo())
        trials[sampled.id] = _trial(sampled)
    assert len(gps) == 1
    assert _is_matern_linear(gps[0].covar_module)


def test_kernels_in_the_space_with_a_float_only() -> None:
    # A space whose cost does not depend on any HP has an empty cost range
    encoder = ConfigEncoder.from_parameters({"x": HPOFloat(0.0, 1.0)})
    x = torch.rand(5, 1, dtype=torch.float64)
    with pytest.raises(ValueError, match="cost range"):
        make_single_obj_gp(
            x,
            torch.rand(5, 1, dtype=torch.float64),
            encoder,
            prior_mean="zero",
            cost_estimator=lambda **_: 1.0,
            kernel="cost_ml",
        )


def test_fit_gp_retries_after_a_linear_algebra_error(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # The SVD gpytorch runs to add the low rank linear term of "matern_linear" fails
    # once the line search reaches non-finite hyperparameters
    calls = 0
    forward = LinearKernel.forward

    def failing_once(self, *args, **kwargs):
        nonlocal calls
        calls += 1
        if calls == 1:
            raise torch.linalg.LinAlgError(
                "linalg.svd: The algorithm failed to converge because the input"
                " matrix contained non-finite values."
            )
        return forward(self, *args, **kwargs)

    monkeypatch.setattr(LinearKernel, "forward", failing_once)
    # botorch alone gives up
    gp = _gp("matern_linear")
    mll = ExactMarginalLogLikelihood(gp.likelihood, gp)
    with pytest.raises(torch.linalg.LinAlgError):
        fit_gpytorch_mll(mll)

    calls = 0
    torch.manual_seed(0)
    gp = _gp("matern_linear")
    gp_module.fit_gp(gp)
    assert calls > 1
    assert all(torch.isfinite(p).all() for p in gp.parameters())
    with torch.no_grad():
        assert torch.isfinite(gp.posterior(_data(10, seed=3)[0]).mean).all()
