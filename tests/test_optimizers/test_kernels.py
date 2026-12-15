"""The `"matern_linear"`, `"cost_ml"` and `"shear_ml"` kernels of the numerical HPs."""

from __future__ import annotations

import pytest
import torch
from botorch.fit import fit_gpytorch_mll
from botorch.models import SingleTaskGP
from gpytorch import ExactMarginalLogLikelihood
from gpytorch.kernels import AdditiveKernel, LinearKernel, MaternKernel
from gpytorch.means import ZeroMean

from scalefm.optimizers import bayesian_optimization as bo_module
from scalefm.optimizers.models import gp as gp_module
from scalefm.optimizers.models.gp import (
    CostKernel,
    LogCost,
    PowerLawMean,
    ShearKernel,
    compute_scaling_hps,
    cost_geometry,
    make_single_obj_gp,
)
from scalefm.space import HPOCategorical, HPOFloat, HPOInteger, SearchSpace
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


def test_cost_ml_needs_a_cost_estimator() -> None:
    with pytest.raises(ValueError, match="cost_estimator"):
        _gp("cost_ml", cost_estimator=None)


def test_cost_ml_raises_in_mixed_spaces() -> None:
    encoder = ConfigEncoder.from_parameters(
        {"n_params": HPOInteger(1, 1000, log=True), "c": HPOCategorical(["a", "b"])}
    )
    x = encoder.encode([{"n_params": 10 * i + 1, "c": "ab"[i % 2]} for i in range(6)])
    y = torch.rand(6, 1, dtype=torch.float64)

    def cost(n_params: float, **_: object) -> float:
        return n_params

    with pytest.raises(NotImplementedError, match="purely numerical"):
        make_single_obj_gp(
            x, y, encoder, prior_mean="zero", cost_estimator=cost, kernel="cost_ml"
        )
    # The linear kernel supports them
    gp = make_single_obj_gp(
        x, y, encoder, prior_mean="zero", cost_estimator=cost, kernel="matern_linear"
    )
    fit_gpytorch_mll(ExactMarginalLogLikelihood(gp.likelihood, gp))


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


def test_unknown_kernel_of_the_optimizer_raises() -> None:
    with pytest.raises(ValueError, match="Unknown kernel"):
        _optimizer("none", kernel="matern")


def test_cost_ml_optimizer_needs_a_cost_estimator() -> None:
    optimizer = _optimizer("none", kernel="cost_ml", prior_mean="zero")
    optimizer.cost_estimator = None
    trials: dict[str, Trial] = {}
    for _ in range(4):  # The initial design needs no GP
        sampled = optimizer(trials, BudgetInfo())
        trials[sampled.id] = _trial(sampled)
    with pytest.raises(ValueError, match="cost_estimator"):
        optimizer(trials, BudgetInfo())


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


# The "shear_ml" kernel: the compute-scaling HPs shear the others

SCALING_SPACE_PARAMETERS = {
    "n_params": HPOInteger(1, 1000, log=True, is_compute_scaling=True),
    "n_data": HPOInteger(1, 1000, log=True, is_compute_scaling=True),
    "x": HPOFloat(0.0, 1.0),
}
SCALING_ENCODER = ConfigEncoder.from_parameters(SCALING_SPACE_PARAMETERS)
SCALING_HPS = compute_scaling_hps(SCALING_SPACE_PARAMETERS)


def _shear_gp(prior_mean: str = "zero", **kwargs) -> SingleTaskGP:
    x, y = _data()
    return make_single_obj_gp(
        x,
        y,
        SCALING_ENCODER,
        prior_mean=prior_mean,  # type: ignore[arg-type]
        cost_estimator=_cost,
        log_y=True,
        kernel="shear_ml",
        scaling_hps=kwargs.pop("scaling_hps", SCALING_HPS),
        **kwargs,
    )


def test_compute_scaling_hps() -> None:
    assert set(SCALING_HPS) == {"n_params", "n_data"}
    assert compute_scaling_hps(_space().searchables) == ()


@pytest.mark.parametrize("prior_mean", ["zero", "power_law"])
def test_shear_ml_builds_and_fits(prior_mean: str) -> None:
    gp = _shear_gp(prior_mean)
    kernel = gp.covar_module
    assert isinstance(kernel, AdditiveKernel)
    shear, linear = kernel.kernels
    assert isinstance(shear, ShearKernel)
    assert isinstance(linear, LinearKernel)
    assert isinstance(shear.base, MaternKernel)
    assert shear.base.nu == 2.5
    assert shear.base.ard_num_dims == 3
    index = SCALING_ENCODER.index_of
    assert shear.scale_idx == sorted([index["n_params"], index["n_data"]])
    assert shear.other_idx == [index["x"]]
    # Starts at the base kernel
    assert torch.equal(shear.shear.detach(), torch.zeros(1, 2, dtype=shear.shear.dtype))
    mean_type = ZeroMean if prior_mean == "zero" else PowerLawMean
    assert isinstance(gp.mean_module, mean_type)

    gp_module.fit_gp(gp)
    assert (shear.shear.detach() != 0).any()
    with torch.no_grad():
        mean = gp.posterior(_data(50, seed=1)[0]).mean
    assert torch.isfinite(mean).all()


def test_shear_kernel_is_constant_along_the_sheared_line() -> None:
    # With A = a, z_x = x - a (n_params, n_data) does not change along x = a s
    shear = ShearKernel(3, [0, 1])
    a = torch.tensor([[0.3, -0.5]], dtype=torch.float64)
    with torch.no_grad():
        shear.shear.copy_(a)
    s = torch.rand(5, 2, generator=torch.Generator().manual_seed(0)).double()
    x = torch.cat([s, s @ a.T + 0.2], dim=-1)
    z = shear.transform(x)
    assert torch.allclose(z[:, :2], s)
    assert torch.allclose(z[:, 2], torch.full((5,), 0.2, dtype=torch.float64))


@pytest.mark.parametrize("scaling_hps", [(), ("n_params", "n_data", "x"), ("not_an_hp",)])
def test_shear_ml_needs_scaling_and_other_hps(scaling_hps: tuple[str, ...]) -> None:
    with pytest.raises(ValueError, match="compute-scaling"):
        _shear_gp(scaling_hps=scaling_hps)


def test_shear_ml_in_mixed_spaces() -> None:
    parameters = {
        "n_params": HPOInteger(1, 1000, log=True, is_compute_scaling=True),
        "lr": HPOFloat(1e-4, 1e-1, log=True),
        "c": HPOCategorical(["a", "b"]),
    }
    encoder = ConfigEncoder.from_parameters(parameters)
    x = encoder.encode(
        [
            {"n_params": 10 * i + 1, "lr": 10 ** (-1 - i / 4), "c": "ab"[i % 2]}
            for i in range(8)
        ]
    )
    y = torch.rand(8, 1, dtype=torch.float64, generator=torch.Generator().manual_seed(0))
    gp = make_single_obj_gp(
        x,
        y,
        encoder,
        prior_mean="zero",
        kernel="shear_ml",
        scaling_hps=compute_scaling_hps(parameters),
    )
    # gpytorch flattens the sum of the numerical and the categorical kernel
    shear = gp.covar_module.kernels[0]
    assert isinstance(shear, ShearKernel)
    # The columns among the numerical HPs, the inputs the kernel is given
    numerics = [encoder.index_of["lr"], encoder.index_of["n_params"]]
    assert shear.active_dims.tolist() == sorted(numerics)
    assert shear.scale_idx == [sorted(numerics).index(encoder.index_of["n_params"])]
    gp_module.fit_gp(gp)
    with torch.no_grad():
        assert torch.isfinite(gp.posterior(x).mean).all()


def test_shear_ml_covariance_is_positive_semidefinite() -> None:
    covar = _shear_gp().covar_module
    with torch.no_grad():
        for name, param in covar.named_parameters():
            param.copy_(torch.randn_like(param, dtype=param.dtype) * 0.5)
            assert torch.isfinite(param).all(), name
        x = torch.rand(4, 60, 3, generator=torch.Generator().manual_seed(1)).double()
        k = covar(x).to_dense()
        assert torch.allclose(k, k.transpose(-1, -2))
        eigenvalues = torch.linalg.eigvalsh(k)
        assert (eigenvalues > -1e-8 * eigenvalues.abs().max()).all()
        diag = covar(x, diag=True)
        assert torch.allclose(diag, k.diagonal(dim1=-2, dim2=-1))


@pytest.mark.parametrize(
    ("acquisition", "prior_mean"), [("IT-JES", "zero"), ("IT-SCAN-JES", "power_law")]
)
def test_bayesian_optimization_samples_with_the_shear_kernel(
    acquisition: str, prior_mean: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    gps: list[SingleTaskGP] = []
    make_gp = bo_module.make_single_obj_gp

    def spy_gp(*args, **kwargs) -> SingleTaskGP:
        gps.append(make_gp(*args, **kwargs))
        return gps[-1]

    monkeypatch.setattr(bo_module, "make_single_obj_gp", spy_gp)
    torch.manual_seed(0)
    optimizer = _optimizer(
        "left_budget_contraction",
        max_cost=1e4,
        space=SearchSpace(SCALING_SPACE_PARAMETERS),
        acquisition_func_type=acquisition,
        target_cost=1e5,
        prior_mean=prior_mean,
        kernel="shear_ml",
    )
    budget_info = BudgetInfo(worker_cost_to_spend=1e5)
    trials: dict[str, Trial] = {}
    for _ in range(6):
        sampled = optimizer(trials, budget_info)
        trials[sampled.id] = _trial(sampled)
        assert _cost(**sampled.config) <= 1e4

    assert len(gps) >= 2
    for gp in gps:
        shear, linear = gp.covar_module.kernels
        assert isinstance(shear, ShearKernel)
        assert isinstance(linear, LinearKernel)
        assert len(shear.scale_idx) == 2
    mean_type = ZeroMean if prior_mean == "zero" else PowerLawMean
    assert all(isinstance(gp.mean_module, mean_type) for gp in gps)


def test_shear_ml_optimizer_needs_compute_scaling_hps() -> None:
    optimizer = _optimizer("none", kernel="shear_ml", prior_mean="zero")
    trials: dict[str, Trial] = {}
    for _ in range(4):  # The initial design needs no GP
        sampled = optimizer(trials, BudgetInfo())
        trials[sampled.id] = _trial(sampled)
    with pytest.raises(ValueError, match="is_compute_scaling"):
        optimizer(trials, BudgetInfo())
