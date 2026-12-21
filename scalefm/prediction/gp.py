"""GP posterior prediction: a GP trained on the observed configurations, queried for
the best cost-feasible configuration at a compute budget.

One trained GP answers every target: `LOSS` is its posterior mean at that
configuration, `FULL` the configuration itself, and `COARSE` the configuration's
model size, with `n_data = flops / (6 * n_params)`.
"""

from __future__ import annotations

import logging
import os
import pickle
from collections.abc import Callable
from dataclasses import dataclass, field
from functools import partial
from pathlib import Path
from typing import TYPE_CHECKING, Any, Literal, TypeAlias

import numpy as np

if TYPE_CHECKING:
    from scalefm.optimizers.models.gp import KernelType

logger = logging.getLogger(__name__)


@dataclass
class GPPosteriorPredictionInfo:
    """Details of a GP posterior prediction at one compute budget."""

    num_trials_used: int
    target_flop: float
    predicted_loss: float
    constrained: bool  # True if a cost-feasible candidate was found
    # How many of the candidates cost within `target_flop * [1 - margin, 1]`
    num_candidates_in_band: int | None = None
    # The central `LOSS_INTERVAL` interval of the GP posterior of the loss at the
    # predicted config, as `PowerLawLossInfo` has it of the power law
    predicted_loss_lower: float | None = None
    predicted_loss_upper: float | None = None


#: The probability mass of the loss interval of a prediction.
LOSS_INTERVAL = 0.95

#: The standard normal quantile of the bounds of the `LOSS_INTERVAL` interval.
LOSS_INTERVAL_Z = 1.959963984540054


#: Version of the GP model, checkpoints of other versions are refit. Version 2 can
#: model `log(loss)`, version 3 predicts the interval of the loss.
GP_FIT_VERSION = 3

#: Candidate sampler of a fit with a `data_parameter_name`, part of the prediction
#: memo key so memos of other samplers aren't reused (the fit checkpoints are).
FLOP_BAND_SAMPLER = "flop_band_v1"


def gp_cache_path(cache_dir: Path, n_trials: int) -> Path:
    """Checkpoint path of the GP fit on the first `n_trials` trials."""
    # Versioned, so neither the fits nor the prediction memos of others are reused
    return cache_dir / f"fit_gp_v{GP_FIT_VERSION}_n{n_trials}.pt"


def gp_pred_cache_path(cache_path: Path) -> Path:
    """Path of the prediction memo stored next to the fit checkpoint `cache_path`."""
    return cache_path.with_name(cache_path.stem + "_preds.pkl")


@dataclass
class GPPosteriorFit:
    """A target-flop-independent trained GP posterior over observed configs.

    Training (the expensive part) doesn't depend on target_flop at all. Call
    `.predict(target_flop)` to draw a fresh Sobol candidate pool, evaluate the
    already-trained posterior over it, and select the best cost-feasible
    candidate for that budget -- without retraining the GP.
    """

    space: Any
    encoder: Any
    gp: Any
    cost_estimator: Callable
    num_trials_used: int
    x_train: Any
    y_train: Any
    mean_slope: float
    mean_bias: float
    min_flops: int
    # Whether the GP models log(loss), its posterior mean is then exponentiated to the
    # median of the predicted loss
    log_y: bool = False
    # Sidecar file memoizing predict() results per target_flop (set by
    # fit_gp_posterior when a fit cache path is given). Predicting is the slow part
    # (Sobol pool + a Python cost_estimator loop), and is deterministic in
    # target_flop, so results are persisted next to the fit checkpoint.
    pred_cache_path: Path | None = None
    # Seed of the study being predicted (e.g. 40 for <optimizer>/seed_40). Drives the
    # Sobol pool and RNGs. Required at predict time.
    seed: int | None = None
    # The parameter that sets the amount of training data. With it, candidates are
    # drawn on the target cost (see `_flop_band_candidates`), without it uniformly
    # over the whole space. Like `seed` it only matters at predict time, so it isn't
    # part of the fit checkpoint.
    data_parameter_name: str | None = None
    _pred_memo: dict | None = field(default=None, repr=False, compare=False)

    def _load_pred_memo(self) -> dict:
        if self._pred_memo is None:
            memo: dict = {}
            if self.pred_cache_path is not None and self.pred_cache_path.exists():
                try:
                    with self.pred_cache_path.open("rb") as f:
                        loaded = pickle.load(f)  # noqa: S301
                    if isinstance(loaded, dict):
                        memo = loaded
                except Exception:  # noqa: BLE001
                    memo = {}
            self._pred_memo = memo
        return self._pred_memo

    def _save_pred_memo(self) -> None:
        if self.pred_cache_path is None or self._pred_memo is None:
            return
        tmp = self.pred_cache_path.with_name(
            f"{self.pred_cache_path.name}.{os.getpid()}.tmp"
        )
        try:
            self.pred_cache_path.parent.mkdir(parents=True, exist_ok=True)
            with tmp.open("wb") as f:
                pickle.dump(self._pred_memo, f)
            tmp.replace(self.pred_cache_path)  # atomic: safe with parallel array jobs
        except Exception as e:  # noqa: BLE001
            logger.warning(
                "Warning: could not save GP prediction cache to"
                f" {self.pred_cache_path}: {e}"
            )
            tmp.unlink(missing_ok=True)

    def predict(
        self,
        target_flop: float,
        margin: float = 0.1,
        num_candidates: int = 2048,
    ) -> tuple[dict[str, Any], float, GPPosteriorPredictionInfo]:
        """Cached wrapper around `_predict_uncached`, keyed by the call arguments."""
        key: tuple = (float(target_flop), float(margin), int(num_candidates), self.seed)
        if self.data_parameter_name is not None:
            # The uniform sampler keeps the key it always had, so its memos still load
            key = (*key, FLOP_BAND_SAMPLER, self.data_parameter_name)
        memo = self._load_pred_memo()
        if key in memo:
            return memo[key]
        result = self._predict_uncached(target_flop, margin, num_candidates)
        memo[key] = result
        self._save_pred_memo()
        return result

    def _predict_uncached(
        self,
        target_flop: float,
        margin: float,
        num_candidates: int,
    ) -> tuple[dict[str, Any], float, GPPosteriorPredictionInfo]:
        """Draw Sobol candidates, evaluate the trained posterior over them, and
        pick the optimal config at or under target_flop, with the `LOSS_INTERVAL`
        interval of the posterior of its loss.

        With a `data_parameter_name` the candidates are drawn on the target cost (see
        `_flop_band_candidates`), otherwise uniformly over the whole search space, of
        which few land near ``target_flop``. Either way they are filtered by estimated
        cost so the result never exceeds ``target_flop`` (matching the
        cost-constrained candidate construction used by ``IT-modified-JES`` rather than
        optimizing the GP posterior unconstrained). The search first tries candidates
        within ``target_flop * [1 - margin, 1]`` and picks whichever minimizes
        predicted loss; if that band is empty it falls back to the best feasible
        candidate (``flops <= target_flop``); if no candidate is feasible at all, it
        falls back to the cheapest candidate found.
        """
        import random

        import torch

        if target_flop <= 0:
            raise ValueError("target_flop must be positive")

        # Seed every RNG from the study seed (so <optimizer>/seed_40 always uses 40),
        # making predictions reproducible per study.
        if self.seed is None:
            raise ValueError("GP posterior prediction requires a study seed")
        seed = int(self.seed)
        random.seed(seed)
        np.random.seed(seed)
        torch.manual_seed(seed)

        if self.data_parameter_name is None:
            candidate_set, decoded_candidates, flops = self._uniform_candidates(
                num_candidates, seed
            )
        else:
            candidate_set, decoded_candidates, flops = self._flop_band_candidates(
                target_flop, num_candidates, seed
            )
        if torch.isinf(flops).all():
            raise ValueError("cost_estimator failed for every Sobol candidate")

        with torch.no_grad():
            posterior = self.gp.posterior(candidate_set.unsqueeze(-2))
            mean = posterior.mean.squeeze(-1).squeeze(-1)
            std = posterior.variance.clamp_min(0.0).sqrt().squeeze(-1).squeeze(-1)
        # The interval is that of the latent loss, without the observation noise
        lower = mean - LOSS_INTERVAL_Z * std
        upper = mean + LOSS_INTERVAL_Z * std
        predicted_loss = mean
        if self.log_y:
            # The median and the quantiles of the loss, as exp is monotonic
            predicted_loss, lower, upper = mean.exp(), lower.exp(), upper.exp()

        lo = target_flop * (1.0 - margin)

        def _best_in(mask: torch.Tensor) -> int | None:
            idxs = mask.nonzero(as_tuple=True)[0]
            if idxs.numel() == 0:
                return None
            best_local = int(torch.argmin(predicted_loss[idxs]).item())
            return int(idxs[best_local].item())

        # 1. Prefer candidates in the target band, closest to budget: [lo, target_flop].
        in_band = (flops >= lo) & (flops <= target_flop)
        num_in_band = int(in_band.sum().item())
        logger.debug(
            f"GP posterior at {target_flop:.3e}: {num_in_band} of {len(flops)}"
            " candidates in the target band"
        )
        best_idx = _best_in(in_band)
        # 2. Fall back to any feasible candidate (flops <= target_flop).
        if best_idx is None:
            best_idx = _best_in(flops <= target_flop)
        constrained = best_idx is not None

        # 3. No feasible candidate at all -- use the cheapest one found.
        if best_idx is None:
            logger.info(
                "WARNING: No Sobol candidate had estimated cost <= target_flop. "
                "Falling back to the cheapest candidate found."
            )
            best_idx = int(torch.argmin(flops).item())

        best_config = decoded_candidates[best_idx]
        best_output = float(predicted_loss[best_idx].item())

        info = GPPosteriorPredictionInfo(
            num_trials_used=self.num_trials_used,
            target_flop=target_flop,
            predicted_loss=best_output,
            constrained=constrained,
            num_candidates_in_band=num_in_band,
            predicted_loss_lower=float(lower[best_idx].item()),
            predicted_loss_upper=float(upper[best_idx].item()),
        )
        return best_config, best_output, info

    def _sobol(self, columns: list[int], num_candidates: int, seed: int) -> Any:
        """`num_candidates` Sobol points over the encoded `columns`, seeded by `seed`."""
        import torch
        from botorch.utils.sampling import draw_sobol_samples

        domains = self.encoder.domains
        bounds = torch.tensor(
            [[domains[c].lower for c in columns], [domains[c].upper for c in columns]],
            dtype=torch.float64,
        )
        return (
            draw_sobol_samples(bounds=bounds, n=num_candidates, q=1, seed=seed)
            .squeeze(1)
            .to(dtype=torch.float64)
        )

    def _costs(self, configs: list[dict[str, Any]]) -> Any:
        """The cost of every config, `inf` where `cost_estimator` fails."""
        import torch

        flops = torch.full((len(configs),), float("inf"), dtype=torch.float64)
        for i, config in enumerate(configs):
            try:
                flops[i] = self.cost_estimator(**config)
            except Exception:  # noqa: BLE001, S112
                continue
        return flops

    def _uniform_candidates(
        self, num_candidates: int, seed: int
    ) -> tuple[Any, list[dict[str, Any]], Any]:
        """Sobol candidates over the whole space, with their configs and costs."""
        candidate_set = self._sobol(list(range(self.encoder.ndim)), num_candidates, seed)
        decoded = self.encoder.decode(candidate_set)
        return candidate_set, decoded, self._costs(decoded)

    def _flop_band_candidates(
        self, target_flop: float, num_candidates: int, seed: int
    ) -> tuple[Any, list[dict[str, Any]], Any]:
        """Sobol candidates over every parameter but the data one, each with the data
        that makes it cost `target_flop`, with their decoded configs and costs.

        A candidate that can't reach `target_flop` in the data range keeps the bound
        of the range nearest to it, and so falls out of the target band (onto the
        fallbacks of `_predict_uncached`).
        """
        import torch

        name = self.data_parameter_name
        assert name is not None
        if name not in self.encoder.index_of:
            raise ValueError(
                f"`data_parameter_name` must be one of {list(self.encoder.index_of)},"
                f" got '{name}'."
            )
        data_col = self.encoder.index_of[name]
        domain = self.space.searchables[name].domain
        other_cols = [c for c in range(self.encoder.ndim) if c != data_col]

        sobol = self._sobol(other_cols, num_candidates, seed)
        unit = torch.zeros((num_candidates, self.encoder.ndim), dtype=torch.float64)
        unit[:, other_cols] = sobol
        decoded = self.encoder.decode(unit)

        def cost_at(config: dict[str, Any], value: float | int) -> float:
            return float(self.cost_estimator(**{**config, name: value}))

        solved = 0
        for config in decoded:
            data = solve_data(
                partial(cost_at, config),
                target_flop,
                lower=float(domain.lower),
                upper=float(domain.upper),
                integer=bool(domain.round),
            )
            solved += data.solved
            config[name] = data.value
        logger.debug(
            f"GP posterior at {target_flop:.3e}: {solved} of {num_candidates}"
            f" candidates reach it in the range of '{name}'"
        )
        return self.encoder.encode(decoded), decoded, self._costs(decoded)


@dataclass
class SolvedData:
    """The data value `solve_data` found."""

    value: float | int
    # False if the budget is out of reach in the data range, `value` is then the
    # bound nearest to it (or the lower bound if the cost can't be estimated)
    solved: bool


def solve_data(
    cost: Callable[[float | int], float],
    budget: float,
    *,
    lower: float,
    upper: float,
    integer: bool = False,
    rtol: float = 1e-4,
    max_iter: int = 100,
) -> SolvedData:
    """The data value in `[lower, upper]` at which `cost` is `budget`, from below.

    Costs rise with data, so this bisects in log space, keeping the lower end at
    most `budget`, until its cost is within `rtol` of it. Integer values are rounded
    down, so their cost stays at most `budget` too.
    """

    def _value(x: float) -> float | int:
        # Clipped, as exp(log(bound)) may round past the bound
        x = min(max(x, lower), upper)
        return int(np.floor(x)) if integer else float(x)

    def _cost(x: float) -> float:
        try:
            return float(cost(_value(x)))
        except Exception:  # noqa: BLE001
            return float("nan")

    cost_lower, cost_upper = _cost(lower), _cost(upper)
    # Too large a model even at the least data, or one of unknown cost
    if not (cost_lower <= budget and np.isfinite(cost_upper)):
        return SolvedData(_value(lower), solved=False)
    if cost_upper <= budget:  # Too small a model, even at the most data
        return SolvedData(_value(upper), solved=cost_upper >= budget * (1 - rtol))

    lo, hi = np.log(lower), np.log(upper)  # cost(lo) <= budget < cost(hi)
    cost_lo = cost_lower
    for _ in range(max_iter):
        if cost_lo >= budget * (1 - rtol):
            break
        mid = 0.5 * (lo + hi)
        spent = _cost(float(np.exp(mid)))
        if spent <= budget:  # False for a cost that can't be estimated, nan
            lo, cost_lo = mid, spent
        else:
            hi = mid
    return SolvedData(_value(float(np.exp(lo))), solved=cost_lo >= budget * (1 - rtol))


#: The prior mean of the GP, the one of `BayesianOptimization.prior_mean` the observations
#: were acquired with.
PriorMean = Literal["power_law", "zero"]

#: The kernel of the numerical HPs of the GP, the one of `BayesianOptimization.kernel`
#: the observations were acquired with, see `scalefm.optimizers.models.gp.KernelType`.
#: For annotations only, as this module imports torch lazily.
Kernel: TypeAlias = "KernelType"


def _model_info(
    *, log_y: bool, prior_mean: PriorMean = "power_law", kernel: Kernel = "cost_ml"
) -> dict[str, Any]:
    """What a checkpoint stores of the GP model, to only load matching ones."""
    info: dict[str, Any] = {"version": GP_FIT_VERSION, "log_y": log_y, "kernel": kernel}
    # Only when not the default, as the checkpoints written before it have none
    if prior_mean != "power_law":
        info["prior_mean"] = prior_mean
    return info


def _train_gp(
    *,
    space: Any,
    configs: list[dict[str, Any]],
    losses: list[float],
    cost_estimator: Callable,
    log_y: bool = True,
    prior_mean: PriorMean = "power_law",
    kernel: Kernel = "cost_ml",
    seed: int | None = None,
) -> GPPosteriorFit:
    """Train a GP on observed configs/losses. Independent of any target_flop.

    The GP is the one `BayesianOptimization` builds with `prior_mean` and `kernel`, see
    `make_single_obj_gp()`. With a `seed` the fit is reproducible, as it restarts from
    hyperparameters sampled from their priors when it fails. The global torch RNG is
    left as it was.
    """
    import torch

    from scalefm.optimizers.models.gp import fit_gp, make_single_obj_gp
    from scalefm.space import ConfigEncoder
    from scalefm.utils.power_law import fit_power_law_mean_params

    if cost_estimator is None:
        raise ValueError("cost_estimator is required for GP posterior prediction")

    parameters = space.searchables
    encoder = ConfigEncoder.from_parameters(parameters)

    valid = [
        (c, float(loss))
        for c, loss in zip(configs, losses, strict=False)
        if np.isfinite(float(loss))
    ]
    if len(valid) < 2:
        raise ValueError(f"Need at least 2 finite loss values, got {len(valid)}")

    valid_configs, valid_losses = zip(*valid, strict=False)

    x_train = encoder.encode(list(valid_configs))
    y_train = torch.tensor(valid_losses, dtype=torch.float64).unsqueeze(-1)

    # Fit a power law to determine the GP mean prior, matching the scaling-law
    # kernel used by BayesianOptimization.sample_candidates. Unused by the zero mean.
    mean_params = fit_power_law_mean_params(valid_configs, valid_losses, cost_estimator)

    with torch.random.fork_rng(devices=[]):
        if seed is not None:
            torch.manual_seed(int(seed))
        gp = make_single_obj_gp(
            x=x_train,
            y=y_train,
            encoder=encoder,
            prior_mean=prior_mean,
            cost_estimator=cost_estimator,
            min_cost=mean_params.min_flops,
            mean_slope=mean_params.slope,
            mean_bias=mean_params.intercept,
            log_y=log_y,
            kernel=kernel,
        )
        fit_gp(gp)
    gp.eval()

    return GPPosteriorFit(
        space=space,
        encoder=encoder,
        gp=gp,
        cost_estimator=cost_estimator,
        num_trials_used=len(valid),
        x_train=x_train,
        y_train=y_train,
        mean_slope=mean_params.slope,
        mean_bias=mean_params.intercept,
        min_flops=mean_params.min_flops,
        log_y=gp.log_y,
    )


def _save_gp_fit(
    path: Path, n_trials: int, fit: GPPosteriorFit, model_info: dict[str, Any]
) -> None:
    import torch

    path.parent.mkdir(parents=True, exist_ok=True)
    try:
        torch.save(
            {
                "n_trials": n_trials,
                "gp_state_dict": fit.gp.state_dict(),
                "x_train": fit.x_train,
                "y_train": fit.y_train,
                "mean_slope": fit.mean_slope,
                "mean_bias": fit.mean_bias,
                "min_flops": fit.min_flops,
                "model_info": model_info,
            },
            path,
        )
    except Exception as e:  # noqa: BLE001
        logger.warning(f"Warning: could not save GP fit cache to {path}: {e}")


def _load_gp_fit(
    path: Path,
    n_trials: int,
    *,
    space: Any,
    cost_estimator: Callable,
    log_y: bool = True,
    prior_mean: PriorMean = "power_law",
    kernel: Kernel = "cost_ml",
) -> GPPosteriorFit | None:
    import torch

    from scalefm.optimizers.models.gp import make_single_obj_gp
    from scalefm.space import ConfigEncoder

    if not path.exists():
        return None
    try:
        checkpoint = torch.load(path, weights_only=True)
        if int(checkpoint["n_trials"]) != n_trials:
            return None
        if checkpoint.get("model_info") != _model_info(
            log_y=log_y, prior_mean=prior_mean, kernel=kernel
        ):
            return None

        encoder = ConfigEncoder.from_parameters(space.searchables)
        x_train = checkpoint["x_train"]
        y_train = checkpoint["y_train"]
        gp = make_single_obj_gp(
            x=x_train,
            y=y_train,
            encoder=encoder,
            prior_mean=prior_mean,
            cost_estimator=cost_estimator,
            min_cost=checkpoint["min_flops"],
            mean_slope=checkpoint["mean_slope"],
            mean_bias=checkpoint["mean_bias"],
            log_y=log_y,
            kernel=kernel,
        )
        gp.load_state_dict(checkpoint["gp_state_dict"])
        gp.eval()

        return GPPosteriorFit(
            space=space,
            encoder=encoder,
            gp=gp,
            cost_estimator=cost_estimator,
            num_trials_used=n_trials,
            x_train=x_train,
            y_train=y_train,
            mean_slope=checkpoint["mean_slope"],
            mean_bias=checkpoint["mean_bias"],
            min_flops=checkpoint["min_flops"],
            log_y=gp.log_y,
            pred_cache_path=gp_pred_cache_path(path),
        )
    except Exception:  # noqa: BLE001
        return None


def fit_gp_posterior(  # noqa: PLR0913
    *,
    space: Any,
    configs: list[dict[str, Any]],
    losses: list[float],
    cost_estimator: Callable,
    cache_path: Path | None = None,
    override: bool = False,
    seed: int | None = None,
    log_y: bool = True,
    prior_mean: PriorMean = "power_law",
    kernel: Kernel = "cost_ml",
    data_parameter_name: str | None = None,
) -> GPPosteriorFit:
    """Fit (or load from cache) a GP posterior over `configs`/`losses`.

    `log_y` is handed to `make_default_single_obj_gp()`, see there. `prior_mean` and
    `kernel` are the ones the optimizer acquired the observations with, see
    `make_single_obj_gp()`; a checkpoint only loads with the same ones.
    `data_parameter_name` is the parameter that sets the amount of training data,
    with it the candidates of `.predict()` are drawn on the target cost. It only
    affects predictions, so checkpoints load whichever it is.

    Caching, when `cache_path` is given, is keyed by `n_trials = len(configs)`
    only -- never by target_flop, since training doesn't depend on it. Call
    `.predict(target_flop)` on the result to acquire a point for any target
    without retraining. Pass `override=True` to ignore any cached fit and
    retrain from scratch, overwriting the cache file with the new result.
    """
    if seed is None:
        raise ValueError(
            "fit_gp_posterior requires a study seed (e.g. 40 for <optimizer>/seed_40)"
        )
    n_trials = len(configs)

    if cache_path is not None and not override:
        cached = _load_gp_fit(
            cache_path,
            n_trials,
            space=space,
            cost_estimator=cost_estimator,
            log_y=log_y,
            prior_mean=prior_mean,
            kernel=kernel,
        )
        if cached is not None:
            cached.seed = seed
            cached.data_parameter_name = data_parameter_name
            return cached

    fit = _train_gp(
        space=space,
        configs=configs,
        losses=losses,
        cost_estimator=cost_estimator,
        log_y=log_y,
        prior_mean=prior_mean,
        kernel=kernel,
        seed=seed,
    )

    fit.seed = seed
    fit.data_parameter_name = data_parameter_name
    if cache_path is not None:
        _save_gp_fit(
            cache_path,
            n_trials,
            fit,
            _model_info(log_y=log_y, prior_mean=prior_mean, kernel=kernel),
        )
        # A memo of an earlier fit at this path would no longer match the new fit
        gp_pred_cache_path(cache_path).unlink(missing_ok=True)

    return fit


def fit(  # noqa: PLR0913
    *,
    space: Any,
    configs: list[dict[str, Any]],
    losses: list[float],
    cost_estimator: Callable,
    cache_dir: Path | None = None,
    seed: int | None = None,
    override: bool = False,
    log_y: bool = True,
    prior_mean: PriorMean = "power_law",
    kernel: Kernel = "cost_ml",
    data_parameter_name: str | None = None,
) -> GPPosteriorFit:
    """`fit_gp_posterior` with its checkpoint at `gp_cache_path(cache_dir, len(configs))`.

    The checkpoint only depends on the trial prefix, so every target shares it.
    """
    cache_path = gp_cache_path(cache_dir, len(configs)) if cache_dir is not None else None
    return fit_gp_posterior(
        space=space,
        configs=configs,
        losses=losses,
        cost_estimator=cost_estimator,
        cache_path=cache_path,
        seed=seed,
        override=override,
        log_y=log_y,
        prior_mean=prior_mean,
        kernel=kernel,
        data_parameter_name=data_parameter_name,
    )


def predict_loss(
    fit: GPPosteriorFit, target_flop: float
) -> tuple[float, GPPosteriorPredictionInfo]:
    """The GP posterior mean loss at the best config for `target_flop`."""
    _best_config, predicted_loss, info = fit.predict(target_flop)
    return predicted_loss, info


def predict_coarse(
    fit: GPPosteriorFit, params_estimator: Callable, target_flop: float
) -> tuple[tuple[float, float], GPPosteriorPredictionInfo]:
    """The `(n_params, n_data)` of the best config for `target_flop`."""
    best_config, _, info = fit.predict(target_flop)
    n_param = float(params_estimator(**best_config))
    if not np.isfinite(n_param) or n_param <= 0:
        raise ValueError(
            "params_estimator returned a non-positive value for the GP-predicted config"
        )
    n_data = float(target_flop / (6.0 * n_param))
    if not np.isfinite(n_data) or n_data <= 0:
        raise ValueError("Could not derive a positive n_data from GP-predicted n_param")
    return (n_param, n_data), info


def predict_full(fit: GPPosteriorFit, target_flops: float) -> dict[str, Any]:
    """The best config for `target_flops`, with its predicted loss."""
    best_config, predicted_loss, info = fit.predict(target_flops)
    return {
        "extrapolated_config": best_config,
        "predicted_loss": predicted_loss,
        "gp_posterior_info": info,
        "pareto_ids": [],
        "pareto_configs": [],
        "pareto_flops": [],
        "pareto_losses": [],
        "pareto_fit_start": 0,
    }
