# Running a ScAn-BO scaling study with ScaleFM

This guide is for coding agents asked to run a scaling study with the installed `scalefm`
library using **ScAn-BO**: Bayesian optimization that tunes the model size, the data and
the training hyperparameters together, and spends a compute budget on the runs that tell
it most about the best loss at a larger **target compute**. It ends with a prediction at
that target: the loss, its 95% interval, the model size and data, and the full config.

## 1. Get these from the user before writing code

Ask for anything missing; do not guess the budget or the target.

| What | Why |
|---|---|
| The training entry point: a function or script that trains one config and returns its validation loss | It becomes `evaluate_pipeline` |
| The hyperparameters to tune, with ranges | They become the `PipelineSpace` |
| Which of them set the model size and the amount of data | They are marked `is_compute_scaling=True` |
| A cost estimator: the training cost (e.g. FLOPs) of a config, computable **before** training | ScAn models the loss over the cost, caps runs and weighs the acquisition with it |
| `TARGET`: the compute to predict at | Usually 10-100x the largest run |
| `BUDGET`: the total cost of all runs | `total_cost_to_spend` |
| `MAX_COST_PER_RUN`: the most a single run may cost | `max_cost_per_config`, often `BUDGET / 10` |
| Where it runs: locally, or as cluster jobs | Picks the sync or the async workflow below |

## 2. The study, run in one process

```python
from pathlib import Path

import scalefm

ROOT = Path("results/scan_bo")  # All state lives here, re-running the script resumes
TARGET = 1e21  # The compute to predict at
MAX_COST_PER_RUN = 1e19
BUDGET = 1e20


class Space(scalefm.PipelineSpace):
    # Model size and data: compute-scaling, on a log scale
    width = scalefm.Integer(256, 4096, log=True, log_base=2, is_compute_scaling=True)
    n_layers = scalefm.Integer(4, 48, log=True, log_base=2, is_compute_scaling=True)
    n_tokens = scalefm.Integer(10**8, 10**11, log=True, is_compute_scaling=True)
    # The other hyperparameters
    lr = scalefm.Float(1e-4, 1e-2, log=True)
    batch_size = scalefm.Integer(64, 1024, log=True, log_base=2)
    # A fixed value is a plain class attribute
    warmup_steps = 1000


def estimate_flops(width: int, n_layers: int, n_tokens: int) -> float:
    """Called as `estimate_flops(**config)`, it gets only the parameters it names."""
    return 6 * (12 * n_layers * width**2) * n_tokens


def evaluate_pipeline(width, n_layers, n_tokens, lr, batch_size, warmup_steps) -> dict:
    val_loss, n_params = train_and_eval(...)  # The user's training code
    return {
        "objective_to_minimize": val_loss,
        "cost": estimate_flops(width, n_layers, n_tokens),  # Same units as the estimator
        "n_params": n_params,  # Model size and data, for the scaling plots
        "n_data": n_tokens,
    }


scalefm.acquire(
    evaluate_pipeline=evaluate_pipeline,
    pipeline_space=Space(),
    root_directory=ROOT,
    optimizer=(
        "bayesian_optimization",
        {
            "acquisition_func_type": "IT-SCAN-JES",
            "target_cost": TARGET,
            "budget_schedule": "left_budget_contraction",
        },
    ),
    cost_estimator=estimate_flops,
    max_cost_per_config=MAX_COST_PER_RUN,
    total_cost_to_spend=BUDGET,
)

(prediction,) = scalefm.predict(
    ROOT,
    target_costs=[TARGET],
    params_estimator=lambda width, n_layers, **_: 12 * n_layers * width**2,
    cost_estimator=estimate_flops,
    data_parameter_name="n_tokens",  # The parameter that sets the amount of data
    cache_dir=ROOT / "gp_cache",
)
low, high = prediction.loss_interval
print(f"loss {prediction.loss:.3f} (95% interval {low:.3f} to {high:.3f})")
print(f"N*={prediction.n_params:.2e}, D*={prediction.n_data:.2e}")
print("config:", prediction.config)
```

`predict()` picks ScAn's own predictor, `"gp_posterior"`, from the run: the Gaussian
process the optimizer used, queried for the best config whose cost lies just below the
target. It needs the `cost_estimator`, and the `params_estimator` (the model size of a
config) for `n_params` and `n_data`. Always pass `data_parameter_name`: with it, every
model size the predictor considers gets the data that spends the target cost. Without
it, the candidates are drawn over the whole space, few of them cost about the target,
and the prediction and the fit in the plots are noisy.

## 3. Rules that keep the study valid

- **Keep the defaults.** ScAn-BO's Gaussian process has a power law in the cost as its
  prior mean (`prior_mean="power_law"`) and the `"cost_ml"` kernel in the log cost
  (`kernel="cost_ml"`). After the initial design, a fifth of the runs are drawn at random
  (`epsilon=0.2`). Change them only if the user asks.
- **The cost estimator decides everything.** It must grow with the model size and the
  data, and give the same units as the `cost` the runs report. A wrong estimator gives
  wrong caps and a wrong prediction. Check it on a few configs before starting.
- **Use numerical hyperparameters.** With a categorical one, the kernel falls back from
  `"cost_ml"` to `"matern_linear"`, which ignores the cost. Fix categoricals that do
  not matter as constants.
- **Use log scales** for the model size, the data, the learning rate and the batch size.
- **No fidelities.** Bayesian optimization does not support them; set them as constants.
- **`target_cost` is required** and may lie far above `max_cost_per_config`: it is the
  scale to extrapolate to, not one to train at.
- **The end of the budget is normal.** With `budget_schedule="left_budget_contraction"`,
  the worker stops once the budget left is below the cheapest config the schedule
  samples, logged as `Worker ... stops: Only ... of the cost budget ... is left`.
- **Resuming:** re-run the same script with the same `root_directory`. Never pass
  `overwrite_root_directory=True` to a study you want to keep: it deletes it.
- **It is sequential and slow by design.** Each config after the initial design refits
  the Gaussian process and optimizes the acquisition, about a minute on a CPU,
  besides the training itself. Run it in the background and report progress with
  `scalefm.status(ROOT, print_summary=True)`.
- **On a cluster, never train on a login node.** Use the async workflow below.

## 4. On a cluster: the async workflow

With `is_async=True`, `acquire()` only samples configs; each one is trained as a job that
reports its result with `scalefm.save_pipeline_results()`. ScAn chooses each config from
the results so far, so sample in **small rounds** after the previous round has reported:

```python
scalefm.acquire(
    pipeline_space=Space(),
    root_directory=ROOT,
    optimizer=(...),  # As above
    cost_estimator=estimate_flops,
    max_cost_per_config=MAX_COST_PER_RUN,
    total_cost_to_spend=BUDGET,
    is_async=True,
    worker_evaluations_to_spend=1,  # One config per round
)
for pipeline_id, config in scalefm.fetch_pending_trials(ROOT, n=1):
    submit_job(pipeline_id, config)  # e.g. sbatch, passing ROOT and pipeline_id
    scalefm.mark_trial_evaluating(ROOT, pipeline_id)
```

and in the training job:

```python
scalefm.save_pipeline_results(
    user_result={
        "objective_to_minimize": val_loss,
        "cost": flops,
        "n_params": n_params,
        "n_data": n_tokens,
    },
    pipeline_id=pipeline_id,
    root_directory=ROOT,
)
```

To run several local workers instead, start the same script in several processes with
the same `root_directory`; they coordinate through file locks in it.

## 5. What to show the user

`predict()` writes the plots and tables to `ROOT/summary/`:

- `pre_train/loss_over_cost.png`: every run, the Pareto frontier, the fit out to the
  target with its 95% interval as a shaded band, and the prediction at the target with
  its interval as a bar.
- `pre_train/parameters/<name>_over_cost.png`: each hyperparameter of the runs over the
  cost, with the predicted value at the target.
- `pre_train/predictions_over_cost.csv`: the predicted loss, its interval bounds
  (`loss_lower`, `loss_upper`), the model size, the data and the config at the target.
- `full.csv`: every run, also returned as a DataFrame by `full, _ = scalefm.status(ROOT)`.

Report the number of runs and the budget spent, the best loss so far, and the predicted
loss with its interval and config at the target. A wide interval means the runs are too
few or too far below the target to trust the prediction.

A complete, runnable example on a surrogate benchmark (no GPU needed) is the ScAn-BO
tutorial, `tutorials/scan_bo.py` in the [repository](https://github.com/automl/scalefm).
