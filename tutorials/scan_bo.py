# ---
# jupyter:
#   jupytext:
#     text_representation:
#       extension: .py
#       format_name: light
#       format_version: '1.5'
#       jupytext_version: 1.16.4
#   kernelspec:
#     display_name: Python 3
#     language: python
#     name: python3
# ---

# # ScAn-BO: Bayesian Optimization Aimed at the Target Compute
#
# **ScAn-BO** acquires the runs of a scaling study with Bayesian optimization aimed at a
# target compute. It tunes the model size and data together with the other training
# hyperparameters, and picks the runs that tell it most about the best loss at the
# target. It then predicts that loss, how uncertain it is, and the config that reaches
# it.
#
# <p align="center"><img src="static/scan_bo_loss_over_cost.png" width="420"><br><b>ScAn-BO</b>: the Gaussian process of its runs, extrapolated to the target with its 95% interval</p>
#
# It runs on the same TabPFN surrogate benchmark, pipeline and search space as the
# [ScaleFM demo](scalefm_demo.ipynb).

# ## Installation
# Requires Python 3.11+. In Colab, run the cell below; locally, see the
# [README](README.md).

# !git clone --depth 1 https://github.com/automl/scalefm.git /content/scalefm_repo
# %cd /content/scalefm_repo/tutorials
# !pip install -e /content/scalefm_repo
# CARBS is not on PyPI, so it is installed from GitHub
# !pip install "carbs @ git+https://github.com/imbue-ai/carbs@8f7fee08658ad567d9dd6b6233247bc37d9962ea"
# Surrogate benchmark of TabPFN, it makes every run take a fraction of a second
# !pip install scan-bench

# +
import logging
import os

# The surrogates run in forked worker processes later on, which needs a single
# OpenMP thread (set before they load)
os.environ["OMP_NUM_THREADS"] = "1"
import warnings
from pathlib import Path

from IPython.display import Image, display
from scan_bench import TabPFNTarget

import scalefm
import tabpfn_scan_bench as tabpfn

logging.basicConfig(level=logging.WARNING)
logging.getLogger("scalefm").setLevel(logging.INFO)
warnings.filterwarnings("ignore")
# -

# ## The pipeline
#
# `evaluate_pipeline` is the function `scalefm.acquire` calls with every config. It
# trains a model and returns what the scaling analysis needs: the loss to minimize, the
# training cost, the model size and data, and optionally downstream performances and
# the inference cost.
#
# Here, the surrogate benchmark of `scan_bench` stands in for the training: it predicts
# what a TabPFN training run would reach, its validation loss and its negative
# log-likelihood on real tabular datasets, a **downstream** metric.

# +
loss_benchmark = tabpfn.get_benchmark(TabPFNTarget.VAL_LOSS)
nll_benchmark = tabpfn.get_benchmark(TabPFNTarget.NLL)  # Fitted on first use, ~20s


def evaluate_pipeline(**config) -> dict:
    """Train TabPFN with `config`, here: ask the surrogates what it would reach."""
    run = tabpfn.build_config(**config)
    flops_per_cell = tabpfn.flops_estimator(**{**config, "total_cells": 1})
    return {
        "objective_to_minimize": loss_benchmark.query(run)["predictions"]["mean"],
        "cost": flops_per_cell * run.total_cells,  # Training FLOPs
        "inference_cost": flops_per_cell / 3,  # FLOPs of a forward pass over one cell
        "n_params": tabpfn.parameters_estimator(**config),
        "n_data": run.total_cells,
        "downstream_performances": {
            "real_nll": nll_benchmark.query(run)["predictions"]["mean"]
        },
    }


# -

# ## The search space
#
# The search space is the most important design decision in a study. It defines every
# parameter of a run: its type, its scale (log, linear, ...), its range and its
# constraints. If it is badly defined, no optimizer can make up for it. Mark the
# parameters that drive compute cost with `is_compute_scaling=True`: the scaling
# optimizers lay out their runs along these axes.
#
# The model size is determined by `embedding_size` and `num_layers`, the amount of data by
# `total_cells`.

class TabPFNSpace(scalefm.PipelineSpace):
    # Compute-scaling parameters: the model size and the data
    total_cells = scalefm.Integer(2**20, 2**35, log=True, log_base=2, is_compute_scaling=True)
    embedding_size = scalefm.Integer(4, 256, log=True, log_base=2, is_compute_scaling=True)
    num_layers = scalefm.Integer(2, 32, log=True, log_base=2, is_compute_scaling=True)
    # The other hyperparameters
    effective_batch_size = scalefm.Integer(16, 256, log=True, log_base=2)
    lr = scalefm.Float(1e-4, 5e-2, log=True)


# The runs may spend a FLOP budget, at most a tenth of it each, and we predict at a
# target 20x the most a single run may cost.

# +
RESULTS = Path("results/scaling_tutorial")

MAX_COST_PER_RUN = 2.8e14
BUDGET = MAX_COST_PER_RUN * 10
TARGET = 5.6e15
# -

# ## Acquisition with ScAn-BO
#
# ScAn-BO is Bayesian optimization with scaling-specific parts: an information-theoretic
# acquisition aimed at `target_cost`, and a Gaussian process built for scaling. By
# default its prior mean is a power law in the cost (`prior_mean="power_law"`), and its
# kernel (`kernel="cost_ml"`) compares configs by their log cost and by how they spend
# about the same cost. After the initial design, a fifth of the runs are drawn at random
# (`epsilon=0.2`), under the same cost caps, so that it keeps exploring.
#
# It fits a model to the runs before choosing the next one, which takes time (about a
# minute per run here), and needs earlier results to choose well, so by default it runs
# one run after the other. It also runs on parallel workers, as in section 5 of the
# demo, with the same `optimizer`.

# +
SCAN_BO = RESULTS / "scan_bo"
SCAN_BO_OPTIMIZER = (
    "bayesian_optimization",
    {
        "acquisition_func_type": "IT-SCAN-JES",
        "target_cost": TARGET,
        "budget_schedule": "left_budget_contraction",
    },
)

tabpfn.set_seed(0)
scalefm.acquire(
    evaluate_pipeline=evaluate_pipeline,
    pipeline_space=TabPFNSpace(),
    root_directory=SCAN_BO,
    optimizer=SCAN_BO_OPTIMIZER,
    cost_estimator=tabpfn.flops_estimator,
    max_cost_per_config=MAX_COST_PER_RUN,
    total_cost_to_spend=BUDGET,
    overwrite_root_directory=True,
)

full, _ = scalefm.status(SCAN_BO)
print(f"{len(full)} runs, {full['cost'].sum():.2e} FLOPs,"
      f" best loss {full['objective_to_minimize'].min():.3f}")
# -

# ## Prediction with `gp_posterior`
#
# ScAn-BO's own predictor, `gp_posterior`, which `predictor="auto"` picks, fits the same
# Gaussian process the optimizer used to all the runs, and searches it for the best
# config that costs the target. `data_parameter_name` names the parameter that sets the
# amount of data, so that every model size it considers gets the data that spends the
# target compute. It needs the estimators to turn a config into its model size and
# cost. Besides the loss, it predicts how uncertain it is: `loss_interval` is the 95%
# interval of the Gaussian process at the predicted config.

(prediction,) = scalefm.predict(
    SCAN_BO, target_costs=[TARGET],
    params_estimator=tabpfn.parameters_estimator, cost_estimator=tabpfn.flops_estimator,
    data_parameter_name="total_cells",
    cache_dir=SCAN_BO / "gp_cache",
)
lower, upper = prediction.loss_interval
print(f"C={TARGET:.1e}: predicted loss {prediction.loss:.3f} (95% interval"
      f" {lower:.3f} to {upper:.3f}), N*={prediction.n_params:.2e},"
      f" D*={prediction.n_data:.2e}")
print("config:", prediction.config)

# In the loss plot, the fit is solid over the runs and dashed beyond the largest one. The
# shaded band around it is its 95% interval, which widens the further it lies beyond the
# runs, and the bar through the prediction is the interval at the target:

display(Image(filename=SCAN_BO / "summary/pre_train/loss_over_cost.png", width=480))

# ## Does the prediction hold?
#
# On the benchmark we can check the prediction: train the predicted config and compare
# its loss with the predicted one and its 95% interval. The reference is the surrogate's
# own best config at the target, which `tabpfn.reference_optimum` finds by searching the
# benchmark directly.

reference = tabpfn.reference_optimum(TARGET)
result = evaluate_pipeline(**prediction.config)
evaluated = result["objective_to_minimize"]
inside = "inside" if lower <= evaluated <= upper else "outside"
print(f"predicted loss {prediction.loss:.3f} (95% interval {lower:.3f} to {upper:.3f})")
print(f"evaluated loss {evaluated:.3f} at {result['cost']:.2e} FLOPs, {inside} the interval")
print(f"reference loss {reference.loss:.3f}, the best at the target")
