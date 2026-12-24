# Optuna

[Optuna](https://github.com/optuna/optuna) is an open-source automatic hyperparameter optimization framework developed by Preferred Networks. It supports various sampling algorithms and pruning strategies, is widely used for hyperparameter search in machine learning and deep learning, and integrates seamlessly with frameworks such as PyTorch, TensorFlow, and LightGBM.

<!-- TODO: Add Optuna logo image -->

SwanLab supports experiment logging for Optuna. With `SwanLabCallback`, the hyperparameters and objective value of each trial are automatically recorded as a SwanLab run, and trials from the same study are grouped together for side-by-side comparison.

## 1. Installation

optuna is not a required dependency of SwanLab and needs to be installed separately:

```bash
pip install -U swanlab optuna
```

If you import the integration module without optuna installed, you will see the following hint:

```text
The Optuna integration requires the 'optuna' package. Please install it by running:
    pip install optuna
```

## 2. Import SwanLabCallback

```python
from swanlab.integration.optuna import SwanLabCallback
```

`SwanLabCallback` is a logging class adapted for `Optuna`. Pass it to the `callbacks` argument of `study.optimize`.

Parameters you can define:

- `metric_name`: the metric name for single-objective optimization, default `"value"`
- `metric_names`: a list of metric names for multi-objective optimization; its length must match the number of objectives, otherwise it falls back to generated names with a warning
- other keyword arguments (`project`, `workspace`, `mode`, `group`, `name`, `config`, `tags`, etc.) are consistent with `swanlab.init` and forwarded as-is

## 3. Basic Usage

Pass a `SwanLabCallback` to `study.optimize`; each finished trial produces one SwanLab run:

```python
import optuna
from swanlab.integration.optuna import SwanLabCallback


def objective(trial):
    x = trial.suggest_float("x", -10, 10)
    return (x - 2) ** 2


study = optuna.create_study(study_name="my-study")
study.optimize(
    objective,
    n_trials=20,
    callbacks=[SwanLabCallback(project="optuna-demo", mode="online")],
)
```

Behavior notes:

- **One run per trial**: each trial corresponds to one SwanLab run, named `trial-0`, `trial-1`, ... by default
- **Automatic grouping**: trials from the same study are grouped together (the group defaults to the study name) for side-by-side comparison
- **config**: `trial.params`, `trial_number`, and `FRAMEWORK=optuna` are written into the run's config
- **metrics**: the final return value of the objective is recorded as a metric; for single-objective optimization the default metric name is `value`

## 4. Multi-objective

For multi-objective optimization, use `metric_names` to name each objective:

```python
def objective(trial):
    x = trial.suggest_float("x", -10, 10)
    return x, -x


study = optuna.create_study(directions=["minimize", "maximize"])
study.optimize(
    objective,
    n_trials=20,
    callbacks=[SwanLabCallback(metric_names=["loss", "accuracy"])],
)
```

If `metric_names` is not provided, multi-objective metrics are auto-named `value_0`, `value_1`, ... ⚠️ When the length of `metric_names` does not match the number of objectives, a warning is emitted via `warnings.warn` and it falls back to the default naming.

## 5. Pruned and Failed Trials

- **Pruned**: the trial is tagged `PRUNED` and finishes normally
- **Failed**: the trial is tagged `FAIL` and finishes with `finish(state="crashed")`
- In both cases, if the trial has no value (`value` is `None`), no metric is recorded

> ⚠️ **Note**: `study.optimize` defaults to `catch=()`, so exceptions raised in the objective propagate directly and never reach the callback. A failed trial is only recorded when its exception type is included in `catch`:

```python
study.optimize(
    objective,
    n_trials=20,
    callbacks=[SwanLabCallback()],
    catch=(ValueError,),  # let ValueError reach the callback and be tagged FAIL
)
```

## 6. Complete Example

A complete example with a pruning demo:

```python
import math

import optuna
from swanlab.integration.optuna import SwanLabCallback

optuna.logging.set_verbosity(optuna.logging.WARNING)


def objective(trial):
    # Demonstrate pruning: the 0th trial is pruned right away
    if trial.number == 0:
        raise optuna.TrialPruned()
    lr = trial.suggest_float("lr", 1e-5, 1e-1, log=True)
    batch_size = trial.suggest_categorical("batch_size", [16, 32, 64])
    momentum = trial.suggest_float("momentum", 0.0, 0.99)
    # Fake objective: the closer the hyperparameters to the optimum, the lower the value
    ideal = abs(math.log10(lr) + 2) + (batch_size / 64) * 0.5 + (0.99 - momentum) * 0.1
    return ideal


study = optuna.create_study(study_name="my-study", direction="minimize")
study.optimize(
    objective,
    n_trials=10,
    callbacks=[SwanLabCallback(project="optuna-demo", mode="online")],
)

print(f"best value: {study.best_value:.4f}, best params: {study.best_params}")
```

<!-- TODO: Add demo screenshot -->

## 7. Real-time Logging (Initializing a Run Inside the Objective)

By default, the callback only records the final result once after each trial finishes. To log curves in real time (e.g., per-epoch loss), call `swanlab.init` and `swanlab.log` inside the objective yourself. The callback then records the trial's final result into this run and does **not** close it:

```python
import optuna
import swanlab
from swanlab.integration.optuna import SwanLabCallback


def objective(trial):
    lr = trial.suggest_float("lr", 1e-4, 1e-1, log=True)

    # Initialize the run yourself and log curves in real time
    swanlab.init(
        project="optuna-demo",
        mode="online",
        name=f"manual-trial-{trial.number}",
        reinit=True,  # finish the previous run before starting a new one across trials
    )

    loss = 2.0
    for epoch in range(1, 11):
        loss = loss * 0.9
        swanlab.log({"loss": loss, "epoch": epoch}, step=epoch)
        trial.report(loss, step=epoch)
        if trial.should_prune():
            # Do not call swanlab.finish(): the callback records the result and marks the state
            raise optuna.TrialPruned()

    # Do not finish either: the callback records the final result and keeps the run open
    return loss


study = optuna.create_study(
    study_name="realtime-study",
    direction="minimize",
    pruner=optuna.pruners.MedianPruner(n_warmup_steps=1),
)
study.optimize(
    objective,
    n_trials=3,
    callbacks=[SwanLabCallback(project="optuna-demo", mode="online")],
)
```

> 💡 In the active-run path, tags can only be set at `swanlab.init` time and cannot be added afterwards. Therefore the pruned / failed state falls back to the `trial_state` field in config (with value `PRUNED` / `FAIL`).

## 8. Known Limitations

- **Serial optimization only**: keep `study.optimize(n_jobs=1)`. SwanLab runs are process-global, and concurrent trials would collide.
- **Parameter precedence**: all keyword arguments of `SwanLabCallback` are forwarded to `swanlab.init`; explicitly passed `group` / `name` / `config` / `tags` take precedence over generated defaults.
- **Training curves must be logged manually**: the callback only fires after each trial finishes; for real-time curves, call `swanlab.log` inside the objective (see section 7).
