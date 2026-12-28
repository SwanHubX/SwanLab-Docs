# Optuna

[Optuna](https://github.com/optuna/optuna) is an open-source automatic hyperparameter optimization framework developed by Preferred Networks. It supports a variety of sampling algorithms and pruning strategies, is widely used for hyperparameter search in machine learning and deep learning, and integrates seamlessly with frameworks such as PyTorch, TensorFlow, and LightGBM.

![optuna](https://swanlab-docs-1301372061.cos.ap-beijing.myqcloud.com/assets/en/guide_cloud/integration/optuna/logo.png)

You can use Optuna for automatic hyperparameter search while leveraging SwanLab for experiment tracking and visualization.

## 1. Installation

If you haven't installed Optuna yet, install both packages together:

```bash
pip install -U swanlab optuna
```

## 2. Import SwanLabCallback

```python
from swanlab.integration.optuna import SwanLabCallback
```

`SwanLabCallback` is a logging class designed for Optuna. Available parameters include:

- `metric_name`: metric name for single-objective optimization (default: `"value"`)
- `metric_names`: list of metric names for multi-objective optimization; if its length doesn't match the number of objectives, SwanLab warns and falls back to default names (`value_0`, `value_1`, ...) instead of raising an error
- `log_trial_duration`: whether to log the trial duration in seconds as `optuna/duration_seconds` (default: `False`)
- Other parameters consistent with `swanlab.init` (such as `project`, `workspace`, `mode`, `group`, `name`, `config`, `tags`, etc.)

## 3. Pass to `study.optimize`

Pass `SwanLabCallback` to the `callbacks` argument of `study.optimize`. Each finished trial automatically creates a corresponding SwanLab run:

```python
import optuna
from swanlab.integration.optuna import SwanLabCallback

study = optuna.create_study(study_name="my-study")
study.optimize(
    objective,
    n_trials=20,
    callbacks=[SwanLabCallback(project="optuna-demo", mode="online")],
)
```

SwanLab automatically logs the following:

- **Experiment grouping**: trials from the same study are grouped together (defaulting to `study_name`) for side-by-side comparison.
- **Run naming**: each trial is named `trial-{number}` by default. If you pass a custom `name`, SwanLab appends `-trial-{number}` so runs in the same study stay distinct. If the result would exceed 512 characters, the base name is truncated and the suffix is kept.
- **Hyperparameters & metadata**: each trial's parameters (`trial.params`), `trial_number`, and `FRAMEWORK=optuna` are saved to the run's config.
- **Objective metrics**: the return value of `objective` is logged as a metric (defaulting to `value` for single-objective optimization).

> Tip: Keep serial optimization (`n_jobs=1`) so concurrent trials do not conflict over process-global SwanLab state.

## 4. Complete Example

```python
import math
import optuna
from swanlab.integration.optuna import SwanLabCallback

optuna.logging.set_verbosity(optuna.logging.WARNING)


def objective(trial):
    # Demonstrate pruning: prune trial 0 right away
    if trial.number == 0:
        raise optuna.TrialPruned()

    lr = trial.suggest_float("lr", 1e-5, 1e-1, log=True)
    batch_size = trial.suggest_categorical("batch_size", [16, 32, 64])
    momentum = trial.suggest_float("momentum", 0.0, 0.99)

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

## 5. Advanced Usage

### Multi-objective Optimization

For multi-objective optimization, use `metric_names` to name each returned objective. If omitted, metrics are automatically named `value_0`, `value_1`, etc.:

```python
def objective(trial):
    x = trial.suggest_float("x", -10, 10)
    return x, -x


study = optuna.create_study(directions=["minimize", "maximize"])
study.optimize(
    objective,
    n_trials=20,
    callbacks=[SwanLabCallback(project="optuna-demo", metric_names=["loss", "accuracy"])],
)
```

### Real-time Curve Logging

By default, the callback logs the final result after each trial finishes. To log per-epoch curves in real time during training, decorate `objective` with `@callback.track_in_swanlab()`. The decorator automatically manages the SwanLab run lifecycle for each trial: it creates the run before the trial starts and finalizes it when the trial ends (including normal completion, pruning, and exceptions). Then `objective` only needs to call `swanlab.log()` without manually calling `swanlab.init()` or `swanlab.finish()`, or handling the run on pruning or exceptions:

```python
import optuna
import swanlab
from swanlab.integration.optuna import SwanLabCallback

callback = SwanLabCallback(project="optuna-demo", mode="online")


@callback.track_in_swanlab()
def objective(trial):
    lr = trial.suggest_float("lr", 1e-4, 1e-1, log=True)

    loss = 2.0
    for epoch in range(1, 11):
        loss = loss * 0.9
        swanlab.log({"loss": loss, "epoch": epoch}, step=epoch)
        trial.report(loss, step=epoch)
        if trial.should_prune():
            raise optuna.TrialPruned()

    return loss


study = optuna.create_study(
    study_name="realtime-study",
    direction="minimize",
    pruner=optuna.pruners.MedianPruner(n_warmup_steps=1),
)
study.optimize(objective, n_trials=3, callbacks=[callback])
```

With the decorator, runs for trials that finish normally or are pruned end with state `success`. If `objective` raises any exception other than `TrialPruned`, the decorator marks the run as `crashed`, or `aborted` for `KeyboardInterrupt`, writes `trial_state=FAIL` to config, and re-raises the exception.

If an active run already exists from a manual `swanlab.init()` call, the decorator reuses it and leaves it open. You can also skip the decorator and call `swanlab.init()` and `swanlab.log()` inside `objective` as usual. The callback will then append the final result to the active run. If you want a new run for every trial, pass `reinit=True` to `swanlab.init()`.

When using the decorator, do not call `swanlab.finish()` inside `objective`, or the run ends early and the final metrics are not logged. If you create runs manually without the decorator and call `swanlab.finish()` inside `objective`, the callback will not find an active run and will create another run to log the final result.

The screenshot below shows live metrics logged with the decorator on an SST-2 sentiment classification task:

![Optuna live curve logging](https://swanlab-docs-1301372061.cos.ap-beijing.myqcloud.com/assets/en/guide_cloud/integration/optuna/live-logging.png)

### Logging Pruned and Failed Trials

- Pruned trials (`TrialPruned`) are automatically tagged with `PRUNED`.
- To catch exceptions raised during training and record them as failed (`FAIL` tag and crashed state), pass the exception types to `catch` in `study.optimize`:

```python
study.optimize(
    objective,
    n_trials=20,
    callbacks=[SwanLabCallback(project="optuna-demo")],
    catch=(ValueError,),
)
```

> Note: these tags only apply when the callback creates the run after a trial finishes. If you use the decorator from "Real-time Curve Logging" above or call `swanlab.init` inside `objective`, the run is already created before the trial starts and tags can no longer be added, so the pruned / failed state is written to the `trial_state` field of the run's config instead.
