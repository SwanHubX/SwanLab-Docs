# Optuna

[Optuna](https://github.com/optuna/optuna) 是一个开源的自动超参数优化框架，由 Preferred Networks 开发。它支持多种采样算法与剪枝策略，广泛应用于机器学习与深度学习的超参数搜索，可与 PyTorch、TensorFlow、LightGBM 等框架无缝集成。

![optuna](https://swanlab-docs-1301372061.cos.ap-beijing.myqcloud.com/assets/zh/guide_cloud/integration/optuna/logo.png)

你可以使用 Optuna 进行自动超参数搜索，同时使用 SwanLab 进行实验跟踪与可视化。

## 1. 安装

如果尚未安装 Optuna，可通过以下命令一并安装：

```bash
pip install -U swanlab optuna
```

## 2. 引入 SwanLabCallback

```python
from swanlab.integration.optuna import SwanLabCallback
```

`SwanLabCallback` 是适配于 Optuna 的日志记录类，可以定义的参数有：

- `metric_name`：单目标优化时的指标名称，默认为 `"value"`
- `metric_names`：多目标优化时的指标名称列表；若数量与目标数不符，会给出警告并回退为默认命名（`value_0`、`value_1`……），不会报错中断
- `log_trial_duration`：是否将 trial 耗时（秒）记录为 `optuna/duration_seconds`，默认为 `False`
- 其他和 `swanlab.init` 一致的参数（如 `project`、`workspace`、`mode`、`group`、`name`、`config`、`tags` 等）

## 3. 传入 `study.optimize`

将 `SwanLabCallback` 传入 `study.optimize` 的 `callbacks` 即可开始记录，每个 trial 结束后会自动生成一个对应的 SwanLab run：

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

SwanLab 会自动为你记录以下信息：

- **实验分组**：同一 study 下的所有 trial 会自动归入同一个 group（默认使用 `study_name`），便于在面板中横向对比。
- **Run 命名**：每个 trial 默认叫 `trial-{number}`。如果传入自定义 `name`，SwanLab 会拼成 `{name}-trial-{number}`，避免同一 study 下的 run 重名。名称超过 512 个字符时，会截断前面的部分，保留 `-trial-{number}` 后缀。
- **超参数与状态**：每次 trial 的超参数（`trial.params`）、`trial_number` 及 `FRAMEWORK=optuna` 会写入对应 run 的 config。
- **目标指标**：`objective` 的返回值会作为指标记录，单目标时默认指标名为 `value`。

> 提示：请保持串行优化（`n_jobs=1`），避免多个并发 trial 共享同一进程内的 SwanLab 状态导致冲突。

## 4. 完整案例

```python
import math
import optuna
from swanlab.integration.optuna import SwanLabCallback

optuna.logging.set_verbosity(optuna.logging.WARNING)


def objective(trial):
    # 演示剪枝：第 0 个 trial 直接剪枝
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

## 5. 进阶用法

### 多目标优化

进行多目标优化时，可以通过 `metric_names` 为每个返回值指定指标名；若不指定，则默认依次命名为 `value_0`、`value_1`……：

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

### 实时记录训练曲线

默认情况下，callback 会在每次 trial 结束后记录最终结果。如果你需要在训练过程中实时记录每个 epoch 的指标曲线，可以为 `objective` 加上 `@callback.track_in_swanlab()` 装饰器，由装饰器自动管理每个 trial 对应的 SwanLab run 生命周期：开始前创建 run，结束时完成收尾（包括正常结束、被剪枝和抛出异常的情况）。这样 `objective` 内只需正常调用 `swanlab.log()`，无需手动 `swanlab.init()` 和 `swanlab.finish()`，也不用自行判断剪枝或异常时如何处理 run：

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

使用装饰器时，正常结束或被剪枝的 trial 对应的 run 都会以 `success` 状态结束。如果 `objective` 抛出 `TrialPruned` 以外的异常，装饰器会把 run 标记为 `crashed`，遇到 `KeyboardInterrupt` 则标记为 `aborted`，同时把 `trial_state=FAIL` 写入 config，然后继续抛出这个异常。

如果已经手动调用 `swanlab.init()` 创建了 active run，装饰器会直接复用它，并且不会关闭它。你也可以不使用装饰器，在 `objective` 里照常调用 `swanlab.init()` 和 `swanlab.log()`，此时 callback 会把最终结果补记到当前 active run 中。如果希望每个 trial 都创建新的 run，需要在 `swanlab.init()` 里传入 `reinit=True`。

使用装饰器时不要在 `objective` 里手动调用 `swanlab.finish()`，否则 run 会提前结束，最终指标不会被补记。如果不使用装饰器、由你自己创建 run，在 `objective` 里提前调用 `swanlab.finish()` 后，callback 找不到 active run，会另外创建一个 run 来记录最终结果。

下面是在 SST-2 情感分类任务中使用装饰器记录实时指标的效果：

![Optuna 实时记录训练曲线](https://swanlab-docs-1301372061.cos.ap-beijing.myqcloud.com/assets/zh/guide_cloud/integration/optuna/live-logging.png)

### 记录剪枝与失败的 Trial

- 被剪枝（`TrialPruned`）的 trial 会自动标记 `PRUNED` 标签。
- 若希望捕获训练中抛出的异常并记录为失败状态（`FAIL` 标签及 crashed 状态），需要在 `study.optimize` 中通过 `catch` 参数指定对应异常类型：

```python
study.optimize(
    objective,
    n_trials=20,
    callbacks=[SwanLabCallback(project="optuna-demo")],
    catch=(ValueError,),
)
```

> 注意：以上标签只在由 callback 在 trial 结束后自动创建 run 时生效。如果使用上面「实时记录训练曲线」的装饰器，或在 `objective` 内自行 `swanlab.init`，run 在 trial 开始前已经创建，无法再追加标签，剪枝 / 失败的状态会写入该 run 的 config 里的 `trial_state` 字段。
