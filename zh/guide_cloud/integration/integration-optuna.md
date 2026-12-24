# Optuna

[Optuna](https://github.com/optuna/optuna) 是一个开源的自动超参数优化框架，由 Preferred Networks 开发。它支持多种采样算法与剪枝策略，广泛应用于机器学习与深度学习的超参数搜索，可与 PyTorch、TensorFlow、LightGBM 等框架无缝集成。

<!-- TODO: 补充 Optuna logo 图片 -->

SwanLab 支持 Optuna 的实验记录，通过 `SwanLabCallback` 可以方便地记录每次 trial 的超参数与目标值。每个 trial 对应一个 SwanLab run，同一 study 的多次 trial 会自动归入同一个 group，便于横向对比。

## 1. 安装

optuna 不是 SwanLab 的必装依赖，需要单独安装：

```bash
pip install -U swanlab optuna
```

如果在未安装 optuna 的情况下导入集成模块，会收到如下提示：

```text
The Optuna integration requires the 'optuna' package. Please install it by running:
    pip install optuna
```

## 2. 引入 SwanLabCallback

```python
from swanlab.integration.optuna import SwanLabCallback
```

`SwanLabCallback` 是适配于 `Optuna` 的日志记录类，传入 `study.optimize` 的 `callbacks` 即可使用。

可以定义的参数有：

- `metric_name`：单目标时的指标名，默认 `"value"`
- `metric_names`：多目标时的指标名列表，长度需与目标数一致，不一致时回退为默认名并给出告警
- 其余关键字参数（`project`、`workspace`、`mode`、`group`、`name`、`config`、`tags` 等）与 `swanlab.init` 一致，会原样转发

## 3. 基础用法

将一个 `SwanLabCallback` 传入 `study.optimize`，每个 trial 结束后会生成一个 SwanLab run：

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

行为说明：

- **一个 trial 一个 run**：每个 trial 对应一个 SwanLab run，run 名默认形如 `trial-0`、`trial-1`……
- **自动分组**：同一 study 的 trial 自动归入同一个 group（默认值为 study 名），便于在面板中横向对比
- **config**：`trial.params`、`trial_number` 以及 `FRAMEWORK=optuna` 会被写入 run 的 config
- **指标**：objective 的最终返回值作为指标记录，单目标时默认指标名为 `value`

## 4. 多目标

多目标优化时，用 `metric_names` 为每个目标指定指标名：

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

如果不指定 `metric_names`，多目标会按 `value_0`、`value_1`…… 自动命名。⚠️ 当 `metric_names` 的长度与目标数不一致时，会通过 `warnings.warn` 给出告警，并回退到默认命名。

## 5. 剪枝与失败

- **剪枝（pruned）**：trial 被打上 `PRUNED` tag，正常收尾
- **失败（failed）**：trial 被打上 `FAIL` tag，并以 `finish(state="crashed")` 收尾
- 两种情况下若 trial 没有返回值（value 为 `None`），不会记录指标

> ⚠️ **注意**：`study.optimize` 默认 `catch=()`，objective 抛出的异常会直接向上传播，不会进入 callback。因此失败 trial 只有在异常类型被 `catch` 包含时才会被记录：

```python
study.optimize(
    objective,
    n_trials=20,
    callbacks=[SwanLabCallback()],
    catch=(ValueError,),  # 让 ValueError 进入 callback，标记为 FAIL
)
```

## 6. 完整示例

下面是一个带剪枝演示的完整示例：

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
    # 伪目标函数：超参越接近最优组合，值越低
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

<!-- TODO: 补充效果图 -->

## 7. 实时记录训练曲线（在 objective 内自行初始化 run）

默认情况下，callback 只在每个 trial 结束后记录一次最终结果。如果你希望在训练过程中实时记录曲线（例如每个 epoch 的 loss），可以在 objective 内自行调用 `swanlab.init` 并逐点 `swanlab.log`。此时 callback 会把 trial 的最终结果补记进这个 run，而**不会**关闭它：

```python
import optuna
import swanlab
from swanlab.integration.optuna import SwanLabCallback


def objective(trial):
    lr = trial.suggest_float("lr", 1e-4, 1e-1, log=True)

    # 用户自行初始化 run，实时记录训练曲线
    swanlab.init(
        project="optuna-demo",
        mode="online",
        name=f"manual-trial-{trial.number}",
        reinit=True,  # 连续多个 trial 时，先结束上一个 run 再开新 run
    )

    loss = 2.0
    for epoch in range(1, 11):
        loss = loss * 0.9
        swanlab.log({"loss": loss, "epoch": epoch}, step=epoch)
        trial.report(loss, step=epoch)
        if trial.should_prune():
            # 不要调用 swanlab.finish()：callback 会补记结果并打上状态
            raise optuna.TrialPruned()

    # 同样不要 finish：trial 结束后 callback 会补记最终结果并保持 run 打开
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

> 💡 在 active-run 路径下，tag 只能在 `swanlab.init` 时设置，无法事后添加。因此剪枝 / 失败的状态会回退写入 config 的 `trial_state` 字段（值为 `PRUNED` / `FAIL`）。

## 8. 已知限制

- **仅支持串行优化**：请保持 `study.optimize(n_jobs=1)`。SwanLab 的 run 是进程级全局状态，并发 trial 会相互冲突。
- **参数优先级**：`SwanLabCallback` 的关键字参数都会转发给 `swanlab.init`，显式传入的 `group` / `name` / `config` / `tags` 优先于默认生成的值。
- **训练曲线需自行记录**：callback 只在 trial 结束后触发，若需实时曲线，请在 objective 内自行 `swanlab.log`（见第 7 节）。
