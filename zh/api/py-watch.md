# watch

[Github源代码](https://github.com/SwanHubX/SwanLab/blob/main/swanlab/sdk/internal/run/components/watch/watcher.py)

::: info 注意区分 `swanlab.watch()` 与命令行 `swanlab watch`

本页介绍的是 **Python SDK 接口** `swanlab.watch()`，用于在训练脚本中自动采集 PyTorch 模型的梯度与权重直方图；**命令行**中的 [`swanlab watch`](./cli-swanlab-watch.md) 用于在本地启动离线实验看板，**两者功能不同**。

:::

```python
watch(
    models: Union[torch.nn.Module, Sequence[torch.nn.Module], Mapping[str, torch.nn.Module]],
    log: Optional[Literal["gradients", "parameters", "all"]] = "gradients",
    log_freq: int = 1000,
    bins: Optional[int] = None,
    prefix: Optional[str] = None,
    *,
    include: Optional[Union[str, Sequence[str]]] = None,
    exclude: Optional[Union[str, Sequence[str]]] = None,
    max_params: Optional[int] = None,
    max_samples: Optional[int] = 262_144,
    **kwargs: Any,
) -> None
```

| 参数          | 描述                                                                                                                                                                                                                                   |
| ------------- | -------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| `models`      | 要监听的 PyTorch 模型，支持单个 `torch.nn.Module`、模型序列（如 `list`、`tuple`），或 `{名称: 模型}` 映射。                                                                                                                            |
| `log`         | 采集内容，可选 `"gradients"`（默认，仅记录梯度）、`"parameters"`（仅记录权重）、`"all"`（同时记录权重和梯度），或 `None`（校验参数后直接返回，不注册回调）。                                                                           |
| `log_freq`    | 采集频率（正整数），按训练状态下的 forward / backward 次数计数，默认 `1000`。                                                                                                                                                          |
| `bins`        | 直方图分桶数量（`1`–`512` 的整数）。为 `None` 时默认使用 `64` 个等宽桶。                                                                                                                                                               |
| `prefix`      | 自定义指标前缀，插入在 `gradients/` 与 `parameters/` 之后；首尾空白与 `/` 会自动去除。拼接后的完整指标名（含 `parameters/` 与参数名）上限为 `512` 字符，超长截断后若发生重名或末尾落在 `.` / `/` 上会抛出 `ValueError`。               |
| `include`     | 仅关键字参数。可选的 glob 模式（`fnmatchcase`）或其序列，按 `model.named_parameters()` 返回的原始参数名筛选要监控的参数，在注册 hook 前生效；为 `None` 时不限制。                                                                      |
| `exclude`     | 仅关键字参数。可选的 glob 模式或其序列，按原始参数名排除参数（优先级高于 `include`），被排除的参数不会注册 hook。                                                                                                                      |
| `max_params`  | 仅关键字参数。单次 `watch()` 最多注册的参数数量（正整数）；超出时在注册阶段按层序均匀抽取固定子集并打印告警，`log="all"` 按参数个数计数以保证权重与梯度对应同一批参数。默认 `None`（不截断，匹配超过 `1024` 个参数时会提示建议过滤）。 |
| `max_samples` | 仅关键字参数。单个张量参与直方图计算的最大随机采样元素数，默认 `262_144`。采样在原布局与原 dtype 下执行且使用私有 RNG（不触发全量拷贝、不污染 PyTorch 全局 RNG）；传 `None` 关闭采样，执行全量精确分桶。                               |
| `**kwargs`    | 兼容 `wandb.watch` 的扩展参数，支持 `num_bins`、`idx`、`log_graph`、`criterion`（详见下方说明）。                                                                                                                                      |

## 简介

`swanlab.watch` 通过在 PyTorch 模型上注册 forward / backward hook，自动采集模型权重与梯度的分布直方图，省去手动遍历 `model.named_parameters()` 的样板代码。

- **与 `swanlab.log` 共享步数**：调用 `watch()` 本身不会立刻产生数据，也不会单独推进全局 `step`。后续训练中按 `log_freq` 采集到的直方图会暂存在缓冲中，并在下一次 `swanlab.log()` 时合并到同一步上报。
- **自动按类型分组**：生成的指标名格式为 `gradients/<前缀><参数名>` 与 `parameters/<前缀><参数名>`，看板会自动将梯度与权重归入对应分组。
- **训练结束自动收尾**：调用 `swanlab.finish()` 时会自动关闭采集、卸载全部 hook，并将缓冲中尚未上报的直方图补发出去。

> 如需完整的训练案例与实践说明，请参阅 [监听模型梯度与权重](../guide_cloud/experiment_track/watch-model.md)。

## 基本用法

在 `swanlab.init()` 之后、训练循环之前调用 `swanlab.watch()` 即可：

```python
import swanlab
import torch

run = swanlab.init(project="watch-demo")

model = torch.nn.Sequential(
    torch.nn.Linear(16, 32),
    torch.nn.ReLU(),
    torch.nn.Linear(32, 4),
)
optimizer = torch.optim.SGD(model.parameters(), lr=0.05)

# 每 10 次训练步采集一次权重和梯度直方图
swanlab.watch(model, log="all", log_freq=10, bins=64)

for step in range(100):
    x = torch.randn(32, 16)
    loss = model(x).pow(2).mean()

    optimizer.zero_grad()
    loss.backward()
    optimizer.step()

    # 采集到的直方图会随本次 log 一并记录到同一 step
    swanlab.log({"loss": loss.item()}, step=step)

run.finish()
```

## 多模型监听与命名规则

`watch()` 支持传入单个模型、模型序列或带名称的字典映射，也支持在同一个实验中多次调用 `watch()`。

| 调用方式                                     | 生成的权重指标名示例（梯度将 `parameters` 换为 `gradients`）     |
| -------------------------------------------- | ---------------------------------------------------------------- |
| `swanlab.watch(model)`                       | `parameters/weight`                                              |
| `swanlab.watch(model, prefix="enc")`         | `parameters/enc/weight`                                          |
| `swanlab.watch([m0, m1])`                    | `parameters/weight`、`parameters/model_1/weight`                 |
| `swanlab.watch([m0, m1], prefix="enc")`      | `parameters/enc/model_0/weight`、`parameters/enc/model_1/weight` |
| `swanlab.watch({"actor": m0, "critic": m1})` | `parameters/actor/weight`、`parameters/critic/weight`            |
| `swanlab.watch({"actor": m0}, prefix="ppo")` | `parameters/ppo/actor/weight`                                    |

- 多次调用 `watch()` 时，未命名的单模型和序列共用实验级编号计数器（`model_0`、`model_1`、…）；字典映射使用自带键名，不占用自动编号。
- 当同一个实验内有多个模型时，推荐通过字典映射或 `prefix` 明确命名，便于在看板中区分。

```python
swanlab.watch(
    {"encoder": encoder, "decoder": decoder},
    log="all",
    log_freq=50,
)
```

## 参数过滤与开销控制

在深层 Transformer、MoE 或大词表模型中，可以通过 `include`、`exclude`、`max_params` 和 `max_samples` 在注册前收敛监控范围并限制单张量计算开销：

```python
swanlab.watch(
    model,
    log="gradients",
    log_freq=100,
    include=["layers.*.attention.*", "experts.0.*"],
    exclude=["*.bias"],
    max_params=256,
    max_samples=262_144,
)
```

- **注册前过滤**：`include` / `exclude` 基于 `named_parameters()` 的原始参数名执行区分大小写的 glob 匹配，在 key 校验与 hook 注册前生效；若过滤后匹配到 `0` 个参数，会打印一次告警。
- **静态参数预算**：`max_params` 在注册时按参数顺序均匀抽取固定子集（覆盖首尾层），跨 step 始终监控同一批指标；训练期间动态新增的参数也会同步遵守相同的过滤规则与剩余预算。
- **单张量采样语义**：当张量元素数超过 `max_samples`（默认 `262_144`）时，直方图反映的是采样后的近似分布（桶计数之和为实际样本数），且不会产生全量张量拷贝或修改 PyTorch 全局 RNG；若需捕捉极罕见的单点离群值或获取全量精确计数，可显式传入 `max_samples=None`。

## 兼容参数（`**kwargs`）

为便于从 `wandb.watch` 迁移，`watch()` 接受以下关键字参数：

| 参数        | 行为说明                                                                                                           |
| ----------- | ------------------------------------------------------------------------------------------------------------------ |
| `num_bins`  | `bins` 的兼容别名。仅当 `bins` 未指定（为 `None`）时生效；两者同时显式传入且数值不同时，以 `bins` 为准并打印告警。 |
| `idx`       | 自动编号 `model_<n>` 的起始索引（非负整数）。传入 `prefix` 时该参数会被忽略并提示告警。                            |
| `log_graph` | 当前暂不支持记录模型计算图，传入 `True` 时打印一次告警并忽略，不中断训练。                                         |
| `criterion` | 兼容保留参数，直接忽略。                                                                                           |
| 其他关键字  | 视作暂不支持的采集选项，首次传入时打印一次告警并忽略。                                                             |

## unwatch

```python
unwatch(
    models: Optional[Union[torch.nn.Module, Sequence[torch.nn.Module], Mapping[str, torch.nn.Module]]] = None,
) -> None
```

| 参数     | 描述                                                                                      |
| -------- | ----------------------------------------------------------------------------------------- |
| `models` | 要取消监听的模型（支持单模型、序列或映射）。为 `None` 时移除当前实验下所有已注册的 hook。 |

`swanlab.unwatch` 用于主动移除通过 `swanlab.watch` 注册的 hook，适合只在训练前若干轮观察梯度分布、或中途更换模型的场景：

```python
# 取消单个模型的监听
swanlab.unwatch(encoder)

# 取消当前实验下全部模型的监听
swanlab.unwatch()
```

- 对未注册过的模型调用 `unwatch()` 会安全跳过，不会报错。
- 移除全部已监听模型后，自动编号会重置为 `0`。
- 实验结束调用 `swanlab.finish()` 时会自动清理全部 hook，通常无需手动调用 `unwatch()`。

## 注意事项

1. **仅在训练模式采集**：回调只在 `model.training` 为 `True` 时计数和采集。进入 `model.eval()` 进行验证或推理时会自动跳过，不产生数据也不消耗 `log_freq`。
2. **设备端分桶与大张量采样**：分桶计算优先在参数或梯度所在的设备上通过 `torch.histc` 完成，只将分桶计数和边界传回主机；若当前设备不支持该算子（如部分加速器后端），会自动回退到 CPU。元素数超过 `max_samples`（默认 `262_144`）时会在原布局和原 dtype 上直接随机采样；`max_samples=None` 下超过 `float32` 精确计数上限（`2**24`）时会自动分块累加，不触发全量 CPU 重算。
3. **稀疏张量与 `DTensor`**：支持 `COO` / `CSR` / `CSC` 稀疏张量免稠密化读取（采样时按采样率对隐式零做无偏随机舍入），其余不支持免稠密化读取的稀疏布局会自动跳过而非调用 `to_dense()`。遇到 FSDP2 等分布式 `DTensor` 时，会通过 `to_local()` 仅采集当前 rank 的本地分片，避免在 hook 内发起跨卡集合通信；若多 rank 写入同一实验（如 `parallel="shared"`），建议配合 `prefix` 区分不同 rank。
4. **合并与覆盖规则**：在两次 `swanlab.log()` 之间若触发多次采集，每个指标只保留最新一次的直方图；如果 `swanlab.log()` 中手动传入了与 `watch()` 同名的指标，以手动传入的值为准。
5. **注册阶段校验**：`watch()` 会在注册时按 `swanlab.log()` 的指标命名规则清洗并查重（最大长度 `512`，不允许包含控制字符）。重复监听同一模型、前缀冲突、指标名非法或清洗截断后发生重名，都会直接抛出 `ValueError`。
6. **大整数精度说明**：非 `float32` / `float64` 张量在分桶前会转为 `float32`；超大整数（超出 `float32` 精度范围）可能存在精度损失。
