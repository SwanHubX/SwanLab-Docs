# 监听模型梯度与权重

在调试神经网络训练时，仅看 `loss` 或准确率往往难以定位梯度消失、梯度爆炸、权重退化或部分层停止更新等问题。SwanLab 提供 [`swanlab.watch()`](../../api/py-watch.md) 自动挂载 PyTorch hook，在训练过程中按设定频率采集各层**梯度**和**权重**的直方图分布，无需手动遍历 `model.named_parameters()`。

::: tip 与 `swanlab.Histogram` 的区别

- 需要记录任意张量、激活值或自定义分桶结果时，使用 [`swanlab.Histogram`](./log-histogram.md) 手动记录。
- 需要持续跟踪 PyTorch 模型各层的权重和梯度分布时，使用 `swanlab.watch()` 一行接入即可。

:::

## 1. 快速开始

在 `swanlab.init()` 之后调用一次 `swanlab.watch(model)`，随后保持原有训练循环不变。采集到的直方图会自动并入下一次 `swanlab.log()`，与训练指标共享同一个 `step`。

下面是一段可直接运行的完整示例（需先安装 `torch` 及 `numpy`）：

```python
import swanlab
import torch
import torch.nn as nn

torch.manual_seed(42)

# 构造一份简单的回归数据
x_train = torch.randn(256, 32)
true_w = torch.randn(32, 4)
y_train = x_train @ true_w + 0.1 * torch.randn(256, 4)

model = nn.Sequential(
    nn.Linear(32, 64),
    nn.ReLU(),
    nn.Linear(64, 32),
    nn.ReLU(),
    nn.Linear(32, 4),
)
optimizer = torch.optim.AdamW(model.parameters(), lr=1e-2)
loss_fn = nn.MSELoss()

run = swanlab.init(
    project="watch-model-demo",
    experiment_name="mlp-gradients-and-parameters",
    config={"lr": 1e-2, "steps": 100, "log_freq": 5},
)

# 同时监听模型权重和梯度，每 5 步采集一次
swanlab.watch(model, log="all", log_freq=5, bins=64)

for step in range(100):
    model.train()
    pred = model(x_train)
    loss = loss_fn(pred, y_train)

    optimizer.zero_grad()
    loss.backward()
    optimizer.step()

    # 采集到的直方图会自动合并到本次 log 的同一个 step 中
    swanlab.log({"train/loss": loss.item()}, step=step)

run.finish()
```

运行后在 SwanLab 实验看板中，可以看到自动生成的 **`gradients`** 和 **`parameters`** 两个图表分组，分别展示各层 `weight` 与 `bias` 随 `step` 变化的分布直方图。

<img src="https://obsidianmd-1258130641.cos.ap-nanjing.myqcloud.com/obisidian-imgs/20261214104859883.png"/>

<img src="https://obsidianmd-1258130641.cos.ap-nanjing.myqcloud.com/obisidian-imgs/20261214104847297.png"/>

## 2. 控制采集内容与频率

可以通过 `log`、`log_freq` 和 `bins` 调整采集开销与展示粒度：

```python
# 仅记录梯度（默认行为），每 100 步采集一次，分 32 个桶
swanlab.watch(model, log="gradients", log_freq=100, bins=32)

# 仅记录权重
swanlab.watch(model, log="parameters", log_freq=100)

# 同时记录权重和梯度
swanlab.watch(model, log="all", log_freq=100)
```

- **`log_freq` 设置建议**：默认值为 `1000`，适合中大型训练任务，避免过于频繁地分桶和上传。短周期实验或排障阶段可调小为 `10`–`50`。
- **验证阶段自动跳过**：`watch()` 仅在 `model.training` 为 `True` 时采集和计数。切换到 `model.eval()` 做验证或推理时会自动跳过，既不会采集未更新的权重，也不会消耗 `log_freq` 计数。
- **单步多采集与合并规则**：如果两次 `swanlab.log()` 之间触发了多次采集（例如梯度累积），每个参数只保留最新一份直方图；若 `swanlab.log()` 中手动记录了同名指标，以手动记录的值为准。

## 3. 监听多个模型与自定义前缀

在 GAN、Actor-Critic、蒸馏或双塔结构中，常常需要同时观察多个模型的分布。推荐直接传入字典映射，用键名区分不同模型：

```python
swanlab.watch(
    {"actor": actor_model, "critic": critic_model},
    log="all",
    log_freq=50,
)
```

也可以传入列表，或通过 `prefix` 为某次 `watch()` 统一加前缀：

```python
# 列表形式：自动编号区分不同模型
swanlab.watch([encoder, decoder], log="gradients", log_freq=100)

# 指定前缀：所有指标会归入 gradients/backbone/... 和 parameters/backbone/...
swanlab.watch(backbone, log="all", log_freq=100, prefix="backbone")
```

不同传参方式对应的指标名如下（权重将 `gradients/` 替换为 `parameters/`）：

| 传参方式                             | 生成的梯度指标名示例                                           |
| ------------------------------------ | -------------------------------------------------------------- |
| `watch(model)`                       | `gradients/weight`、`gradients/bias`                           |
| `watch(model, prefix="enc")`         | `gradients/enc/weight`                                         |
| `watch([m0, m1])`                    | `gradients/weight`、`gradients/model_1/weight`                 |
| `watch([m0, m1], prefix="enc")`      | `gradients/enc/model_0/weight`、`gradients/enc/model_1/weight` |
| `watch({"actor": m0, "critic": m1})` | `gradients/actor/weight`、`gradients/critic/weight`            |

## 4. 参数过滤与采样控制

在深层 Transformer、MoE 或大词表模型中，监控全部参数或对十亿级单张量做全量分桶会带来额外的显存与图表负担。可以通过仅关键字参数 `include`、`exclude`、`max_params` 和 `max_samples` 精准控制采集范围与开销：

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

- **按参数名过滤（`include` / `exclude`）**：支持 glob 通配符，按 `model.named_parameters()` 的原始参数名在注册 hook 前过滤，`exclude` 优先于 `include`，未选中的参数不会挂载 hook。
- **控制注册参数数量（`max_params`）**：当匹配参数超过 `max_params` 时，会在注册阶段按层序均匀抽取固定子集（覆盖首尾层），保证不同 step 之间追踪的指标连续。默认不截断，但单次匹配超过 `1024` 个参数时会提示建议使用过滤或预算参数。
- **大张量随机采样（`max_samples`）**：默认每个张量最多采样 `262_144` 个元素（在原布局与原 dtype 下执行，使用私有 RNG，避免全量拷贝且不影响训练复现性）；此时直方图反映近似分布。如果希望排查极罕见的单点离群值或获取全量精确计数，可显式设置 `max_samples=None`。
- **分布式 `DTensor`（如 FSDP2）**：`watch()` 会通过 `to_local()` 仅统计当前 rank 的本地分片，避免在反向传播 hook 内触发跨卡集合通信导致死锁。若多个 rank 共享同一个实验（如 `parallel="shared"`），建议通过 `prefix=f"rank_{rank}"` 区分各 rank 的曲线，或仅在主 rank 调用 `watch()`。

## 5. 取消监听与实验结束

如果只需要在训练初期检查梯度是否正常，后续希望完全移除 hook，可以调用 `swanlab.unwatch()`：

```python
for step in range(500):
    ...
    if step == 100:
        # 取消单个模型的监听（不传参则取消当前实验下全部模型）
        swanlab.unwatch(model)
```

正常训练结束时，调用 `swanlab.finish()` 会自动关闭采集、卸载全部 hook，并将缓冲中剩余的直方图上报，无需手动调用 `unwatch()`。

## 6. 注意事项

1. 分桶计算优先在张量所在设备（如 CUDA）上完成，仅将分桶结果传回主机，以降低显存拷贝开销；若设备后端不支持 `torch.histc`，会自动回退到 CPU。
2. 默认 `max_samples=262_144` 会对超大张量自动采样以控制显存和耗时；需要全量精确统计时传 `max_samples=None`。
3. `watch()` 会在注册时对最终指标名做合法性校验与查重（长度上限 `512`，不可包含控制字符）。重复监听同一模型、前缀冲突或截断后发生重名会立即抛出 `ValueError`。
4. 完整参数签名与边界说明请参阅 [`swanlab.watch` API 文档](../../api/py-watch.md)。
