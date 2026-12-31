# Watch Model Gradients & Weights

When debugging neural network training, scalar metrics like `loss` or accuracy rarely tell the whole story — vanishing or exploding gradients, dead layers, and drifting weights often go unnoticed until training diverges. [`swanlab.watch()`](../../api/py-watch.md) attaches PyTorch hooks automatically to log **gradient** and **weight** histograms across layers at your chosen interval, without writing boilerplate loops over `model.named_parameters()`.

::: tip `swanlab.watch()` vs. `swanlab.Histogram`

- Use [`swanlab.Histogram`](./log-histogram.md) when you want to log arbitrary tensors, intermediate activations, or custom bin edges manually.
- Use `swanlab.watch()` when you want a one-line setup to continuously track PyTorch model weights and gradients.

:::

## 1. Quick Start

Call `swanlab.watch(model)` once after `swanlab.init()`, then leave the rest of your training loop unchanged. Collected histograms are automatically merged into your next `swanlab.log()` call under the same `step`.

Here is a self-contained example you can run directly (requires `torch` and `numpy`):

```python
import swanlab
import torch
import torch.nn as nn

torch.manual_seed(42)

# Generate a simple synthetic regression dataset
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

# Track both weights and gradients every 5 training steps
swanlab.watch(model, log="all", log_freq=5, bins=64)

for step in range(100):
    model.train()
    pred = model(x_train)
    loss = loss_fn(pred, y_train)

    optimizer.zero_grad()
    loss.backward()
    optimizer.step()

    # Collected histograms are merged into this log event under the same step
    swanlab.log({"train/loss": loss.item()}, step=step)

run.finish()
```

Once the run starts, the SwanLab dashboard automatically creates **`gradients`** and **`parameters`** sections showing how each layer's `weight` and `bias` distributions evolve over training steps:

<img src="https://obsidianmd-1258130641.cos.ap-nanjing.myqcloud.com/obisidian-imgs/20261214104859883.png"/>

<img src="https://obsidianmd-1258130641.cos.ap-nanjing.myqcloud.com/obisidian-imgs/20261214104847297.png"/>

## 2. Controlling What and How Often to Log

Use `log`, `log_freq`, and `bins` to balance logging overhead against chart resolution:

```python
# Gradients only (default), every 100 steps with 32 bins
swanlab.watch(model, log="gradients", log_freq=100, bins=32)

# Weights only
swanlab.watch(model, log="parameters", log_freq=100)

# Both weights and gradients
swanlab.watch(model, log="all", log_freq=100)
```

- **Choosing `log_freq`**: the default (`1000`) works well for medium and large runs where frequent binning would add overhead. For short runs or active debugging, lower it to `10`–`50`.
- **Skipped during evaluation**: `watch()` only collects and counts when `model.training` is `True`. Switching to `model.eval()` for validation or inference skips collection automatically without advancing the `log_freq` counter.
- **Buffering and overrides**: if multiple collections happen between two `swanlab.log()` calls (for instance, with gradient accumulation), only the most recent histogram per parameter is kept. If you log the same key explicitly via `swanlab.log()`, your value takes precedence.

## 3. Watching Multiple Models & Custom Prefixes

In setups such as GANs, Actor-Critic, knowledge distillation, or dual-encoder architectures, you often want to monitor several models side by side. Passing a dictionary mapping is the clearest way to keep their charts organized:

```python
swanlab.watch(
    {"actor": actor_model, "critic": critic_model},
    log="all",
    log_freq=50,
)
```

You can also pass a list of models, or group a `watch()` call under a custom `prefix`:

```python
# Sequence input: models are numbered automatically
swanlab.watch([encoder, decoder], log="gradients", log_freq=100)

# Custom prefix: logs under gradients/backbone/... and parameters/backbone/...
swanlab.watch(backbone, log="all", log_freq=100, prefix="backbone")
```

Here is how each call format maps to metric keys (replace `gradients/` with `parameters/` for weights):

| Call                                 | Resulting Gradient Keys                                        |
| ------------------------------------ | -------------------------------------------------------------- |
| `watch(model)`                       | `gradients/weight`, `gradients/bias`                           |
| `watch(model, prefix="enc")`         | `gradients/enc/weight`                                         |
| `watch([m0, m1])`                    | `gradients/weight`, `gradients/model_1/weight`                 |
| `watch([m0, m1], prefix="enc")`      | `gradients/enc/model_0/weight`, `gradients/enc/model_1/weight` |
| `watch({"actor": m0, "critic": m1})` | `gradients/actor/weight`, `gradients/critic/weight`            |

## 4. Parameter Filtering & Sampling Control

For deep Transformers, MoE models, or large vocabulary tables, watching every parameter or binning billion-element tensors in full can add unnecessary memory and chart overhead. Use the keyword-only options `include`, `exclude`, `max_params`, and `max_samples` to control scope and cost:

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

- **Filter by parameter name (`include` / `exclude`)**: glob patterns are matched against raw names from `model.named_parameters()` before hooks are attached (`exclude` takes precedence over `include`). Excluded parameters incur zero hook overhead.
- **Cap watched parameters (`max_params`)**: when more parameters match than `max_params`, an evenly spaced subset is selected at registration time (covering both early and late layers) so tracked charts stay continuous across steps. By default there is no hard cap, but a warning is logged when more than `1024` parameters are matched.
- **Per-tensor subsampling (`max_samples`)**: tensors with more than `262_144` elements are randomly subsampled directly in their original layout and dtype using a private RNG (avoiding full-tensor copies and keeping training RNG reproducible). Histograms then reflect the sampled distribution; pass `max_samples=None` if you need exact full-tensor counts or guaranteed capture of rare single-element outliers.
- **Distributed `DTensor` (e.g. FSDP2)**: `watch()` calls `to_local()` to record the rank-local shard without triggering collective communication inside backward hooks. If multiple ranks log to the same run (for example under `parallel="shared"`), pass a per-rank `prefix=f"rank_{rank}"` or watch only on rank 0.

## 5. Stopping Collection & Run Lifecycle

If you only want to inspect gradients during early training and remove all hook overhead afterward, call `swanlab.unwatch()`:

```python
for step in range(500):
    ...
    if step == 100:
        # Stop watching a single model (omit the argument to unwatch all models)
        swanlab.unwatch(model)
```

At the end of a run, `swanlab.finish()` automatically disables collection, detaches all hooks, and flushes any remaining buffered histograms — you do not need to call `unwatch()` manually before finishing.

## 6. Notes

1. **On-device binning**: histogram computation runs on the tensor's device (such as CUDA) whenever possible, copying only bin counts and edges back to the host to keep transfer overhead low. If a backend does not support `torch.histc`, SwanLab falls back to CPU automatically.
2. **Default subsampling**: `max_samples=262_144` keeps memory and latency bounded on large tensors; pass `max_samples=None` when exact full-tensor statistics are required.
3. **Upfront key validation**: `watch()` validates and deduplicates final metric keys at registration time (up to `512` characters, with no control characters). Watching the same model twice, reusing a prefix, or hitting a collision after truncation immediately raises a `ValueError`.
4. **Full reference**: see the [`swanlab.watch` API reference](../../api/py-watch.md) for complete parameter definitions and edge-case details.
