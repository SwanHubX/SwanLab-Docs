# watch

[GitHub Source Code](https://github.com/SwanHubX/SwanLab/blob/main/swanlab/sdk/internal/run/components/watch/watcher.py)

::: info `swanlab.watch()` vs. `swanlab watch`

This page covers the **Python SDK function** `swanlab.watch()`, which automatically records gradient and weight histograms for PyTorch models during training. For the **CLI command** [`swanlab watch`](./cli-swanlab-watch.md) that launches the local offline dashboard, see the CLI reference instead — **the two serve completely different purposes**.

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

| Parameter     | Description                                                                                                                                                                                                                                                                                                                                                                        |
| ------------- | ---------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| `models`      | PyTorch model(s) to monitor. Accepts a single `torch.nn.Module`, a sequence of modules (e.g. `list`, `tuple`), or a `{name: module}` mapping.                                                                                                                                                                                                                                      |
| `log`         | What to record: `"gradients"` (default, gradients only), `"parameters"` (weights only), `"all"` (both weights and gradients), or `None` (validates arguments and returns without registering any hooks).                                                                                                                                                                           |
| `log_freq`    | Logging interval (positive integer), counted in training-mode forward / backward calls. Defaults to `1000`.                                                                                                                                                                                                                                                                        |
| `bins`        | Number of histogram bins (integer in `1`–`512`). `None` defaults to `64` equal-width bins.                                                                                                                                                                                                                                                                                         |
| `prefix`      | Optional metric prefix inserted right after `gradients/` and `parameters/`. Leading and trailing whitespace and `/` are stripped. Full metric keys (including `parameters/` and the parameter name) are capped at `512` characters; if truncation causes a key collision or ends on `.` or `/`, a `ValueError` is raised.                                                          |
| `include`     | Keyword-only. Optional glob pattern (`fnmatchcase`) or sequence of patterns matched against raw parameter names from `model.named_parameters()` before registering hooks. `None` matches all parameters.                                                                                                                                                                           |
| `exclude`     | Keyword-only. Optional glob pattern or sequence of patterns excluded from watching (takes precedence over `include`). Excluded parameters never have hooks attached.                                                                                                                                                                                                               |
| `max_params`  | Keyword-only. Optional positive integer cap on the number of parameters registered by this `watch()` call. When more parameters match, an evenly spaced subset is selected at registration time with a warning (counted per parameter in `log="all"` mode so weights and gradients stay aligned). Defaults to `None` (no cap; warns if more than `1024` parameters are matched). |
| `max_samples` | Keyword-only. Maximum number of elements randomly sampled per tensor before binning. Defaults to `262_144`. Sampling runs directly on the original layout and dtype using a private RNG (no full-tensor copy and does not mutate PyTorch's global RNG). Pass `None` to disable subsampling for exact full-tensor binning.                                                          |
| `**kwargs`    | `wandb.watch`-compatible keyword arguments: `num_bins`, `idx`, `log_graph`, and `criterion` (see below).                                                                                                                                                                                                                                                                           |

## Overview

`swanlab.watch` attaches PyTorch forward and backward hooks to automatically record weight and gradient histograms, so you do not have to iterate over `model.named_parameters()` by hand.

- **Shares steps with `swanlab.log`**: calling `watch()` does not emit data immediately and never advances the global `step` on its own. Collected histograms are buffered and merged into the next `swanlab.log()` call under the same step.
- **Automatic chart grouping**: keys follow `gradients/<prefix><param>` and `parameters/<prefix><param>`, so the dashboard organizes gradients and weights into separate sections automatically.
- **Clean shutdown on `finish()`**: calling `swanlab.finish()` disables collection, detaches all hooks, and flushes any remaining buffered histograms.

> For a full walkthrough and runnable training examples, see [Watch Model Gradients & Weights](../guide_cloud/experiment_track/watch-model.md).

## Basic Usage

Call `swanlab.watch()` after `swanlab.init()` and before your training loop:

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

# Record weight and gradient histograms every 10 training steps
swanlab.watch(model, log="all", log_freq=10, bins=64)

for step in range(100):
    x = torch.randn(32, 16)
    loss = model(x).pow(2).mean()

    optimizer.zero_grad()
    loss.backward()
    optimizer.step()

    # Buffered histograms are merged into this log event under the same step
    swanlab.log({"loss": loss.item()}, step=step)

run.finish()
```

## Watching Multiple Models & Naming Rules

You can pass a single module, a sequence of modules, or a named mapping to `watch()`, and you can also call `watch()` multiple times within the same run.

| Call                                         | Resulting Parameter Keys (replace `parameters` with `gradients` for gradients) |
| -------------------------------------------- | ------------------------------------------------------------------------------ |
| `swanlab.watch(model)`                       | `parameters/weight`                                                            |
| `swanlab.watch(model, prefix="enc")`         | `parameters/enc/weight`                                                        |
| `swanlab.watch([m0, m1])`                    | `parameters/weight`, `parameters/model_1/weight`                               |
| `swanlab.watch([m0, m1], prefix="enc")`      | `parameters/enc/model_0/weight`, `parameters/enc/model_1/weight`               |
| `swanlab.watch({"actor": m0, "critic": m1})` | `parameters/actor/weight`, `parameters/critic/weight`                          |
| `swanlab.watch({"actor": m0}, prefix="ppo")` | `parameters/ppo/actor/weight`                                                  |

- Unnamed single models and sequences share a run-wide counter (`model_0`, `model_1`, ...), so calling `watch()` repeatedly behaves consistently with passing a list. Dict mappings use their keys directly and do not advance the counter.
- When tracking multiple models in one run, passing a dict mapping or an explicit `prefix` keeps charts easy to tell apart in the dashboard.

```python
swanlab.watch(
    {"encoder": encoder, "decoder": decoder},
    log="all",
    log_freq=50,
)
```

## Parameter Filtering & Overhead Control

For deep Transformers, MoE architectures, or large vocabulary layers, use `include`, `exclude`, `max_params`, and `max_samples` to narrow what gets hooked and bound per-tensor overhead:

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

- **Pre-registration filtering**: `include` and `exclude` apply case-sensitive glob matching against raw names from `named_parameters()` before key validation and hook registration. A warning is emitted if filtering matches `0` parameters.
- **Static parameter budget**: `max_params` deterministically selects an evenly spaced subset across model parameters at registration time (covering both first and last layers), keeping tracked keys consistent across steps. Parameters added dynamically after `watch()` also obey the same filters and remaining budget.
- **Subsampling semantics**: when a tensor has more than `max_samples` elements (default `262_144`), the histogram represents the sampled distribution (bucket counts sum to the sample size) without allocating a full-tensor copy or touching PyTorch's global RNG. Pass `max_samples=None` if you need exact full-tensor counts or guaranteed detection of rare single-element outliers.

## Compatibility Options (`**kwargs`)

To ease migration from `wandb.watch`, `watch()` accepts the following keyword arguments:

| Argument       | Behavior                                                                                                                                  |
| -------------- | ----------------------------------------------------------------------------------------------------------------------------------------- |
| `num_bins`     | Alias for `bins`. Applied only when `bins` is `None`; if both are explicitly provided and differ, `bins` takes precedence with a warning. |
| `idx`          | Starting index (non-negative integer) for automatic `model_<n>` prefixes. Ignored with a warning when `prefix` is also specified.         |
| `log_graph`    | Model topology graphs are not yet supported. Passing `True` logs a one-time warning and is ignored without interrupting training.         |
| `criterion`    | Accepted for compatibility and ignored.                                                                                                   |
| Other keywords | Treated as unsupported collection options: logged once as a warning and ignored so extra arguments never break training.                  |

## unwatch

```python
unwatch(
    models: Optional[Union[torch.nn.Module, Sequence[torch.nn.Module], Mapping[str, torch.nn.Module]]] = None,
) -> None
```

| Parameter | Description                                                                                                          |
| --------- | -------------------------------------------------------------------------------------------------------------------- |
| `models`  | Model(s) to stop watching (single module, sequence, or mapping). Pass `None` to detach all hooks in the current run. |

Use `swanlab.unwatch` to detach hooks registered by `swanlab.watch` — for example, when you only want to inspect gradients during early training or swap models mid-run:

```python
# Detach hooks from a single model
swanlab.unwatch(encoder)

# Detach hooks from every watched model in the current run
swanlab.unwatch()
```

- Calling `unwatch()` on a model that is not currently watched is a safe no-op.
- Once all watched models are removed, the automatic `model_<n>` counter resets to `0`.
- `swanlab.finish()` automatically cleans up all hooks, so calling `unwatch()` at the end of training is optional.

## Notes

1. **Training mode only**: hooks only count and record while `model.training` is `True`. Calls during `model.eval()` are skipped automatically without advancing the `log_freq` counter.
2. **On-device binning and subsampling**: histogram binning runs directly on the tensor's device via `torch.histc`, transferring only bin counts and edges back to the host; unsupported backends fall back to CPU automatically. Tensors larger than `max_samples` (default `262_144`) are randomly subsampled in their original layout and dtype before casting. When `max_samples=None`, `float32` tensors above `2**24` elements are binned in chunks to preserve exact counts without falling back to full-tensor CPU recomputation.
3. **Sparse tensors and `DTensor`**: `COO`, `CSR`, and `CSC` sparse tensors are read without calling `to_dense()` (under subsampling, implicit zeros are scaled via unbiased stochastic rounding), while unsupported sparse layouts are skipped safely. For distributed `DTensor` parameters/gradients (such as FSDP2), `watch()` extracts the rank-local shard via `to_local()` without issuing collective communication inside hooks; if multiple ranks write into the same run (e.g. `parallel="shared"`), pass a distinct `prefix` per rank.
4. **Buffering and precedence**: if multiple collections occur between two `swanlab.log()` calls, only the latest histogram per key is kept. If you pass the same metric key explicitly to `swanlab.log()`, your value takes precedence.
5. **Upfront key validation**: `watch()` sanitizes and checks all final metric keys at registration time (max length `512`, no control characters). Watching the same model twice, reusing a prefix, passing invalid characters, or triggering a post-truncation key collision raises a `ValueError` immediately.
6. **Large integer precision**: tensors with dtypes other than `float32` / `float64` are cast to `float32` before binning, so very large integers (beyond `float32` precision) may lose precision.
