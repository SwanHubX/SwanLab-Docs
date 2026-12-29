# Triotune

[Triotune](https://github.com/SwanHubX/triotune) 是一个基于 [PyTRIO](https://pytrio.com/dashboard) 的模型训练工具，提供 Python Trainer 和 CLI 配方，可用于监督微调、偏好优化、强化学习、蒸馏和工具型 Agent 训练。训练采样、优化和 checkpoint 存储由 PyTRIO 服务执行，训练过程中的指标可以记录到 SwanLab。

![Triotune logo](https://swanlab-docs-1301372061.cos.ap-beijing.myqcloud.com/assets/zh/guide_cloud/integration/triotune/logo.png)

## 核心功能

- **微调与蒸馏**：支持监督微调（SFT）、直接偏好优化（DPO）和在线蒸馏（OPD）。
- **基于奖励的强化学习**：支持 PPO、GRPO 等算法，可使用自定义奖励函数训练模型。
- **工具型 Agent 训练**：支持多轮工具调用、轨迹收集和任务评分，可用于 AgentRL 工作流。
- **训练过程记录**：可将训练指标记录到 SwanLab，并在实验看板中查看训练过程。
- **PyTRIO 远程执行**：模型采样、优化和 checkpoint 存储由 PyTRIO 服务处理，无需本地 GPU。
- **使用 Agent Skill。** 打开 [SKILL](https://github.com/SwanHubX/triotune/tree/main/skill)，让 AI 助手准备 Triotune 数据、编写 CLI 配置，并构建训练或评测流程。

![Triotune 原理](https://swanlab-docs-1301372061.cos.ap-beijing.myqcloud.com/assets/zh/guide_cloud/integration/triotune/architecture.png)

### 支持的模型

Triotune README 当前列出的模型如下，具体[可用模型](https://pytrio.com/models)取决于 PyTRIO 工作区的访问权限。

| 模型                  | 模型 ID                   | 上下文长度 | 架构  | 输入类型         |
| --------------------- | ------------------------- | ---------- | ----- | ---------------- |
| Qwen/Qwen3.5-4B       | Qwen/Qwen3.5-4B           | 64k        | Dense | 📖 文本/ 🖼️ 图像 |
| Qwen/Qwen3.5-4B(256k) | Qwen/Qwen3.5-4B:peft:256k | 256k       | Dense | 📖 文本/ 🖼️ 图像 |
| Qwen/Qwen3.8-27B      | Qwen/Qwen3.8-27B          | 64k        | Dense | 📖 文本/ 🖼️ 图像 |
| Qwen4-35B-A3B         | Qwen/Qwen4-35B-A3B        | 64k        | MoE   | 📖 文本/ 🖼️ 图像 |

## 安装和登录

安装 Triotune 后，登录 PyTRIO。运行训练前，请确认账号可以访问所使用的模型和数据集。

```bash
pip install triotune
trio login
```

### 环境配置

Triotune 支持 Python 3.10 及以上版本。主要依赖和版本要求如下：

| 组件           | 支持版本           | 说明                                          |
| -------------- | ------------------ | --------------------------------------------- |
| Python         | ≥ 3.10             | CI 覆盖 Python 3.10 至 3.14。                 |
| PyTRIO         | ≥ 0.2.9            | CI 验证 0.2.9 至 0.2.13。                     |
| SwanLab        | ≥ 0.10.1           | 用于记录训练指标。                            |
| datasets       | 5.0.1              | 用于加载 Hugging Face 数据集。                |
| modelscope-hub | ≥ 0.4.2，< 0.5     | 用于加载 ModelScope 数据集。                  |
| NumPy          | 随 Python 版本安装 | Python 3.10 至 3.12+ 使用对应版本。           |
| PyYAML         | 6.0.3              | 用于读取 YAML 配置文件。                      |
| PyTorch        | ≥ 2.3，可选        | PPO 和 DPO 的本地 loss 计算需要安装对应依赖。 |

TensorBoard、OpenAI 集成和 ReViSQL 环境也需要安装各自的可选依赖。

上述环境已经保存在 uv 环境中，因此也可以直接[安装 uv](https://docs.astral.sh/uv/getting-started/installation/)，再按以下步骤配置源码环境：

```bash
git clone https://github.com/SwanHubX/triotune.git
cd triotune
uv sync --locked
uv run trio login
```

## CLI 训练启动

在训练命令中指定 --report-to swanlab，即可将训练指标发送到 SwanLab。可以通过 --project、--run-name 设置项目和实验名称。下面以监督微调为例：

```bash
triotune sft \
  --base-model Qwen/Qwen3.5-4B \
  --train-dataset alpaca_gpt4_zh#100 \
  --max-steps 10 \
  --report-to swanlab \
  --project triotune-demo \
  --run-name qwen-sft
```

Triotune 也提供强化学习、Agent 训练、推理和评测等 CLI 命令：

| 用途                     | 命令                 |
| ------------------------ | -------------------- |
| 监督微调                 | triotune sft         |
| 强化学习、偏好优化和蒸馏 | triotune rl train    |
| Agent 训练               | triotune agent train |
| Agent 配置检查           | triotune agent probe |
| 模型推理                 | triotune infer       |
| 模型评测                 | triotune eval        |

训练命令可以通过 --report-to swanlab 启用 SwanLab 记录。配置文件中也可以在 reporting 部分设置项目、工作区和实验名称：

```yaml
reporting:
  report_to: swanlab
  project: triotune-demo
  workspace: null
  run_name: qwen-sft
```

### 支持的算法

| 算法                                                                                                               | 训练命令                                         | 示例 |
| ------------------------------------------------------------------------------------------------------------------ | ------------------------------------------------ | ---- |
| [监督微调（SFT）](https://github.com/SwanHubX/triotune/blob/main/docs/source_cn/algorithms/sft.md)                 | triotune sft                                     | ✅   |
| [PPO](https://github.com/SwanHubX/triotune/blob/main/docs/source_cn/algorithms/ppo-family.md)                      | triotune rl train --algorithm ppo                | ✅   |
| [GRPO](https://github.com/SwanHubX/triotune/blob/main/docs/source_cn/algorithms/grpo.md)                           | triotune rl train --algorithm grpo               | ✅   |
| [Dr.GRPO](https://github.com/SwanHubX/triotune/blob/main/docs/source_cn/algorithms/ppo-family.md)                  | triotune rl train --algorithm drgrpo             | ✅   |
| [LitePPO](https://github.com/SwanHubX/triotune/blob/main/docs/source_cn/algorithms/ppo-family.md)                  | triotune rl train --algorithm liteppo            | —    |
| [RLOO](https://github.com/SwanHubX/triotune/blob/main/docs/source_cn/algorithms/ppo-family.md)                     | triotune rl train --algorithm rloo               | —    |
| [REINFORCE](https://github.com/SwanHubX/triotune/blob/main/docs/source_cn/algorithms/ppo-family.md)                | triotune rl train --algorithm reinforce          | —    |
| [带 baseline 的 REINFORCE](https://github.com/SwanHubX/triotune/blob/main/docs/source_cn/algorithms/ppo-family.md) | triotune rl train --algorithm reinforce_baseline | —    |
| [GSPO](https://github.com/SwanHubX/triotune/blob/main/docs/source_cn/algorithms/ppo-family.md)                     | triotune rl train --algorithm gspo               | ✅   |
| [SAPO](https://github.com/SwanHubX/triotune/blob/main/docs/source_cn/algorithms/ppo-family.md)                     | triotune rl train --algorithm sapo               | —    |
| [CISPO](https://github.com/SwanHubX/triotune/blob/main/docs/source_cn/algorithms/ppo-family.md)                    | triotune rl train --algorithm cispo              | ✅   |
| [DAPO](https://github.com/SwanHubX/triotune/blob/main/docs/source_cn/algorithms/ppo-family.md)                     | triotune rl train --algorithm dapo               | —    |
| [直接偏好优化（DPO）](https://github.com/SwanHubX/triotune/blob/main/docs/source_cn/algorithms/dpo.md)             | triotune rl train --algorithm dpo                | ✅   |
| [在线策略蒸馏（OPD）](https://github.com/SwanHubX/triotune/blob/main/docs/source_cn/algorithms/opd.md)             | triotune rl train --algorithm opd                | ✅   |
| [在线策略采样蒸馏（OPSD）](https://github.com/SwanHubX/triotune/blob/main/docs/source_cn/algorithms/opsd.md)       | triotune rl train --algorithm opsd               | ✅   |
| [AgentRL](https://github.com/SwanHubX/triotune/blob/main/docs/source_cn/services/agentrl/index.md)                 | triotune agent train                             | ✅   |
| [GiGPO](https://github.com/SwanHubX/triotune/blob/main/examples/gigpo/README.md)                                   | bash examples/gigpo/scripts/run-gigpo-webshop.sh | ✅   |

### 非训练功能

| 功能                                                                                                                                 | 命令                 | 示例 |
| ------------------------------------------------------------------------------------------------------------------------------------ | -------------------- | ---- |
| [Agent probe](https://github.com/SwanHubX/triotune/blob/main/docs/source_cn/interfaces/cli.md#agent-probe检查-tokenizer-与-workflow) | triotune agent probe | ✅   |
| [推理](https://github.com/SwanHubX/triotune/blob/main/docs/source_cn/interfaces/cli.md#文本推理与无评分-agent-运行)                  | triotune infer       | ✅   |
| [评测](https://github.com/SwanHubX/triotune/blob/main/docs/source_cn/interfaces/cli.md#eval文本与-agent-评估)                        | triotune eval        | ✅   |

## Python API 训练启动

如果训练数据来自应用代码，可以通过 Python API 创建 Trainer。将 reporting 的 report_to 设置为 swanlab，即可记录训练指标：

```python
import asyncio

from triotune.trainer import SFTConfig, SFTTrainer

config = SFTConfig(
    model={"name": "Qwen/Qwen3.5-4B", "lora_rank": 8},
    training={"batch_size": 2, "max_steps": 1},
    reporting={"report_to": "swanlab", "project": "triotune-demo"},
)
trainer = SFTTrainer(
    args=config,
    train_dataset=[{"prompt": "What is 2 + 2?", "completion": "4"}],
)
state = asyncio.run(trainer.train())
print(state.global_step)
```

更多用法可以参考 [Triotune](https://github.com/SwanHubX/triotune)。
