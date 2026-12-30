# Triotune

[Triotune](https://github.com/SwanHubX/triotune) is a model training tool built on [PyTRIO](https://pytrio.com/dashboard). It provides Python trainers and CLI recipes for supervised fine-tuning, preference optimization, reinforcement learning, distillation, and training tool-using agents. PyTRIO handles sampling, optimization, and checkpoint storage. You can log training metrics to SwanLab.

![Triotune logo](https://swanlab-docs-1301372061.cos.ap-beijing.myqcloud.com/assets/en/guide_cloud/integration/triotune/logo.svg)

## Key Features

- **Fine-tuning and distillation.** Train with supervised fine-tuning (SFT), direct preference optimization (DPO), or on-policy distillation (OPD).
- **Reward-based reinforcement learning.** Train models with custom reward functions using algorithms such as PPO and GRPO.
- **Training tool-using agents.** AgentRL workflows support multi-turn tool calls, trajectory collection, and task scoring.
- **Experiment tracking.** Log metrics to SwanLab and monitor training in the experiment dashboard.
- **Remote execution with PyTRIO.** PyTRIO handles model sampling, optimization, and checkpoint storage, so training requires no local GPU.
- **Agent Skill.** Use the skill to have an AI assistant prepare Triotune data, write CLI configurations, and build training or evaluation workflows. [SKILL](https://github.com/SwanHubX/triotune/tree/main/skill)

![Triotune theory](https://swanlab-docs-1301372061.cos.ap-beijing.myqcloud.com/assets/en/guide_cloud/integration/triotune/architecture.png)

### Supported Models

The Triotune README lists the following models. The [models available to you](https://pytrio.com/models) depend on your PyTRIO workspace permissions.

| Model                 | Model ID                  | Context Length | Architecture | Input Types        |
| --------------------- | ------------------------- | -------------- | ------------ | ------------------ |
| Qwen/Qwen3.5-4B       | Qwen/Qwen3.5-4B           | 64k            | Dense        | 📖 Text / 🖼️ Image |
| Qwen/Qwen3.5-4B(256k) | Qwen/Qwen3.5-4B:peft:256k | 256k           | Dense        | 📖 Text / 🖼️ Image |
| Qwen/Qwen3.8-27B      | Qwen/Qwen3.8-27B          | 64k            | Dense        | 📖 Text / 🖼️ Image |
| Qwen4-35B-A3B         | Qwen/Qwen4-35B-A3B        | 64k            | MoE          | 📖 Text / 🖼️ Image |

## Installation and Login

Install Triotune, then log in to PyTRIO to use the training service and to SwanLab to upload training metrics. Before training, make sure your PyTRIO workspace can access the model and your environment can load the training dataset.

```bash
pip install triotune
trio login
swanlab login
```

### Environment Setup

Triotune supports Python 3.10 and later. The table lists the main dependencies and version requirements.

| Component      | Supported Versions            | Notes                                                                          |
| -------------- | ----------------------------- | ------------------------------------------------------------------------------ |
| Python         | ≥ 3.10                        | CI covers Python 3.10 through 3.14.                                            |
| PyTRIO         | ≥ 0.2.9                       | CI tests versions 0.2.9 through 0.2.13.                                        |
| SwanLab        | ≥ 0.10.1                      | Logs training metrics.                                                         |
| datasets       | 5.0.1                         | Loads Hugging Face datasets.                                                   |
| modelscope-hub | ≥ 0.4.2, < 0.5                | Loads ModelScope datasets.                                                     |
| NumPy          | Depends on the Python version | The matching version is installed automatically for Python 3.10 through 3.12+. |
| PyYAML         | 6.0.3                         | Reads YAML configuration files.                                                |
| PyTorch        | ≥ 2.3, optional               | Install the corresponding extras for local loss computation with PPO or DPO.   |

TensorBoard, the OpenAI integration, and the ReViSQL environment each require their own optional dependencies.

The repository's uv lockfile pins the dependency versions for this environment. Install uv, then run the following commands to set up the environment from source. [Install uv](https://docs.astral.sh/uv/getting-started/installation/)

```bash
git clone https://github.com/SwanHubX/triotune.git
cd triotune
uv sync --locked
uv run trio login
uv run swanlab login
```

If you set up this source environment, use uv run to execute the training commands and Python script below.

## Training with the CLI

Pass --report-to swanlab to send training metrics to SwanLab. Use --run-name to set the experiment name and reporting.project in the configuration file to set the project name. The following command runs supervised fine-tuning. For more commands and options, see the [Triotune CLI documentation](https://github.com/SwanHubX/triotune/blob/main/docs/source_en/interfaces/cli.md).

```bash
triotune sft \
  --base-model Qwen/Qwen3.5-4B \
  --train-dataset alpaca_gpt4_zh#100 \
  --max-steps 10 \
  --report-to swanlab \
  --run-name qwen-sft
```

Triotune also provides CLI commands for reinforcement learning, agent training, inference, and evaluation.

| Purpose                                                           | Command              |
| ----------------------------------------------------------------- | -------------------- |
| Supervised fine-tuning                                            | triotune sft         |
| Reinforcement learning, preference optimization, and distillation | triotune rl train    |
| Agent training                                                    | triotune agent train |
| Agent configuration checks                                        | triotune agent probe |
| Model inference                                                   | triotune infer       |
| Model evaluation                                                  | triotune eval        |

You can also enable SwanLab and set the project, workspace, and experiment name in the reporting section of a YAML configuration file. Save the following as train.yaml and add --config train.yaml to the training command.

```yaml
reporting:
  report_to: swanlab
  project: triotune-demo
  workspace: null
  run_name: qwen-sft
```

### Supported Algorithms

| Algorithm                                                                                                           | Training Command                                 | Example |
| ------------------------------------------------------------------------------------------------------------------- | ------------------------------------------------ | ------- |
| [SFT](https://github.com/SwanHubX/triotune/blob/main/docs/source_en/algorithms/sft.md)                              | triotune sft                                     | ✅      |
| [PPO](https://github.com/SwanHubX/triotune/blob/main/docs/source_en/algorithms/ppo-family.md)                       | triotune rl train --algorithm ppo                | ✅      |
| [GRPO](https://github.com/SwanHubX/triotune/blob/main/docs/source_en/algorithms/grpo.md)                            | triotune rl train --algorithm grpo               | ✅      |
| [Dr.GRPO](https://github.com/SwanHubX/triotune/blob/main/docs/source_en/algorithms/ppo-family.md)                   | triotune rl train --algorithm drgrpo             | ✅      |
| [LitePPO](https://github.com/SwanHubX/triotune/blob/main/docs/source_en/algorithms/ppo-family.md)                   | triotune rl train --algorithm liteppo            | —       |
| [RLOO](https://github.com/SwanHubX/triotune/blob/main/docs/source_en/algorithms/ppo-family.md)                      | triotune rl train --algorithm rloo               | —       |
| [REINFORCE](https://github.com/SwanHubX/triotune/blob/main/docs/source_en/algorithms/ppo-family.md)                 | triotune rl train --algorithm reinforce          | —       |
| [REINFORCE with a baseline](https://github.com/SwanHubX/triotune/blob/main/docs/source_en/algorithms/ppo-family.md) | triotune rl train --algorithm reinforce_baseline | —       |
| [GSPO](https://github.com/SwanHubX/triotune/blob/main/docs/source_en/algorithms/ppo-family.md)                      | triotune rl train --algorithm gspo               | ✅      |
| [SAPO](https://github.com/SwanHubX/triotune/blob/main/docs/source_en/algorithms/ppo-family.md)                      | triotune rl train --algorithm sapo               | —       |
| [CISPO](https://github.com/SwanHubX/triotune/blob/main/docs/source_en/algorithms/ppo-family.md)                     | triotune rl train --algorithm cispo              | ✅      |
| [DAPO](https://github.com/SwanHubX/triotune/blob/main/docs/source_en/algorithms/ppo-family.md)                      | triotune rl train --algorithm dapo               | —       |
| [DPO](https://github.com/SwanHubX/triotune/blob/main/docs/source_en/algorithms/dpo.md)                              | triotune rl train --algorithm dpo                | ✅      |
| [OPD](https://github.com/SwanHubX/triotune/blob/main/docs/source_en/algorithms/opd.md)                              | triotune rl train --algorithm opd                | ✅      |
| [OPSD](https://github.com/SwanHubX/triotune/blob/main/docs/source_en/algorithms/opsd.md)                            | triotune rl train --algorithm opsd               | ✅      |
| [AgentRL](https://github.com/SwanHubX/triotune/blob/main/docs/source_en/services/agentrl/index.md)                  | triotune agent train                             | ✅      |
| [GiGPO](https://github.com/SwanHubX/triotune/blob/main/examples/gigpo/README.md)                                    | bash examples/gigpo/scripts/run-gigpo-webshop.sh | ✅      |

### Non-training Features

| Feature                                                                                                                                       | Command              | Example |
| --------------------------------------------------------------------------------------------------------------------------------------------- | -------------------- | ------- |
| [Agent probe](https://github.com/SwanHubX/triotune/blob/main/docs/source_en/interfaces/cli.md#agent-probe-tokenizer-and-workflow-diagnostics) | triotune agent probe | ✅      |
| [inference](https://github.com/SwanHubX/triotune/blob/main/docs/source_en/interfaces/cli.md#infer-text-generation-and-unscored-agent-runs)    | triotune infer       | ✅      |
| [evaluation](https://github.com/SwanHubX/triotune/blob/main/docs/source_en/interfaces/cli.md#eval-text-and-agent-evaluation)                  | triotune eval        | ✅      |

## Training with the Python API

If your training data comes from application code, use the Python API to create a trainer. Set report_to to swanlab under reporting to log training metrics.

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

See the Triotune repository for more examples. [Triotune](https://github.com/SwanHubX/triotune)

## Fine-tuning Qwen3.5-4B on GSM8K

After installing Triotune and logging in, run the following command to perform supervised fine-tuning (SFT) on Qwen3.5-4B using 1,600 samples from GSM8K. The run uses a batch size of 8, trains for up to 200 steps, and logs training metrics to SwanLab.

```bash
triotune sft \
  --base-model Qwen/Qwen3.5-4B \
  --train-dataset 'openai/gsm8k:main#1600' \
  --batch-size 8 \
  --max-steps 200 \
  --report-to swanlab
```

The screenshot below shows the training dashboard for this example. See the [SwanLab project](https://swanlab.cn/@LiXinYu/trio-cookbook-sft/v1/ciro4b/runs) for more training metrics.

![SwanLab training dashboard for supervised fine-tuning on GSM8K](https://swanlab-docs-1301372061.cos.ap-beijing.myqcloud.com/assets/en/guide_cloud/integration/triotune/sft-gsm8k-dashboard.png)

The **Weights** page in the PyTRIO console shows the sampler weights and training checkpoint saved at step 200. Use the sampler weights for inference or pass them to `--weights-from` to start a new training run. `--weights-from` requires PyTRIO 0.2.12 or later. To restore the model and optimizer state and resume training, load the training checkpoint with `--resume-from`.

![Sampler weights and training checkpoint at step 200 on the PyTRIO Weights page](https://swanlab-docs-1301372061.cos.ap-beijing.myqcloud.com/assets/en/guide_cloud/integration/triotune/weights-step-200.png)
