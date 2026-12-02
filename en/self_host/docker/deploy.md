# Deploying with Docker (Legacy) <img src="/docker.svg" class="deploy-logo" alt="Docker" /> <VersionBadge version="v3.7.0" />

Follow the steps below to deploy self-hosted SwanLab (Community Edition).

:::note
This guide covers the legacy single-instance deployment (`docker/`). For new deployments, we recommend the [Docker-v2 Self-Hosted Deployment Guide](./deploy-v2.md), which supports multi-replica application services, Vector metric buffering, and external data services. Existing single-instance deployments can continue upgrading with this guide.
:::

![logo](https://swanlab-docs-1301372061.cos.ap-beijing.myqcloud.com/assets/en/guide_cloud/self_host/docker-deploy/swanlab-docker.jpg)

## Prerequisites

> Before installing SwanLab, make sure your machine meets the following minimum system requirements:
>
> - CPU >= 2 cores
> - Memory >= 4 GB
> - Storage >= 20 GB

Self-hosted SwanLab requires **Docker Compose** for installation and deployment. Choose the appropriate Docker and Compose versions for your operating system from the table below.

**If you already have Docker installed, skip this step.**

| Operating System             | Software                                            | Notes                                                                                                                                                                                                                                                                                                                                                                                  |
| ---------------------------- | --------------------------------------------------- | -------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| macOS 10.14 or later         | Docker Desktop                                      | Configure the Docker VM with at least 2 vCPUs and 8 GB of initial memory; otherwise, the installation may fail. See the [Docker Desktop for Mac installation guide](https://docs.docker.com/desktop/install/mac-install/) for details.                                                                                                                                                 |
| Windows (with WSL 2 enabled) | Docker Desktop                                      | We recommend storing source code and other data bound to Linux containers in the Linux filesystem rather than the Windows filesystem. See [Install Linux on Windows with WSL](https://learn.microsoft.com/en-us/windows/wsl/install) and [Docker Desktop on Windows with the WSL 2 backend](https://docs.docker.com/desktop/setup/install/windows-install/#wsl-2-backend) for details. |
| Linux                        | Docker 19.03 or later, Docker Compose 1.28 or later | See the [Docker installation guide](https://docs.docker.com/engine/install/) and [Docker Compose installation guide](https://docs.docker.com/compose/install/) for instructions.                                                                                                                                                                                                       |

> If Docker is not installed yet, you can run our [installation script](https://docs.docker.com/desktop/install/mac-install/).

---

**Port Configuration**

If you deploy SwanLab on a server and want to access it remotely and log experiments, make sure the following two ports are open:

| Port | Configurable | Description                                                                                                      |
| ---- | ------------ | ---------------------------------------------------------------------------------------------------------------- |
| 8000 | Yes          | Gateway port for incoming external requests. In public-facing environments, setting this to `80` is recommended. |
| 9000 | No           | MinIO signing port for object storage access. This port is fixed and cannot be changed.                          |

> The gateway port (default: `8000`) can be changed before or after deployment—make sure you open whichever port you configure.

## 1. Clone the Repository

Clone the `self-hosted` repository with Git:

```bash
git clone https://github.com/SwanHubX/self-hosted.git
cd self-hosted
```

## 2. One-Click Installation

> If you're on Windows, make sure WSL 2 and Docker Desktop are installed and running.
> <img src="https://swanlab-docs-1301372061.cos.ap-beijing.myqcloud.com/assets/en/guide_cloud/self_host/docker-deploy/wsl-dockerinfo.png" width="600"/>

> Run the `.sh` installation script inside the WSL 2 filesystem.
> <img src="https://swanlab-docs-1301372061.cos.ap-beijing.myqcloud.com/assets/en/guide_cloud/self_host/docker-deploy/wsl-bash.png" width="600"/>

The default installation script is located at `docker/install.sh`. Run it to install all required containers and complete initial setup:

```bash
cd ./docker
./install.sh
```

The default script pulls from a mirror in China for fast downloads within mainland China.

If you prefer to pull images from [Docker Hub](https://hub.docker.com/), run the following script instead:

```bash
./install-dockerhub.sh
```

## 3. Activate the Primary Account

SwanLab Community Edition listens on port `8000` by default. With the default configuration, open `http://localhost:8000` in your browser to access SwanLab.

> If SwanLab is deployed on a different port, open Docker Desktop and check the port mapping next to the `traefik` container (for example, `64703:80`), then visit `http://localhost:64703`.

![](https://swanlab-docs-1301372061.cos.ap-beijing.myqcloud.com/assets/en/guide_cloud/self_host/docker-deploy/create-account.png)

Next, activate your primary account. Activation requires a license—for personal use, you can request one for free on the [SwanLab official website](https://swanlab.cn) under **Settings** → **Account & License**.

![](https://swanlab-docs-1301372061.cos.ap-beijing.myqcloud.com/assets/en/guide_cloud/self_host/docker-deploy/apply-license.png)

Once you have your license, return to the activation page, enter your username, password, password confirmation, and license key, then click **Activate** to finish creating your account.

![](https://swanlab-docs-1301372061.cos.ap-beijing.myqcloud.com/assets/en/guide_cloud/self_host/docker-deploy/quick-start.png)

## 4. Start Your First Experiment

Log in via the Python SDK:

```bash
swanlab login --host <IP_ADDRESS>
```

> If you have logged in before and want to sign in again, run:
> `swanlab login --host <IP_ADDRESS> --relogin`.

Press Enter and paste your API key to finish logging in. Your SwanLab experiments will now be uploaded to your self-hosted instance by default.

---

Test script:

```python
import swanlab
import random

# Create a SwanLab project
swanlab.init(
    # Set the project name
    project="my-awesome-project",

    # Set hyperparameters
    config={
        "learning_rate": 0.02,
        "architecture": "CNN",
        "dataset": "CIFAR-100",
        "epochs": 10
    }
)

# Simulate a training run
epochs = 10
offset = random.random() / 5
for epoch in range(2, epochs):
  acc = 1 - 2 ** -epoch - random.random() / epoch - offset
  loss = 2 ** -epoch + random.random() / epoch + offset

  # Log training metrics
  swanlab.log({"acc": acc, "loss": loss})

# [Optional] Finish the run (required in notebook environments)
swanlab.finish()
```

After running the script, view your experiment in the web UI:

![](https://swanlab-docs-1301372061.cos.ap-beijing.myqcloud.com/assets/en/guide_cloud/self_host/docker-deploy/test-experiment.png)

## Upgrading

To upgrade your self-hosted deployment to the latest version, run the following commands:

```bash
# From your existing self-hosted repository directory
cd ./docker
./upgrade.sh
```

Expected CLI output after a successful upgrade:

![](https://swanlab-docs-1301372061.cos.ap-beijing.myqcloud.com/assets/en/guide_cloud/self_host/docker-deploy/upgrade.png)
