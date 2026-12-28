# SwanLab Docker Self-Hosted Deployment Guide <img src="/docker.svg" class="deploy-logo" alt="Docker" /> <VersionBadge version="v3.7.0" />

![SwanLab Docker deployment architecture](https://swanlab-docs-1301372061.cos.ap-beijing.myqcloud.com/assets/en/guide_cloud/self_host/docker-deploy/swanlab-docker.jpg)

## 1. Prerequisites

| Requirement     | Specification     | Notes                                                                                                                                                                                                                          |
| --------------- | ----------------- | ------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------ |
| Docker Engine   | `>= 20.10`        | Install Docker Engine using the [Docker installation guide](https://docs.docker.com/engine/install/), or install and start Docker Desktop                                                                                      |
| Docker Compose  | `>= 5.0`          | Required; Docker Desktop usually includes it. On Linux, if it is missing or too old, use the [Docker Compose installation guide](https://docs.docker.com/compose/install/linux/). Ubuntu x86_64 can also use the scripts below |
| CPU / Memory    | `>= 4 vCPU, 8 GB` | Increase for high concurrency or large workloads                                                                                                                                                                               |
| Free Disk Space | `>= 50 GiB`       | Metric buffering uses about 40 GiB by default, plus runtime headroom                                                                                                                                                           |
| Network Port    | `8000` by default | Expose SwanLab's access port; for external object storage, allow its actual address and port                                                                                                                                   |

## 2. Installation

:::warning

`docker-v2/` is a template directory. Do not run `docker compose up -d` inside it.

:::

```bash
git clone https://github.com/SwanHubX/self-hosted.git
cd self-hosted
```

On Ubuntu x86_64, if Docker is not installed yet, run this command from `self-hosted/`:

```bash
bash scripts/install-docker.sh
```

Sign in again after installation so the Docker group membership takes effect, then run `docker info` to confirm that Docker is working. On macOS or Windows, install and start Docker Desktop.

Once the environment is ready, install SwanLab:

```bash
cd docker-v2
./install.sh
```

Follow the prompts to complete installation.

The default runtime directory is `./swanlab`, and the configuration file is `./swanlab/.env`. Edit that file for subsequent configuration.

::: info

To deploy or upgrade in CI, pipelines, or another non-interactive terminal, see [Non-Interactive Deployment](./non-interactive-deployment.md).

:::

### 2.1 Verify and Access

```bash
./check.sh ./swanlab
```

1. Open `http://<SERVER_IP>:<PORT>`; the default is `http://localhost:8000`.
2. Activate the primary account with a license on the first visit. For personal use, request one on the [SwanLab website](https://swanlab.cn) under **Settings** → **Account & License**.

![Activate the primary account](https://swanlab-docs-1301372061.cos.ap-beijing.myqcloud.com/assets/en/guide_cloud/self_host/docker-deploy/create-account.png)

![Request a license](https://swanlab-docs-1301372061.cos.ap-beijing.myqcloud.com/assets/en/guide_cloud/self_host/docker-deploy/apply-license.png)

![Fill in activation details](https://swanlab-docs-1301372061.cos.ap-beijing.myqcloud.com/assets/en/guide_cloud/self_host/docker-deploy/quick-start.png)

3. Log in to SwanLab from your training environment to start logging experiments:

```bash
swanlab login --host <IP_ADDRESS>
```

For servers without internet access, load the images as described in [Offline Deployment](./offline-deployment.md), then install.

## 3. Upgrade and Rollback

Starting with 3.7.0, use the scripts in this directory for both fresh installs and existing Docker deployments. Run `install.sh` for a fresh install and `upgrade.sh <run-directory>` for an existing deployment. For deployments created with the legacy `docker/` setup before 3.7.0, the upgrade script detects the legacy Compose configuration and offers an in-place migration after confirmation. It preserves the existing run directory, data paths, and data. This migration requires an interactive terminal and manual confirmation, which cannot be bypassed in a non-interactive run. Review the migration prompt and schedule a maintenance window first.

```bash
# Update deployment scripts and Docker configuration files from the self-hosted repository root
git pull
cd docker-v2

# Pre-upgrade check
./upgrade.sh ./swanlab --check

# Upgrade
./upgrade.sh ./swanlab

# Select the SwanLab version to upgrade to (configuration files still come from the current repository)
./upgrade.sh ./swanlab --version <VERSION>

# Roll back to a specific configuration backup
./upgrade.sh ./swanlab --rollback ./swanlab/backups/pre-upgrade-<TIMESTAMP>/
```

Upgrading briefly interrupts service. Back up the databases separately before upgrading; configuration backups contain no database snapshot. Failed upgrades do not roll back automatically, and stopped services may need manual recovery. Follow the script output to repair the deployment or roll back. Rollback restores configuration and image versions only. It does not reverse database migrations or restore database data. A legacy migration also backs up the old Compose file in the existing run directory and records migration metadata.

To customize services or images, use `./swanlab/docker-compose.override.yaml`. Do not edit the main `./swanlab/docker-compose.yaml`; upgrades overwrite it.

## 4. Change Data Services

To change PostgreSQL, Redis, ClickHouse, or object storage after installation, run this from `self-hosted/docker-v2/`:

```bash
./configure.sh ./swanlab
```

There is no need to edit `.env` manually first. The script prompts for the services to switch, external connection addresses, credentials, object storage details, and the number of metric buffer instances. It writes them to `./swanlab/.env`, then asks whether to apply the configuration immediately.

Prepare the target databases, accounts, permissions, and object storage buckets first. `configure.sh` does not migrate existing data; migrate it separately if you need to keep it. When switching back to local services, any data still retained in the local directories is used. If no local data exists, the service starts with an empty database; data added to external services is not copied back.
