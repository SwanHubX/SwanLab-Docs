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

::: info Install Docker on Ubuntu x86_64

If Docker is not installed yet, run this command from `self-hosted/`:

```bash
bash scripts/install-docker.sh
```

Sign in again after installation so the Docker group membership takes effect, then run `docker info` to confirm that Docker is working. Before continuing, return to the root of the `self-hosted/` repository you cloned earlier.

:::

On macOS or Windows, install and start Docker Desktop.

Once the environment is ready, install SwanLab:

```bash
cd docker-v2
./install.sh
```

Follow the prompts. The default runtime directory is `./swanlab`. To change settings after installation, edit the `.env` file in the runtime directory.

If you have prepared a configuration file, run `./install.sh /opt/swanlab -e /secure/swanlab.env -s` to skip the prompts.

### 2.1 Verify and Access

```bash
./check.sh
```

Without a path, the script checks both `docker-v2/swanlab` and `docker/swanlab` in the repository, skipping any missing directory. To check a specific deployment, run `./check.sh /opt/swanlab` with its runtime directory.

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

Starting with 3.7.0, use `docker-v2/upgrade.sh` for all existing deployments. Schedule downtime and back up your databases and object storage separately. Upgrades and rollbacks require manual confirmation in an interactive terminal. Only `--check` can run unattended.

Without a path, the script searches `docker-v2/swanlab`, `swanlab`, and `docker/swanlab` in the repository. It selects a unique docker-v2 deployment and only looks for a legacy deployment if it finds none. For multiple matches of the same type or a custom directory, specify the path explicitly, for example `./upgrade.sh /opt/swanlab --check`.

```bash
# Update deployment scripts and Docker configuration files from the self-hosted repository root
git pull
cd docker-v2

# Pre-upgrade check
./upgrade.sh --check

# Upgrade
./upgrade.sh

# Select the SwanLab version to upgrade to (configuration files still come from the current repository)
./upgrade.sh ./swanlab --version <VERSION>

# Roll back to a specific configuration backup
./upgrade.sh ./swanlab --rollback ./swanlab/backups/pre-upgrade-<TIMESTAMP>/
```

When you [upgrade a legacy Docker deployment](./deploy.md) created before 3.7.0, the script migrates in place after confirmation. It keeps the runtime directory, data paths, and existing data, backs up the old Compose file, and records migration details.

Upgrades overwrite `docker-compose.yaml`. Put custom service or image settings in `docker-compose.override.yaml` in the same runtime directory.

If an upgrade fails, follow the script output to repair the deployment or roll back. Rollback is manual and you may need to restart stopped services. Configuration backups contain no data snapshots. Rollback restores configuration and image versions only. It cannot reverse database migrations or restore data.

## 4. Change Data Services

To change PostgreSQL, Redis, ClickHouse, or object storage after installation, run this from `self-hosted/docker-v2/`:

```bash
./configure.sh
```

The script searches the same three directories for a unique docker-v2 deployment. You can also specify the path with `./configure.sh /opt/swanlab`.

There is no need to edit `.env` manually first. The script prompts for the services to switch, external connection addresses, credentials, object storage details, and the number of metric buffer instances. It writes them to `.env` in the runtime directory, then asks whether to apply the configuration immediately.

Prepare the target databases, accounts, permissions, and object storage buckets first. `configure.sh` does not migrate existing data; migrate it separately if you need to keep it. When switching back to local services, any data still retained in the local directories is used. If no local data exists, the service starts with an empty database; data added to external services is not copied back.
