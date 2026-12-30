# SwanLab Docker Self-Hosted Deployment Guide <img src="/docker.svg" class="deploy-logo" alt="Docker" /> <VersionBadge version="v3.7.0" />

![SwanLab Docker deployment architecture](https://swanlab-docs-1301372061.cos.ap-beijing.myqcloud.com/assets/en/guide_cloud/self_host/docker-deploy/swanlab-docker.jpg)

## 1. Prerequisites

| Requirement     | Specification     | Notes                                                                                                                                                                                                                          |
| --------------- | ----------------- | ------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------ |
| Docker Engine   | `>= 20.10`        | Install Docker Engine using the [Docker installation guide](https://docs.docker.com/engine/install/), or install and start Docker Desktop                                                                                      |
| Docker Compose  | `>= 5.0`          | Required; Docker Desktop usually includes it. On Linux, if it is missing or too old, use the [Docker Compose installation guide](https://docs.docker.com/compose/install/linux/). Ubuntu and CentOS can also use the script below |
| CPU / Memory    | `>= 4 vCPU, 8 GB` | Increase for high concurrency or large workloads                                                                                                                                                                                  |
| Free Disk Space | `>= 50 GiB`       | Metric buffering uses about 40 GiB by default, plus runtime headroom                                                                                                                                                              |
| Network Port    | `8000` by default | Only expose SwanLab's access port                                                                                                                                                                                                 |

## 2. Installation

:::warning

`docker-v2/` is a template directory. Do not run `docker compose up -d` inside it.

:::

```bash
git clone https://github.com/SwanHubX/self-hosted.git
cd self-hosted
```

::: info Install Docker on Ubuntu or CentOS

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

Follow the prompts. PostgreSQL, Redis, ClickHouse, and MinIO all run locally on this host, and the default runtime directory is `./swanlab`. To change settings after installation, edit the `.env` file in the runtime directory.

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

Upgrades overwrite `docker-compose.yaml`. Put custom service or image settings in `docker-compose.override.yaml` in the same runtime directory; upgrades within the same architecture preserve this file.

If startup or health checks fail, the script tries once to restore the previous services. The command still returns an error, and database changes are not reversed. If recovery fails, follow the terminal output to inspect logs and restart services using the backup configuration.

Configuration backups contain no data snapshots. Rollback restores configuration and image versions while keeping current experiments, metrics, and files. It does not restore deleted data or reverse database migrations.

### Legacy Docker Upgrades and Rollback

Cross-architecture migration and rollback do not support Compose override files (such as `docker-compose.override.yaml`). Back them up and move them out of the run directory first, verify the base configuration, and reapply customizations for the target architecture after switching.

When running `./upgrade.sh` on a legacy deployment from before 3.7.0:

- Targets below 3.7.0 (for example `./upgrade.sh ./swanlab --version 3.6.4`) keep the legacy Fluent Bit architecture.
- Targets starting at 3.7.0 migrate the deployment to docker-v2 in place after you confirm, keeping the runtime directory, data path, and existing data while backing up the old configuration to `backups/pre-migrate-<TIMESTAMP>`.
- An existing docker-v2 deployment cannot run images below 3.7.0 via `--version`. To return to the legacy architecture, roll back using the original migration backup in the same runtime directory:

```bash
./upgrade.sh ./swanlab --rollback ./swanlab/backups/pre-migrate-<TIMESTAMP>
```

Legacy rollback restores the old application and gateway configuration while PostgreSQL, Redis, ClickHouse, and MinIO keep their current versions and data. Pause uploads before rolling back; the script waits for buffered metrics to reach ClickHouse and aborts if it cannot confirm delivery. The access port may change, and older versions may fail to display charts, metrics, or entire sections created with newer features.

### Existing docker-v2 Deployments with External Data Services

External data services are no longer supported; PostgreSQL, Redis, ClickHouse, and MinIO all run locally. When running `./upgrade.sh` on a deployment previously configured with external data services, the script warns that upgrading will no longer connect to the existing external data services and will switch to local data services. Existing external data is not deleted, and the previous connection settings are backed up to `backups/pre-upgrade-<TIMESTAMP>/.env`. After upgrading, you can import your existing data into the local data services.

## 4. Adjust Vector Instances

To view or change the number of metric buffer (Vector) instances, run `./configure.sh` from `self-hosted/docker-v2/` (do not use `docker compose --scale`):

```bash
# Show the current Vector instance count (read-only)
./configure.sh --status

# Set Vector to 2 instances in a specific runtime directory
./configure.sh ./swanlab --vector 2

# Open the interactive configuration flow
./configure.sh
```

Without a path, the script searches `docker-v2/swanlab`, `swanlab`, and `docker/swanlab` for a unique docker-v2 deployment. If multiple deployments exist or you use a custom directory, specify the path explicitly, such as `./configure.sh /opt/swanlab --vector 2`.

The script backs up `.env` before changing the instance count. Each Vector instance uses its own buffer directory (~40 GiB by default), so verify disk headroom before scaling up. When scaling down, the script pauses metric ingestion and waits for buffered metrics to finish flushing first.
