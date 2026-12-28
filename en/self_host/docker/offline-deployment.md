# Offline Deployment

> [!NOTE]
>
> This guide explains how to package and load SwanLab container images in air-gapped environments, then install or upgrade the deployment.

## 1. Pull and Package Images

On an internet-connected machine, run [pull-images.sh](https://github.com/SwanHubX/self-hosted/blob/main/scripts/pull-images.sh) to package the images required by the current Docker deployment:

```bash
cd self-hosted/scripts

# Docker
./pull-images.sh --save
```

| Option   | Description                                    |
| -------- | ---------------------------------------------- |
| `--save` | Export pulled images into `swanlab_images.tar` |
| `--list` | Print the image list without pulling           |

> Package the images on a host with the **same CPU architecture** as your target server. For example, if your target server is AMD64, do not package images on an ARM64 laptop.

## 2. Image List

### Docker

| Component      | Image                                                                  | Description                                                |
| -------------- | ---------------------------------------------------------------------- | ---------------------------------------------------------- |
| Traefik        | `repo.swanlab.cn/public/traefik:3.6`                                   | Access entrypoint and reverse proxy                        |
| Identify       | `repo.swanlab.cn/public/swanlab-helper/identify:v2.1`                  | Login authentication helper                                |
| Vector         | `repo.swanlab.cn/public/vector:0.61.0-debian`                          | Metric buffering component                                 |
| PostgreSQL     | `repo.swanlab.cn/self-hosted/postgres:16.1`                            | Relational database (users, projects, experiment metadata) |
| Redis          | `repo.swanlab.cn/self-hosted/redis-stack:7.4.0-v8`                     | Cache and session store                                    |
| ClickHouse     | `repo.swanlab.cn/self-hosted/clickhouse-server:24.3`                   | Time-series database for experiment metrics and logs       |
| MinIO          | `repo.swanlab.cn/self-hosted/minio/minio:RELEASE.2025-09-07T16-13-09Z` | Built-in object storage (media assets and exported logs)   |
| MinIO MC       | `repo.swanlab.cn/self-hosted/minio/mc:RELEASE.2025-08-13T08-35-41Z`    | Object storage initialization tool                         |
| swanlab-server | `repo.swanlab.cn/self-hosted/swanlab-server:v3.7.0`                    | Core backend service                                       |
| swanlab-auth   | `repo.swanlab.cn/self-hosted/swanlab-auth:v3.7.0`                      | Authentication and authorization service                   |
| swanlab-house  | `repo.swanlab.cn/self-hosted/swanlab-house:v3.7.0`                     | Experiment metrics ingestion and analytics backend         |
| swanlab-cloud  | `repo.swanlab.cn/self-hosted/swanlab-cloud:v3.7.0`                     | Frontend chart rendering service                           |
| swanlab-next   | `repo.swanlab.cn/self-hosted/swanlab-next:v3.7.0`                      | Web UI frontend                                            |

## 3. Load Images

Transfer the `self-hosted` repository and `swanlab_images.tar` to the target server (e.g., via `scp` or `sftp`), then load the archive:

```bash
docker load -i swanlab_images.tar
```

Once loaded, install following the [Docker Self-Hosted Deployment Guide](./deploy-v2.md):

```bash
cd self-hosted/docker-v2
./install.sh -o
```

`-o` skips image pulls and checks that all required images already exist locally. Image versions must match the SwanLab version selected for installation. `pull-images.sh` packages the versions corresponding to the current repository. To install a different version, use the repository and image archive for that version.

## 4. Offline Upgrade

1. Update the `self-hosted` repository on the target machine to get the new scripts and Docker configuration files.
2. On an internet-connected machine using the matching repository version, run `./pull-images.sh --save`, transfer the archive to the target machine, and run `docker load -i swanlab_images.tar`.
3. In an interactive terminal on the target machine, go to `self-hosted/docker-v2/`. Replace `./swanlab` with your runtime directory and confirm the upgrade when prompted.

```bash
./upgrade.sh ./swanlab -o
```

Offline upgrades do not pull images. If a required image is missing, the script stops before replacing configuration. The upgrade still interrupts service briefly; see Upgrading & Rollback in the [Docker Self-Hosted Deployment Guide](./deploy-v2.md) for rollback boundaries.
