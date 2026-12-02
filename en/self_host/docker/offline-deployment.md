# Offline Deployment

> [!NOTE]
>
> This guide explains how to pull, package, and load SwanLab container images for air-gapped environments. For installation and upgrade steps, refer to the corresponding deployment guide.

## 1. Pull and Package Images

On an internet-connected machine, run [pull-images.sh](https://github.com/SwanHubX/self-hosted/blob/main/scripts/pull-images.sh). The script maintains image lists for both Docker-v2 and Docker-legacy—pass `--v2` to select Docker-v2:

```bash
cd self-hosted/scripts

# Docker-v2 (Recommended)
./pull-images.sh --v2 --save

# Docker-legacy
./pull-images.sh --save
```

| Option   | Description                                                          |
| -------- | -------------------------------------------------------------------- |
| `--v2`   | Pull Docker-v2 images; defaults to legacy Docker images when omitted |
| `--save` | Export pulled images into `swanlab_images.tar`                       |
| `--list` | Print the image list without pulling                                 |

> Package the images on a host with the **same CPU architecture** as your target server. For example, if your target server is AMD64, do not package images on an ARM64 laptop.

## 2. Image List

### Docker-v2 (Recommended)

| Component      | Image                                                                  | Description                                                   |
| -------------- | ---------------------------------------------------------------------- | ------------------------------------------------------------- |
| Traefik        | `repo.swanlab.cn/public/traefik:3.6`                                   | Reverse proxy / API gateway                                   |
| Identify       | `repo.swanlab.cn/public/swanlab-helper/identify:v2.1`                  | Gateway authentication helper                                 |
| Vector         | `repo.swanlab.cn/public/vector:0.61.0-debian`                          | Metric buffering and forwarding                               |
| PostgreSQL     | `repo.swanlab.cn/self-hosted/postgres:16.1`                            | Relational database (users, projects, experiment metadata)    |
| Redis          | `repo.swanlab.cn/self-hosted/redis-stack:7.4.0-v8`                     | Cache and session store                                       |
| ClickHouse     | `repo.swanlab.cn/self-hosted/clickhouse-server:24.3`                   | Time-series database for experiment metrics and logs          |
| MinIO          | `repo.swanlab.cn/self-hosted/minio/minio:RELEASE.2025-09-07T16-13-09Z` | S3-compatible object storage (media assets and exported logs) |
| MinIO MC       | `repo.swanlab.cn/self-hosted/minio/mc:RELEASE.2025-08-13T08-35-41Z`    | MinIO CLI client (bucket initialization, etc.)                |
| swanlab-server | `repo.swanlab.cn/self-hosted/swanlab-server:v3.7.0`                    | Core backend service                                          |
| swanlab-auth   | `repo.swanlab.cn/self-hosted/swanlab-auth:v3.7.0`                      | Authentication and authorization service                      |
| swanlab-house  | `repo.swanlab.cn/self-hosted/swanlab-house:v3.7.0`                     | Experiment metrics ingestion and analytics backend            |
| swanlab-cloud  | `repo.swanlab.cn/self-hosted/swanlab-cloud:v3.7.0`                     | Frontend chart rendering service                              |
| swanlab-next   | `repo.swanlab.cn/self-hosted/swanlab-next:v3.7.0`                      | Web UI frontend                                               |

### Docker-legacy

| Component      | Image                                                                  | Description                                                   |
| -------------- | ---------------------------------------------------------------------- | ------------------------------------------------------------- |
| Traefik        | `repo.swanlab.cn/self-hosted/traefik:v3.1`                             | Reverse proxy / API gateway                                   |
| PostgreSQL     | `repo.swanlab.cn/self-hosted/postgres:16.1`                            | Relational database (users, projects, experiment metadata)    |
| Redis          | `repo.swanlab.cn/self-hosted/redis-stack:7.2.0-v15`                    | Cache and session store                                       |
| ClickHouse     | `repo.swanlab.cn/self-hosted/clickhouse-server:24.3`                   | Time-series database for experiment metrics and logs          |
| logrotate      | `repo.swanlab.cn/self-hosted/logrotate:1.0`                            | Container log rotation                                        |
| Fluent Bit     | `repo.swanlab.cn/self-hosted/fluent-bit:3.1`                           | Log collection and forwarding                                 |
| MinIO          | `repo.swanlab.cn/self-hosted/minio/minio:RELEASE.2025-02-28T09-55-16Z` | S3-compatible object storage (media assets and exported logs) |
| MinIO MC       | `repo.swanlab.cn/self-hosted/minio/mc:RELEASE.2025-04-08T15-39-49Z`    | MinIO CLI client (bucket initialization, etc.)                |
| swanlab-server | `repo.swanlab.cn/self-hosted/swanlab-server:v3.7.0`                    | Core backend service                                          |
| swanlab-house  | `repo.swanlab.cn/self-hosted/swanlab-house:v3.7.0`                     | Experiment metrics ingestion and analytics backend            |
| swanlab-cloud  | `repo.swanlab.cn/self-hosted/swanlab-cloud:v3.7.0`                     | Frontend chart rendering service                              |
| swanlab-next   | `repo.swanlab.cn/self-hosted/swanlab-next:v3.7.0`                      | Web UI frontend                                               |

## 3. Load Images

Transfer the `self-hosted` repository and `swanlab_images.tar` to the target server (e.g., via `scp` or `sftp`), then load the archive:

```bash
docker load -i swanlab_images.tar
```

Once loaded, proceed with your chosen deployment guide:

- [Docker-v2 Self-Hosted Deployment Guide (Recommended)](./deploy-v2.md)
- [Deploying with Docker (Legacy)](./deploy.md)

> For offline upgrades, pull and load the new version's images first, then follow the upgrade steps in your deployment guide.
