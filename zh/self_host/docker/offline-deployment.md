# 纯离线环境部署

> [!NOTE]
>
> 本页介绍如何在无法联网的环境中拉取并加载 SwanLab 镜像。安装与升级请参考对应的部署文档。

## 1. 拉取镜像

在联网机器上执行 [pull-images.sh](https://github.com/SwanHubX/self-hosted/blob/main/scripts/pull-images.sh)。脚本包含 Docker-v2 与 Docker-legacy 两套镜像清单，用 `--v2` 选择要拉取的版本：

```bash
cd self-hosted/scripts

# Docker-v2（推荐）
./pull-images.sh --v2 --save

# Docker-legacy（旧版）
./pull-images.sh --save
```

| 参数     | 说明                                                        |
| -------- | ----------------------------------------------------------- |
| `--v2`   | 拉取 Docker-v2 镜像；不加 `--v2` 时默认拉取旧版 Docker 镜像 |
| `--save` | 拉取后打包为 `swanlab_images.tar`                           |
| `--list` | 只打印镜像清单，不执行拉取                                  |

> 需要在相同 CPU 架构的机器上打包镜像。例如目标服务器为 AMD64，则不要在 ARM64 的笔记本上打包。

## 2. 镜像清单

### Docker-v2（推荐）

| 组件           | 镜像                                                                   | 说明                                             |
| -------------- | ---------------------------------------------------------------------- | ------------------------------------------------ |
| Traefik        | `repo.swanlab.cn/public/traefik:3.6`                                   | 反向代理 / 网关入口                              |
| Identify       | `repo.swanlab.cn/public/swanlab-helper/identify:v2.1`                  | 网关鉴权辅助镜像                                 |
| Vector         | `repo.swanlab.cn/public/vector:0.61.0-debian`                          | 指标缓冲与转发                                   |
| PostgreSQL     | `repo.swanlab.cn/self-hosted/postgres:16.1`                            | PostgreSQL关系型数据库（用户、项目、实验元数据） |
| Redis          | `repo.swanlab.cn/self-hosted/redis-stack:7.4.0-v8`                     | 缓存与会话存储                                   |
| ClickHouse     | `repo.swanlab.cn/self-hosted/clickhouse-server:24.3`                   | 实验指标与日志数据库                             |
| MinIO          | `repo.swanlab.cn/self-hosted/minio/minio:RELEASE.2025-09-07T16-13-09Z` | S3 兼容对象存储（实验媒体资源与导出日志文件）    |
| MinIO MC       | `repo.swanlab.cn/self-hosted/minio/mc:RELEASE.2025-08-13T08-35-41Z`    | MinIO 客户端工具（用于初始化存储桶等）           |
| swanlab-server | `repo.swanlab.cn/self-hosted/swanlab-server:v3.6.4`                    | 后端核心服务                                     |
| swanlab-auth   | `repo.swanlab.cn/self-hosted/swanlab-auth:v3.6.4`                      | 认证与鉴权服务                                   |
| swanlab-house  | `repo.swanlab.cn/self-hosted/swanlab-house:v3.6.4`                     | 后端实验指标分析服务                             |
| swanlab-cloud  | `repo.swanlab.cn/self-hosted/swanlab-cloud:v3.6.4`                     | 前端实验图表渲染组件                             |
| swanlab-next   | `repo.swanlab.cn/self-hosted/swanlab-next:v3.6.4`                      | 前端界面                                         |

### Docker-legacy（旧版）

| 组件           | 镜像                                                                   | 说明                                             |
| -------------- | ---------------------------------------------------------------------- | ------------------------------------------------ |
| Traefik        | `repo.swanlab.cn/self-hosted/traefik:v3.1`                             | 反向代理 / 网关入口                              |
| PostgreSQL     | `repo.swanlab.cn/self-hosted/postgres:16.1`                            | PostgreSQL关系型数据库（用户、项目、实验元数据） |
| Redis          | `repo.swanlab.cn/self-hosted/redis-stack:7.2.0-v15`                    | 缓存与会话存储                                   |
| ClickHouse     | `repo.swanlab.cn/self-hosted/clickhouse-server:24.3`                   | 实验指标与日志数据库                             |
| logrotate      | `repo.swanlab.cn/self-hosted/logrotate:1.0`                            | 容器日志轮转                                     |
| Fluent Bit     | `repo.swanlab.cn/self-hosted/fluent-bit:3.1`                           | 日志采集与转发                                   |
| MinIO          | `repo.swanlab.cn/self-hosted/minio/minio:RELEASE.2025-02-28T09-55-16Z` | S3 兼容对象存储（实验媒体资源与导出日志文件）    |
| MinIO MC       | `repo.swanlab.cn/self-hosted/minio/mc:RELEASE.2025-04-08T15-39-49Z`    | MinIO 客户端工具（用于初始化存储桶等）           |
| swanlab-server | `repo.swanlab.cn/self-hosted/swanlab-server:v3.6.4`                    | 后端核心服务                                     |
| swanlab-house  | `repo.swanlab.cn/self-hosted/swanlab-house:v3.6.4`                     | 后端实验指标分析服务                             |
| swanlab-cloud  | `repo.swanlab.cn/self-hosted/swanlab-cloud:v3.6.4`                     | 前端实验图表渲染组件                             |
| swanlab-next   | `repo.swanlab.cn/self-hosted/swanlab-next:v3.6.4`                      | 前端界面                                         |

## 3. 加载镜像

将 `self-hosted` 仓库与 `swanlab_images.tar` 上传到目标服务器（可使用 `scp` / `sftp`），然后加载镜像：

```bash
docker load -i swanlab_images.tar
```

加载完成后，按使用的方案继续安装：

- [Docker 多副本部署与运维（Docker-v2）](./deploy-v2.md)
- [使用 Docker 进行部署（旧版）](./deploy.md)

> 离线升级同样先拉取新版本镜像并加载，再执行对应部署文档中的升级步骤。
