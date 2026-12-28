# 纯离线环境部署

> [!NOTE]
>
> 本页介绍如何在无法联网的环境中打包、加载 SwanLab 镜像，并完成安装或升级。

## 1. 拉取镜像

在联网机器上执行 [pull-images.sh](https://github.com/SwanHubX/self-hosted/blob/main/scripts/pull-images.sh)，用 `--v2` 拉取当前 Docker 部署所需镜像：

```bash
cd self-hosted/scripts

# Docker
./pull-images.sh --v2 --save
```

| 参数     | 说明                              |
| -------- | --------------------------------- |
| `--v2`   | 拉取当前 Docker 部署所需镜像      |
| `--save` | 拉取后打包为 `swanlab_images.tar` |
| `--list` | 只打印镜像清单，不执行拉取        |

> 需要在相同 CPU 架构的机器上打包镜像。例如目标服务器为 AMD64，则不要在 ARM64 的笔记本上打包。

## 2. 镜像清单

### Docker

| 组件           | 镜像                                                                   | 说明                                             |
| -------------- | ---------------------------------------------------------------------- | ------------------------------------------------ |
| Traefik        | `repo.swanlab.cn/public/traefik:3.6`                                   | 访问入口与反向代理                               |
| Identify       | `repo.swanlab.cn/public/swanlab-helper/identify:v2.1`                  | 登录鉴权辅助组件                                 |
| Vector         | `repo.swanlab.cn/public/vector:0.61.0-debian`                          | 指标缓冲组件                                     |
| PostgreSQL     | `repo.swanlab.cn/self-hosted/postgres:16.1`                            | PostgreSQL关系型数据库（用户、项目、实验元数据） |
| Redis          | `repo.swanlab.cn/self-hosted/redis-stack:7.4.0-v8`                     | 缓存与会话存储                                   |
| ClickHouse     | `repo.swanlab.cn/self-hosted/clickhouse-server:24.3`                   | 实验指标与日志数据库                             |
| MinIO          | `repo.swanlab.cn/self-hosted/minio/minio:RELEASE.2025-09-07T16-13-09Z` | 内置对象存储（实验媒体资源与导出日志文件）       |
| MinIO MC       | `repo.swanlab.cn/self-hosted/minio/mc:RELEASE.2025-08-13T08-35-41Z`    | 对象存储初始化工具                               |
| swanlab-server | `repo.swanlab.cn/self-hosted/swanlab-server:v3.7.0`                    | 后端核心服务                                     |
| swanlab-auth   | `repo.swanlab.cn/self-hosted/swanlab-auth:v3.7.0`                      | 认证与鉴权服务                                   |
| swanlab-house  | `repo.swanlab.cn/self-hosted/swanlab-house:v3.7.0`                     | 后端实验指标分析服务                             |
| swanlab-cloud  | `repo.swanlab.cn/self-hosted/swanlab-cloud:v3.7.0`                     | 前端实验图表渲染组件                             |
| swanlab-next   | `repo.swanlab.cn/self-hosted/swanlab-next:v3.7.0`                      | 前端界面                                         |

## 3. 加载镜像

将 `self-hosted` 仓库与 `swanlab_images.tar` 上传到目标服务器（可使用 `scp` / `sftp`），然后加载镜像：

```bash
docker load -i swanlab_images.tar
```

加载完成后，按 [Docker 私有化部署指南](./deploy-v2.md) 安装：

```bash
cd self-hosted/docker-v2
./install.sh -o
```

`-o` 会跳过镜像拉取，并检查所需镜像是否已经在本地。镜像版本需要与安装时选择的 SwanLab 版本一致。`pull-images.sh --v2` 打包的是当前仓库对应的一组版本；如果要安装其他版本，请使用对应版本的仓库和镜像包。

## 4. 离线升级

1. 更新目标机器上的 `self-hosted` 仓库，获取新版本的脚本和 Docker 配置文件。
2. 在联网机器使用对应版本的仓库执行 `./pull-images.sh --v2 --save`，把镜像包传到目标机器并执行 `docker load -i swanlab_images.tar`。
3. 在目标机器的 `self-hosted/docker-v2/` 目录执行：

```bash
./upgrade.sh ./swanlab -o
```

离线升级不会拉取镜像。缺少所需镜像时，脚本会在替换配置前中止。升级仍会短暂中断服务，回滚边界见 [Docker 私有化部署指南](./deploy-v2.md) 的「升级与回滚」。
