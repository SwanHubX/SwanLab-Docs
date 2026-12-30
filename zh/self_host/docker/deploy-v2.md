# SwanLab Docker 私有化部署指南 <img src="/docker.svg" class="deploy-logo" alt="Docker" /> <VersionBadge version="v3.7.0" />

![SwanLab Docker 部署架构](https://swanlab-docs-1301372061.cos.ap-beijing.myqcloud.com/assets/zh/guide_cloud/self_host/docker-deploy/swanlab-docker.jpg)

## 1. 环境要求

| 项目           | 要求           | 说明                                                                                                                                                                       |
| -------------- | -------------- | -------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| Docker Engine  | `>= 20.10`     | 先按 [Docker 安装文档](https://docs.docker.com/engine/install/) 安装 Docker Engine，或安装并启动 Docker Desktop                                                            |
| Docker Compose | `>= 5.0`       | 必需；Docker Desktop 通常已包含。Linux 缺少或版本过低时，按 [Docker Compose 安装文档](https://docs.docker.com/compose/install/linux/) 安装；Ubuntu 或 CentOS 也可使用下方脚本 |
| CPU / 内存     | `>= 4 核 8 GB` | 高并发或大规模实验时适当增加                                                                                                                                               |
| 磁盘可用空间   | `>= 50 GiB`    | 默认指标缓冲约需 40 GiB，另留运行余量                                                                                                                                      |
| 网络端口       | 默认 `8000`    | 只需开放 SwanLab 的访问端口                                                                                                                                                |

## 2. 安装

:::warning

`docker-v2/` 是模板目录，请勿在其中执行 `docker compose up -d`。

:::

```bash
git clone https://github.com/SwanHubX/self-hosted.git
cd self-hosted
```

::: info 在 Ubuntu 或 CentOS 上安装 Docker

如果尚未安装 Docker，请在 `self-hosted/` 目录执行：

```bash
bash scripts/install-docker.sh
```

安装后重新登录系统，使 Docker 用户组生效，再执行 `docker info` 确认 Docker 可正常运行。继续安装前，请回到刚才克隆的 `self-hosted/` 仓库根目录。

:::

macOS 或 Windows 请安装并启动 Docker Desktop。

环境就绪后安装 SwanLab：

```bash
cd docker-v2
./install.sh
```

按提示完成安装。PostgreSQL、Redis、ClickHouse 和 MinIO 均在本机运行，默认运行目录是 `./swanlab`。安装后如需调整配置，请修改运行目录中的 `.env`。

如果已准备好配置文件，可用 `./install.sh /opt/swanlab -e /secure/swanlab.env -s` 跳过交互提示。

### 2.1 安装后检查与访问

```bash
./check.sh
```

省略路径时，脚本会依次检查仓库中存在的 `docker-v2/swanlab` 和 `docker/swanlab`。如果只想检查某个部署，请指定运行目录，例如 `./check.sh /opt/swanlab`。

1. 打开 `http://<SERVER_IP>:<PORT>`，默认地址为 `http://localhost:8000`。
2. 首次访问使用许可证（License）激活主账号。个人使用可在 [SwanLab 官网](https://swanlab.cn) 的「设置」-「账户与许可证」申请。

![激活主账号](https://swanlab-docs-1301372061.cos.ap-beijing.myqcloud.com/assets/zh/guide_cloud/self_host/docker-deploy/create-account.png)

![申请 License](https://swanlab-docs-1301372061.cos.ap-beijing.myqcloud.com/assets/zh/guide_cloud/self_host/docker-deploy/apply-license.png)

![填写激活信息](https://swanlab-docs-1301372061.cos.ap-beijing.myqcloud.com/assets/zh/guide_cloud/self_host/docker-deploy/quick-start.png)

3. 在训练环境中登录 SwanLab 并开始记录实验：

```bash
swanlab login --host <IP地址>
```

无法联网的服务器，按 [纯离线环境部署](./offline-deployment.md) 加载镜像后安装。

## 3. 升级与回滚

从 3.7.0 起，已有部署统一用 `docker-v2/upgrade.sh` 升级。升级会中断服务，请提前安排维护时间，单独备份数据库和对象存储。升级和回滚都需要在交互终端中手动确认，非交互环境只能用 `--check` 做预检。

省略运行目录时，脚本会在仓库的 `docker-v2/swanlab`、`swanlab` 和 `docker/swanlab` 中查找部署，优先选择唯一的 docker-v2 部署，找不到再查旧版。如果同一类型有多个匹配，或使用了自定义目录，请明确指定路径，例如 `./upgrade.sh /opt/swanlab --check`。

```bash
# 在 self-hosted 仓库根目录更新部署脚本和 Docker 配置文件
git pull
cd docker-v2

# 升级前检查
./upgrade.sh --check

# 升级
./upgrade.sh

# 指定要升级到的 SwanLab 版本（配置文件仍按当前仓库生成）
./upgrade.sh ./swanlab --version <版本号>

# 回滚到指定配置备份
./upgrade.sh ./swanlab --rollback ./swanlab/backups/pre-upgrade-<时间戳>/
```

升级会覆盖运行目录中的 `docker-compose.yaml`。如需自定义服务或镜像，请将配置写入同一目录下的 `docker-compose.override.yaml`，同架构升级会保留该文件。

若启动或健康检查失败，脚本会尝试一次恢复原服务。即使恢复成功，本次操作仍返回失败，且不会撤销已执行的数据库变更。若恢复失败，请按终端提示查看日志并使用备份配置启动服务。

配置备份不含数据快照，回滚只恢复配置和镜像版本，保留当前实验、指标和文件，不会找回已删除的数据，也无法撤销数据库迁移。

### 旧版 Docker 升级与回滚

跨架构迁移和回滚均不支持 Compose 覆盖文件（如 `docker-compose.override.yaml`）。切换前请先另行备份并移出运行目录，确认基础配置可用，切换完成后再按目标架构重新配置。

对 3.7.0 之前的旧版部署执行 `./upgrade.sh` 时：

- 目标版本低于 3.7.0（例如 `./upgrade.sh ./swanlab --version 3.6.4`）会保留旧架构（Fluent Bit）。
- 目标版本为 3.7.0 及以上时，脚本会在你确认后原地迁移到 docker-v2，保留原运行目录、数据路径和已有数据，并将旧配置备份到 `backups/pre-migrate-<时间戳>`。
- 已使用 docker-v2 的部署不能通过 `--version` 直接运行 3.7.0 之前的镜像；如需回到旧版，请使用同一运行目录下的原始迁移备份执行回滚：

```bash
./upgrade.sh ./swanlab --rollback ./swanlab/backups/pre-migrate-<时间戳>
```

旧版回滚会恢复旧版业务和网关配置，PostgreSQL、Redis、ClickHouse 和 MinIO 继续使用当前版本和数据。回滚前请暂停实验上报，脚本会等待缓冲中的指标写入 ClickHouse，无法确认写入完成时会中止回滚。回滚后访问端口可能变化，旧版可能无法显示新版创建的部分图表和指标，相关分组也可能无法加载。

### 已外接数据服务的 docker-v2 部署

当前版本不再适配外接数据服务，PostgreSQL、Redis、ClickHouse 和 MinIO 均运行在本机。对曾配置外接数据服务的部署执行 `./upgrade.sh` 时，脚本会提示升级后将不再连接现有的外接数据服务并切换为本地数据服务；原有外接数据不会被删除，升级前的连接配置保存在 `backups/pre-upgrade-<时间戳>/.env` 中。升级完成后，可将原有数据重新导入本地数据服务。

## 4. 调整 Vector 实例数

需要查看或调整指标缓冲（Vector）实例数时，在 `self-hosted/docker-v2/` 目录执行 `./configure.sh`（请勿使用 `docker compose --scale`）：

```bash
# 查看当前 Vector 实例数（只读）
./configure.sh --status

# 指定运行目录并将 Vector 调整为 2 个实例
./configure.sh ./swanlab --vector 2

# 进入交互式调整
./configure.sh
```

省略运行目录时，脚本会在 `docker-v2/swanlab`、`swanlab` 和 `docker/swanlab` 中查找唯一的 docker-v2 部署；存在多个部署或使用自定义目录时，请明确指定路径，例如 `./configure.sh /opt/swanlab --vector 2`。

调整实例数前，脚本会自动备份 `.env`。每个 Vector 实例独占独立缓冲目录，默认约需 40 GiB 空间，扩容前请确认磁盘余量；缩容前脚本会先暂停指标写入并等待缓冲数据发送完成。
