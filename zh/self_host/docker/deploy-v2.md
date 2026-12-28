# SwanLab Docker 私有化部署指南 <img src="/docker.svg" class="deploy-logo" alt="Docker" /> <VersionBadge version="v3.7.0" />

![SwanLab Docker 部署架构](https://swanlab-docs-1301372061.cos.ap-beijing.myqcloud.com/assets/zh/guide_cloud/self_host/docker-deploy/swanlab-docker.jpg)

## 1. 环境要求

| 项目           | 要求           | 说明                                                                                                                                                                       |
| -------------- | -------------- | -------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| Docker Engine  | `>= 20.10`     | 先按 [Docker 安装文档](https://docs.docker.com/engine/install/) 安装 Docker Engine，或安装并启动 Docker Desktop                                                            |
| Docker Compose | `>= 5.0`       | 必需；Docker Desktop 通常已包含。Linux 缺少或版本过低时，按 [Docker Compose 安装文档](https://docs.docker.com/compose/install/linux/) 安装；Ubuntu x86_64 也可使用下方脚本 |
| CPU / 内存     | `>= 4 核 8 GB` | 高并发或大规模实验时适当增加                                                                                                                                               |
| 磁盘可用空间   | `>= 50 GiB`    | 默认指标缓冲约需 40 GiB，另留运行余量                                                                                                                                      |
| 网络端口       | 默认 `8000`    | 只需开放 SwanLab 的访问端口；使用外部对象存储时，按实际地址和端口开放网络                                                                                                  |

## 2. 安装

:::warning

`docker-v2/` 是模板目录，请勿在其中执行 `docker compose up -d`。

:::

```bash
git clone https://github.com/SwanHubX/self-hosted.git
cd self-hosted
```

如果使用 Ubuntu x86_64 且尚未安装环境，在 `self-hosted/` 目录执行：

```bash
bash scripts/install-docker.sh
```

安装后重新登录系统，使 Docker 用户组生效，再执行 `docker info` 确认 Docker 可正常运行。macOS 或 Windows 请安装并启动 Docker Desktop。

环境就绪后安装 SwanLab：

```bash
cd docker-v2
./install.sh
```

按提示完成安装。

默认运行目录为 `./swanlab`，安装后的配置文件是 `./swanlab/.env`，后续请修改这一份。

::: info

如需在 CI、管道或其他非交互终端中部署或升级，参见 [非交互终端部署](./non-interactive-deployment.md)。

:::

### 2.1 安装后检查与访问

```bash
./check.sh ./swanlab
```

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

从 3.7.0 起，新部署和已有 Docker 部署都使用本目录的脚本。首次安装执行 `install.sh`，已有部署执行 `upgrade.sh <运行目录>`。对于 3.7.0 之前通过旧版 `docker/` 部署的实例，升级脚本会识别旧版 Compose 并在确认后原地迁移，保留原运行目录、数据路径和现有数据。该迁移需要交互终端和人工确认，不能在非交互环境中跳过确认；请先阅读迁移提示并安排维护窗口。

```bash
# 在 self-hosted 仓库根目录更新部署脚本和 Docker 配置文件
git pull
cd docker-v2

# 升级前检查
./upgrade.sh ./swanlab --check

# 升级
./upgrade.sh ./swanlab

# 指定要升级到的 SwanLab 版本（配置文件仍按当前仓库生成）
./upgrade.sh ./swanlab --version <版本号>

# 回滚到指定配置备份
./upgrade.sh ./swanlab --rollback ./swanlab/backups/pre-upgrade-<时间戳>/
```

升级会短暂中断服务。升级前请单独备份数据库；配置备份不包含数据库快照。升级失败不会自动回滚，已停止的服务可能需要手动恢复；请根据脚本输出继续修复或执行回滚。回滚只恢复配置和镜像版本，不会撤销数据库迁移或恢复数据库数据。旧版迁移会在原运行目录备份旧 Compose 文件并记录迁移元数据。

如需自定义服务或镜像，请写入 `./swanlab/docker-compose.override.yaml`；不要修改主配置文件 `./swanlab/docker-compose.yaml`，升级会覆盖它。

## 4. 更换数据服务

安装后需要更换 PostgreSQL、Redis、ClickHouse 或对象存储时，在 `self-hosted/docker-v2/` 目录执行：

```bash
./configure.sh ./swanlab
```

无需先手动修改 `.env`。脚本会按提示询问要切换的服务、外部连接地址、账号密码、对象存储信息和指标缓冲实例数，并自动写入 `./swanlab/.env`，最后确认是否立即应用。

切换前准备目标数据库、账号、权限，以及对象存储中的公开桶和私有桶。`configure.sh` 不会迁移已有数据，需要保留数据时请先自行迁移。切回本机时，如果本地数据目录仍保留原数据，服务会读取这些数据；否则会以空库启动，外部实例中新增的数据不会复制回来。
