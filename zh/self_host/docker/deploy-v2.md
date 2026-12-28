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

::: info 在 Ubuntu x86_64 上安装 Docker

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

按提示完成安装。默认运行目录是 `./swanlab`。安装后如需调整配置，请修改运行目录中的 `.env`。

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

如果你使用的是 3.7.0 之前的旧版 Docker 部署，请参阅[旧版升级指南](./deploy.md)。升级时，脚本会在你确认后原地迁移，保留原运行目录、数据路径和已有数据，并备份旧 Compose 文件、记录迁移信息。

升级会覆盖运行目录中的 `docker-compose.yaml`。如需自定义服务或镜像，请将配置写入同一目录下的 `docker-compose.override.yaml`。

升级失败后，脚本不会自动回滚。请按提示修复或回滚，必要时手动恢复已停止的服务。配置备份不含数据快照，回滚只能恢复配置和镜像版本，无法撤销数据库迁移或恢复数据。

## 4. 更换数据服务

安装后需要更换 PostgreSQL、Redis、ClickHouse 或对象存储时，在 `self-hosted/docker-v2/` 目录执行：

```bash
./configure.sh
```

脚本会在上述三个目录中查找唯一的 docker-v2 部署。也可以直接指定运行目录，例如 `./configure.sh /opt/swanlab`。

无需先手动修改 `.env`。按提示填写要切换的服务、外部连接地址、账号密码、对象存储信息和指标缓冲实例数。脚本会将配置写入运行目录中的 `.env`，再询问是否立即应用。

切换前，请准备好目标数据库、账号、权限，以及对象存储中的公开桶和私有桶。`configure.sh` 不会迁移已有数据，需要保留数据时请先自行迁移。切回本机时，如果本地数据目录仍保留原数据，服务会读取这些数据；否则会以空库启动，外部实例中新增的数据不会复制回来。
