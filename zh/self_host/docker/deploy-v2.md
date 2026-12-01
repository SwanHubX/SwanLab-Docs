# SwanLab Docker-v2 版本私有化部署指引（推荐） <img src="/docker.svg" class="deploy-logo" alt="Docker" /> <VersionBadge version="v3.6.4" />

`Docker-v2` 是 SwanLab 的 Docker Compose 私有化部署方案，相比[旧版单实例方案](./deploy.md)，支持以下特性：

- **应用服务多副本**：SwanLab 应用服务容器支持多副本运行，请求由内置网关统一分发做负载均衡
- **高性能指标缓冲队列**：实验指标先写入 Vector 高性能指标缓冲队列，再写入 ClickHouse，指标上报更平稳
- **数据层可替换**：PostgreSQL / Redis / ClickHouse / 对象存储支持本机部署，也可接入外部 RDS 云数据库服务

![SwanLab Docker](https://swanlab-docs-1301372061.cos.ap-beijing.myqcloud.com/assets/zh/guide_cloud/self_host/docker-deploy/swanlab-docker.jpg)

## 1. 环境要求

| 项目           | 要求           | 说明                                                                                                                                                                                                                   |
| -------------- | -------------- | ---------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| Docker Engine  | `>= 20.10`     | 可通过 [`scripts/install-docker.sh`](https://github.com/SwanHubX/self-hosted/blob/main/scripts/install-docker.sh) 安装                                                                                                 |
| Docker Compose | `>= 2.24`      | 必需。`docker-v2` 使用 `include` 与 `depends_on.required` 语法，低版本无法解析；可通过 [`scripts/install-docker-compose.sh`](https://github.com/SwanHubX/self-hosted/blob/main/scripts/install-docker-compose.sh) 升级 |
| CPU / 内存     | `>= 4 核 8 GB` | 最低建议配置；高并发或大规模实验时建议提高                                                                                                                                                                             |
| 磁盘可用空间   | `>= 50 GiB`    | 默认 1 个 Vector 实例约占 40 GiB 缓冲空间，每增加 1 个实例增加 40 GiB                                                                                                                                                  |
| 网络端口       | 默认 `8000`    | 仅需开放网关端口；本机 MinIO 的 S3 请求由网关按路径转发，无需单独开放 `9000`                                                                                                                                           |

> 使用外部对象存储时，请按外部服务的实际地址与端口开放网络。

## 2. 安装

:::warning

`docker-v2/` 为模板目录，请勿直接在其下执行 `docker compose up -d`。运行文件由 `install.sh` 生成至运行目录（默认 `./swanlab`）。

:::

本文中 `<PATH_TO_SWANLAB>` 表示运行目录，默认为 `./swanlab`。

```bash
git clone https://github.com/SwanHubX/self-hosted.git
cd self-hosted/docker-v2
./install.sh
```

按提示确认数据目录与端口，并为每项数据服务选择「本机容器」或「外部已有实例」；全部回车表示数据服务均使用本机容器。

| 参数              | 默认值      | 说明                                                                          |
| ----------------- | ----------- | ----------------------------------------------------------------------------- |
| `[运行目录]`      | `./swanlab` | 第一个位置参数，存放 `.env`、`docker-compose.yaml` 等运行文件的目录           |
| `-d <PATH>`       | `./data`    | 数据目录，可填相对运行目录的路径或绝对路径                                    |
| `-p <PORT>`       | `8000`      | 对外暴露的网关端口                                                            |
| `-s`              | 关闭        | 跳过全部交互，数据服务均使用本机容器（需外部实例请安装后执行 `configure.sh`） |
| `-o`、`--offline` | 关闭        | 离线模式：跳过镜像拉取，仅校验本地镜像是否齐备                                |

脚本依次完成：环境检查、生成数据层随机密码、写入 `.env`、拉取镜像、启动服务、健康检查。数据库表结构由一次性容器 `server-migrate` 在业务服务启动前完成。

> 无法联网的服务器，请先在联网机器通过 `scripts/pull-images.sh --v2 --save` 打包镜像，再参考 [纯离线环境部署](./offline-deployment.md)。各组件镜像清单见该页的[镜像清单](./offline-deployment.md#_2-镜像清单)。

### 2.1 安装后检查与访问

- 浏览器访问 `http://<SERVER_IP>:<PORT>`（默认 `http://localhost:8000`）。首次访问需激活主账号，流程见 [激活主账号](./deploy.md#_3-激活主账号)。
- 如需确认安装结果，可执行只读巡检：

```bash
./check.sh ./swanlab
```

### 2.2 运行目录结构

安装完成后，运行文件均位于运行目录，模板目录仅用于安装、升级与迁移：

```text
swanlab/
├── .env                          # 环境配置与密钥（权限 600）
├── docker-compose.yaml           # 主配置文件（升级自动覆盖，请勿直接修改）
├── docker-compose.vector.yaml    # Vector 实例定义（按 VECTOR_REPLICAS 生成，请勿直接修改）
├── docker-compose.override.yaml  # [可选] 自定义覆盖配置（升级与回滚自动保留）
├── config/                       # Traefik 与 Vector 配置
├── backups/                      # 升级、迁移与配置变更备份
└── data/                         # postgres / redis / clickhouse / minio / vector-1..vector-N
```

> 自定义服务或镜像请写入 `docker-compose.override.yaml`；`upgrade.sh` 仅覆盖模板生成的文件。

### 2.3 常用环境变量

主要配置保存在运行目录的 `.env`。修改业务副本数、端口等变量后，在运行目录执行 `docker compose up -d` 生效；`VECTOR_REPLICAS` 为特例，需通过 `configure.sh` 重新生成（见 [6.3](#_6-3-调整-vector-实例数)）。调整 `DATA_PATH` 前请先迁移数据目录。

| 变量                 | 默认值   | 说明                                                                |
| -------------------- | -------- | ------------------------------------------------------------------- |
| `SWANLAB_VERSION`    | 当前版本 | 业务镜像版本号，升级时自动同步                                      |
| `EXPOSE_PORT`        | `8000`   | 网关暴露端口                                                        |
| `DATA_PATH`          | `./data` | 数据目录，可填相对运行目录的路径或绝对路径                          |
| `PUBLIC_HOST`        | 空       | 对外访问域名，如 `https://swanlab.example.com`                      |
| `SERVER_REPLICAS`    | `2`      | `swanlab-server` 副本数                                             |
| `AUTH_REPLICAS`      | `2`      | `swanlab-auth` 副本数                                               |
| `HOUSE_REPLICAS`     | `2`      | `swanlab-house` 副本数                                              |
| `NEXT_REPLICAS`      | `2`      | `swanlab-next` 副本数                                               |
| `CLOUD_REPLICAS`     | `1`      | `swanlab-cloud` 副本数                                              |
| `VECTOR_REPLICAS`    | `1`      | Vector 实例数；修改后需通过 `configure.sh` 重新生成，仅改此处不生效 |
| `DOCKER_SOCKET_PATH` | 自动探测 | Docker Socket 路径，兼容标准 Docker / Rootless / OrbStack           |

## 3. 升级与回滚

正在运行中的服务使用 `upgrade.sh` 升级；旧版单实例部署请先完成 [4. 从旧版 Docker 部署迁移](#_4-从旧版-docker-部署迁移)。

升级会短暂中断服务，建议在维护窗口执行，并提前通知正在使用的用户。

```bash
# 升级到最新版本
./upgrade.sh <PATH_TO_SWANLAB>

# 升级前的健康检查，只读
./upgrade.sh <PATH_TO_SWANLAB> --check

# 回滚至指定备份
./upgrade.sh <PATH_TO_SWANLAB> --rollback <BACKUP_DIR>
```

| 参数                      | 默认值       | 说明                                                                            |
| ------------------------- | ------------ | ------------------------------------------------------------------------------- |
| `[运行目录]`              | `./swanlab`  | 已安装的运行目录                                                                |
| `（不加选项）`            | —            | 执行升级：备份配置 → 等待指标发送完成 → 拉取镜像 → 数据库迁移 → 启动 → 健康检查 |
| `--check`                 | 关闭         | 只读检查：版本、磁盘、配置、生成结果与容器状态，不做任何变更                    |
| `--version <X.Y.Z>`       | 模板当前版本 | 指定目标版本                                                                    |
| `-o`、`--offline`         | 关闭         | 离线模式：跳过镜像拉取，仅校验本地镜像                                          |
| `-y`、`--yes`             | 关闭         | 跳过交互确认                                                                    |
| `--rollback <BACKUP_DIR>` | —            | 回滚至指定备份；仅恢复配置与镜像版本，不改动数据库                              |

- 升级前自动备份至 `<PATH_TO_SWANLAB>/backups/pre-upgrade-<TIMESTAMP>/`，并沿用升级前的 `VECTOR_REPLICAS`；旧 `.env` 缺少该变量时，脚本按当前实例数补齐。
- 升级失败不会自动回滚：脚本保留备份后退出，是否回滚由用户决定。
- 回滚仅恢复配置与镜像版本，不改动数据库；表结构前向兼容，回滚后的旧版本仍可正常运行。
- `docker-compose.override.yaml` 在升级与回滚中均会保留。
- `--check` 与 `--rollback` 不可同时使用。

## 4. 从旧版 Docker 部署迁移

`migrate.sh` 用于将旧版 Docker 单实例部署（fluent-bit 架构）迁移至 Docker-v2：

```bash
# 推荐：迁移至新目录，旧目录原样保留
./migrate.sh <PATH_TO_OLD_SWANLAB> --to <PATH_TO_SWANLAB>

# 原地迁移
./migrate.sh <PATH_TO_OLD_SWANLAB>
```

| 参数                     | 默认值   | 说明                                                                                           |
| ------------------------ | -------- | ---------------------------------------------------------------------------------------------- |
| `<PATH_TO_OLD_SWANLAB>`  | 必填     | 旧版部署的运行目录（含 `.env`、`docker-compose.yaml`、`data/`），非仓库中的 `docker/` 模板目录 |
| `--to <PATH_TO_SWANLAB>` | 原地迁移 | 迁移至新目录，旧目录原样保留；新目录需不存在或为空，且本机需安装 `rsync`                       |
| `-o`、`--offline`        | 关闭     | 离线模式：跳过镜像拉取，仅校验本地镜像                                                         |
| `-y`、`--yes`            | 关闭     | 免交互确认；非交互环境必须显式指定                                                             |
| `-h`、`--help`           | —        | 显示帮助                                                                                       |

:::warning

- **迁移会中断服务**：从下线旧部署到新部署健康检查通过期间，服务不可用（分钟级）。
- **旧版部署需完整运行**：postgres / redis / clickhouse / minio / fluent-bit / house / server 七个容器均在运行时才允许迁移，建议先执行 `docker compose ps` 确认。
- **仅支持「旧版全本机部署 → Docker-v2 全本机部署」**。旧版数据层已使用外部实例的，需手工迁移；迁移后如需切换外部实例，见 [5. 基础服务配置](#_5-基础服务配置)。
- 建议通过 `--to` 迁移至新目录，确认稳定运行后再清理旧目录，便于回退。回滚方式：在新目录执行 `docker compose down`，再回旧目录执行 `docker compose up -d`。
- 稳定运行后可清理旧版数据卷（其中残留缓冲将被丢弃）：`docker volume rm swanlab-house fluent-bit`。

:::

## 5. 基础服务配置

PostgreSQL、Redis、ClickHouse 与对象存储均支持本机容器与外部实例的任意组合。安装时未选择、或后续需要更换数据层连接，均通过 `configure.sh` 完成。

```bash
./configure.sh <PATH_TO_SWANLAB> --status    # 只读查看当前形态
./configure.sh <PATH_TO_SWANLAB>             # 交互式切换
./configure.sh <PATH_TO_SWANLAB> --vector 2  # 仅调整 Vector 实例数
```

| 参数           | 默认值      | 说明                                                                |
| -------------- | ----------- | ------------------------------------------------------------------- |
| `[运行目录]`   | `./swanlab` | 已安装的运行目录                                                    |
| `--status`     | 关闭        | 只读查看数据层形态与 Vector 实例数，可在非交互环境（脚本 / CI）使用 |
| `--vector <N>` | 当前值      | 仅调整 Vector 实例数（N ≥ 1），跳过其他交互                         |
| `（不加选项）` | —           | 交互式：先确认是否重配数据层，再输入 Vector 实例数                  |

交互流程说明：

- 每项先选择 `1=本机容器` / `2=外部实例`，直接回车保持当前设置，可只切换其中若干项。
- 提示中的 `[值]` 为 `.env` 当前值，回车即保持。
- 接入外部 S3 时，依次询问 endpoint、公开/私有桶名、AccessKey/SecretKey、region、公开访问域名、SSL、端口与 path-style（MinIO 兼容存储选择 `y`）。
- 脚本仅改写 `.env` 并重建受影响的容器；已切换至外部的本机数据容器会被停止并删除（数据目录保留，可随时切回本机）。
- `COMPOSE_PROFILES` 由脚本自动维护，无需手工增删。

接入外部服务时需要填写的变量：

| 服务       | 变量                                                                                                                                            |
| ---------- | ----------------------------------------------------------------------------------------------------------------------------------------------- |
| PostgreSQL | `DATABASE_URL`；`DATABASE_URL_REPLICA`（只读副本，可选）                                                                                        |
| Redis      | `REDIS_URL`                                                                                                                                     |
| ClickHouse | `CLICKHOUSE_HOST`、`CLICKHOUSE_HTTP_PORT`、`CLICKHOUSE_TCP_PORT`、`CLICKHOUSE_DATABASE`、`CLICKHOUSE_USER`、`CLICKHOUSE_PASSWORD`               |
| S3         | `SS_STORAGE_TYPE=remote`；`S3_PUBLIC_*` / `S3_PRIVATE_*`（ENDPOINT、REGION、BUCKET、DOMAIN、ACCESS_KEY、SECRET_KEY、PORT、USE_SSL、PATH_STYLE） |

:::warning

`configure.sh` 仅调整连接指向，**不迁移数据**。切换至外部实例前，请先准备外部库表与对象存储桶（桶名可自定义，需提前创建）。

:::

## 6. 日常巡检与运维

### 6.1 巡检与日志

```bash
# 只读巡检
./check.sh <PATH_TO_SWANLAB>

# 查看容器状态
cd <PATH_TO_SWANLAB> && docker compose ps

# 查看指定服务日志（服务名见 docker compose ps 输出）
cd <PATH_TO_SWANLAB> && docker compose logs -f swanlab-server
```

| 参数         | 默认值      | 说明                         |
| ------------ | ----------- | ---------------------------- |
| `[运行目录]` | `./swanlab` | 已安装的运行目录（只读检查） |

退出码：`0` 表示正常（可能包含告警），`1` 表示存在故障，`2` 表示运行目录不存在。

### 6.2 调整业务服务副本数

修改运行目录 `.env` 中对应的 `*_REPLICAS`，随后在运行目录执行 `docker compose up -d`。server / auth / house / next 的请求由网关分发，可随时扩缩副本数。

### 6.3 调整 Vector 实例数

Vector 每个实例独占一个缓冲目录，**禁止使用 `docker compose --scale`**。实例数由 `.env` 的 `VECTOR_REPLICAS` 决定，且容器定义需重新生成，请通过 `configure.sh` 调整：

```bash
./configure.sh <PATH_TO_SWANLAB> --vector 2   # 扩容至 2 个实例
```

- **扩容**：新实例以独立缓冲目录启动，网关自动将其纳入分发。
- **缩容**：脚本先暂停 House，等待 Vector 将缓冲的指标发送完成，再删除多余实例；`data/vector-N` 目录保留。
- 每个实例约占 40 GiB 缓冲（4 × 10 GiB），调整前请确认数据分区余量。
- 仅修改 `.env` 后执行 `docker compose up -d` 不会生效。
