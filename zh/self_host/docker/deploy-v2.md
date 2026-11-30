# Docker-v2 版本私有化部署指引（推荐） <img src="/docker.svg" class="deploy-logo" alt="Docker" /> <VersionBadge version="v3.6.4" />

`Docker-v2` 是 SwanLab Docker 私有化部署的新版 Docker Compose 方案，支持的特性包括：

- 业务服务多副本（server / auth / house / next / cloud），由网关统一分发
- Vector 高性能指标转发队列
- 数据层（PostgreSQL / Redis / ClickHouse / 对线存储）支持本地部署或外接云数据库 RDS 实例

旧版单实例方案见 [使用 Docker 进行部署](./deploy.md)，两套方案并存，已有部署不受影响。

![SwanLab Docker](https://swanlab-docs-1301372061.cos.ap-beijing.myqcloud.com/assets/zh/guide_cloud/self_host/docker-deploy/swanlab-docker.jpg)

## 1. 环境要求

| 项目           | 要求           | 说明                                                                                                                                                                                                            |
| -------------- | -------------- | --------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| Docker Engine  | `>= 20.10`     | 可通过 [`scripts/install-docker.sh`](https://github.com/SwanHubX/self-hosted/blob/main/scripts/install-docker.sh) 安装                                                                                          |
| Docker Compose | `>= 2.24`      | 必需。docker-v2 使用 `include` 与 `depends_on.required`，低版本无法解析；可通过 [`scripts/install-docker-compose.sh`](https://github.com/SwanHubX/self-hosted/blob/main/scripts/install-docker-compose.sh) 升级 |
| CPU / 内存     | `>= 4 核 8 GB` | 最低建议配置；高并发或大规模实验时建议提高                                                                                                                                                                      |
| 磁盘可用空间   | `>= 50 GiB`    | 默认 1 个 Vector 实例约占 40 GiB 缓冲，每增加 1 个实例增加 40 GiB                                                                                                                                               |
| 网络端口       | 默认 `8000`    | 只暴露网关端口；本机 MinIO 的 S3 请求由网关按路径转发，无需单独开放 `9000`                                                                                                                                      |

> 使用外部对象存储时，请按外部服务的实际地址与端口开放网络。

## 2. 安装

:::warning
`docker-v2/` 是模板目录，请勿直接在此执行 `docker compose up -d`。请通过 `install.sh` 生成运行目录（默认 `./swanlab`）。
:::

```bash
git clone https://github.com/SwanHubX/self-hosted.git
cd self-hosted/docker-v2

# 交互式安装：按提示配置数据目录、端口以及数据层是否使用外部实例
./install.sh
```

| 参数            | 默认值      | 说明                                                                                     |
| --------------- | ----------- | ---------------------------------------------------------------------------------------- |
| `[运行目录]`    | `./swanlab` | 第一个位置参数，存放生成的 `.env`、`docker-compose.yaml` 与 `docker-compose.vector.yaml` |
| `-d <路径>`     | `./data`    | 数据持久化目录（相对运行目录或绝对路径）                                                 |
| `-p <端口>`     | `8000`      | 网关暴露端口                                                                             |
| `-s`            | 关闭        | 跳过交互，数据服务全部本机部署                                                           |
| `-o, --offline` | 关闭        | 离线模式：跳过 `pull`，仅校验本地镜像                                                    |

安装脚本会完成环境检查、生成数据层随机密码、写入 `.env`、拉取镜像、启动服务与健康检查。数据库结构迁移由一次性服务 `server-migrate` 在业务副本启动前执行。

> 无法联网的服务器请参考 [纯离线环境部署](./offline-deployment.md)。

### 2.1 访问与检查

- 浏览器访问 `http://<服务器IP>:<端口>`（默认 `http://localhost:8000`）。
- 首次访问需要激活主账号，流程见 [激活主账号](./deploy.md#_3-激活主账号)。
- 检查运行目录：

```bash
./check.sh ./swanlab
```

`check.sh` 为只读检查，退出码 `0` 表示正常，`1` 表示存在故障，`2` 表示目录不存在或未安装。

## 3. 运行目录与镜像清单

安装后，所有运行文件都在运行目录（默认 `./swanlab`），模板目录只用于安装、升级与迁移：

```text
swanlab/
├── .env                          # 环境配置与密钥（权限 600）
├── docker-compose.yaml           # 主配置文件（升级自动覆盖，请勿直接修改）
├── docker-compose.vector.yaml    # Vector 实例定义（根据 VECTOR_REPLICAS 生成，请勿直接修改）
├── docker-compose.override.yaml  # [可选] 自定义覆盖配置（升级与回滚自动保留）
├── config/                       # Traefik 与 Vector 配置
├── backups/                      # 升级、迁移与配置变更备份
└── data/                         # postgres / redis / clickhouse / minio / vector-1..vector-N
```

> 自定义服务或镜像请写入 `docker-compose.override.yaml`；`upgrade.sh` 只覆盖模板生成的文件。

### 3.1 应用服务镜像

应用镜像 tag 由运行目录 `.env` 中的 `SWANLAB_VERSION` 控制，升级时由 `upgrade.sh` 同步。

| 组件           | 镜像地址                                                   | 说明                 |
| -------------- | ---------------------------------------------------------- | -------------------- |
| swanlab-server | `repo.swanlab.cn/self-hosted/swanlab-server:<APP_VERSION>` | 后端核心服务         |
| swanlab-auth   | `repo.swanlab.cn/self-hosted/swanlab-auth:<APP_VERSION>`   | 认证与鉴权服务       |
| swanlab-house  | `repo.swanlab.cn/self-hosted/swanlab-house:<APP_VERSION>`  | 后端实验指标分析服务 |
| swanlab-cloud  | `repo.swanlab.cn/self-hosted/swanlab-cloud:<APP_VERSION>`  | 前端实验图表渲染组件 |
| swanlab-next   | `repo.swanlab.cn/self-hosted/swanlab-next:<APP_VERSION>`   | 前端界面             |

### 3.2 基础设施镜像

| 组件       | 镜像地址                                                               | 说明                                             |
| ---------- | ---------------------------------------------------------------------- | ------------------------------------------------ |
| Traefik    | `repo.swanlab.cn/public/traefik:3.6`                                   | 反向代理 / 网关入口                              |
| Identify   | `repo.swanlab.cn/public/swanlab-helper/identify:v2.1`                  | 网关鉴权辅助镜像                                 |
| Vector     | `repo.swanlab.cn/public/vector:0.61.0-debian`                          | 指标缓冲与转发                                   |
| PostgreSQL | `repo.swanlab.cn/self-hosted/postgres:16.1`                            | PostgreSQL关系型数据库（用户、项目、实验元数据） |
| Redis      | `repo.swanlab.cn/self-hosted/redis-stack:7.4.0-v8`                     | 缓存与会话存储                                   |
| ClickHouse | `repo.swanlab.cn/self-hosted/clickhouse-server:24.3`                   | 实验指标与日志数据库                             |
| MinIO      | `repo.swanlab.cn/self-hosted/minio/minio:RELEASE.2025-09-07T16-13-09Z` | S3 兼容对象存储（实验媒体资源与导出日志文件）    |
| MinIO MC   | `repo.swanlab.cn/self-hosted/minio/mc:RELEASE.2025-08-13T08-35-41Z`    | MinIO 客户端工具（用于初始化存储桶等）           |

> 使用 `configure.sh` 连接某一项外部数据服务后，对应的本机容器不会启动，可忽略该镜像。

## 4. 环境变量与数据层配置

### 4.1 常用环境变量

运行目录下的 `.env` 保存主要配置。修改业务副本数、端口等配置后执行 `docker compose up -d` 生效；`VECTOR_REPLICAS` 是例外，需要先重新生成（见下文 Vector 实例扩缩容）。调整 `DATA_PATH` 前请先迁移数据目录。

| 变量                 | 默认值   | 说明                                                      |
| -------------------- | -------- | --------------------------------------------------------- |
| `SWANLAB_VERSION`    | 当前版本 | 业务镜像版本号                                            |
| `EXPOSE_PORT`        | `8000`   | 网关暴露端口                                              |
| `DATA_PATH`          | `./data` | 数据目录（相对运行目录或绝对路径）                        |
| `PUBLIC_HOST`        | 空       | 对外访问域名，如 `https://swanlab.example.com`            |
| `SERVER_REPLICAS`    | `2`      | `swanlab-server` 副本数                                   |
| `AUTH_REPLICAS`      | `2`      | `swanlab-auth` 副本数                                     |
| `HOUSE_REPLICAS`     | `2`      | `swanlab-house` 副本数                                    |
| `NEXT_REPLICAS`      | `2`      | `swanlab-next` 副本数                                     |
| `CLOUD_REPLICAS`     | `1`      | `swanlab-cloud` 副本数                                    |
| `VECTOR_REPLICAS`    | `1`      | Vector 实例数；修改后需通过 `configure.sh` 重新生成       |
| `DOCKER_SOCKET_PATH` | 自动探测 | Docker Socket 路径，兼容标准 Docker / Rootless / OrbStack |

### 4.2 切换本机 / 外部数据层

PostgreSQL、Redis、ClickHouse、MinIO 支持本机容器与外部实例的任意组合。

```bash
./configure.sh ./swanlab --status   # 只读查看当前部署方式
./configure.sh ./swanlab            # 交互式切换（自动备份 .env 并按需重建受影响容器）
./configure.sh ./swanlab --vector 2 # 只调整 Vector 实例数
```

交互约定：

- 每项先选 `1=本机容器` / `2=外部实例`，直接回车保持当前设置，可只切换其中几项。
- 提示中的 `[值]` 是 `.env` 中的当前值，回车即保持。
- 连接外部 S3 时，会依次询问 endpoint、公开/私有桶名、AccessKey/SecretKey、region、公开访问域名、SSL、端口和 path-style（MinIO 兼容存储需要选 `y`）。
- 切换只改写 `.env` 并重建受影响容器；已切到外部的本机数据容器会被停止并删除（数据目录保留，可随时切换回本地）。
- `COMPOSE_PROFILES` 由脚本自动维护，无需手工增删。

连接外部服务时需要填写的变量：

| 服务       | 变量                                                                                                                                            |
| ---------- | ----------------------------------------------------------------------------------------------------------------------------------------------- |
| PostgreSQL | `DATABASE_URL`；`DATABASE_URL_REPLICA`（只读副本，可选）                                                                                        |
| Redis      | `REDIS_URL`                                                                                                                                     |
| ClickHouse | `CLICKHOUSE_HOST`、`CLICKHOUSE_HTTP_PORT`、`CLICKHOUSE_TCP_PORT`、`CLICKHOUSE_DATABASE`、`CLICKHOUSE_USER`、`CLICKHOUSE_PASSWORD`               |
| S3         | `SS_STORAGE_TYPE=remote`；`S3_PUBLIC_*` / `S3_PRIVATE_*`（ENDPOINT、REGION、BUCKET、DOMAIN、ACCESS_KEY、SECRET_KEY、PORT、USE_SSL、PATH_STYLE） |

:::warning
`configure.sh` 只调整数据层连接与 Vector 实例数，**不迁移数据**。切换到外部实例前，请先准备好外部库表与 S3 存储桶（桶名可自定义，需提前创建）。
:::

## 5. 扩缩容

### 5.1 业务服务副本

修改 `.env` 中对应的 `*_REPLICAS` 后，在运行目录执行：

```bash
cd ./swanlab
docker compose up -d
```

`server` / `auth` / `house` / `next` 通过网关分发，可随时增减副本。`server → house`、`next → cloud` 通过 Docker 内置 DNS 直接连接，不经过网关的健康检查。

### 5.2 Vector 实例扩缩容

每个 Vector 实例独占一个缓冲目录，**禁止使用 `docker compose --scale`**。实例数由 `.env` 的 `VECTOR_REPLICAS` 决定，但容器定义需要先重新生成，请通过 `configure.sh` 调整：

```bash
./configure.sh ./swanlab --vector 2   # 扩容到 2 个实例
./configure.sh ./swanlab              # 交互式调整（可同时修改数据层）
./configure.sh ./swanlab --status     # 只读查看当前实例数
```

- 扩容：新实例带独立缓冲目录启动，网关会自动把它加入负载均衡。
- 缩容：脚本先暂停 House，等待 Vector 发送完缓冲的指标，再删除多余实例；`data/vector-N` 目录保留，不会丢指标。
- 每个实例约占 40 GiB 缓冲（4 × 10 GiB），调整前请确认数据分区余量。
- 只改 `.env` 后执行 `docker compose up -d` 不会生效，必须通过 `configure.sh` 重新生成。

## 6. 升级与回滚

升级会短暂中断服务，请在维护窗口执行，并提前通知使用中的用户。

```bash
# 1. 升级前只读检查（版本、磁盘、配置、生成结果与容器状态）
./upgrade.sh ./swanlab --check

# 2. 执行升级：备份配置 → 等待 Vector 发送完缓冲指标 → 拉取镜像 → 数据库迁移 → 启动与健康检查
./upgrade.sh ./swanlab
./upgrade.sh ./swanlab -o              # 离线模式，仅校验本地镜像
./upgrade.sh ./swanlab --version 3.6.4 # 指定目标版本

# 3. 手动回滚（恢复备份中的 compose / .env / config 与镜像版本，不改动数据库）
./upgrade.sh ./swanlab --rollback ./swanlab/backups/pre-upgrade-<时间戳>/
```

- 升级会自动备份到 `swanlab/backups/pre-upgrade-<时间戳>/`，并沿用升级前的 `VECTOR_REPLICAS`。旧版 `.env` 缺少该变量时，脚本按当前实例数补齐。
- 升级失败时不会自动回滚：脚本会保留备份并退出，是否回滚由你决定。
- 回滚只恢复配置与镜像版本，不改动数据库；数据库结构兼容旧版本，回滚后的旧版本仍可正常运行。
- `docker-compose.override.yaml` 在升级与回滚中自动保留；自定义服务请写在这里。

## 7. 从旧版 Docker 部署迁移

将旧版 `docker/`（fluent-bit 架构）迁移到 docker-v2：

```bash
# 在原目录直接迁移
./migrate.sh <旧运行目录>

# 迁移到新目录：完成后拷贝数据，旧目录原样保留
./migrate.sh <旧运行目录> --to <新运行目录>
```

- **前提**：旧版容器实例运行健康；请传入旧版安装生成的运行目录（一般包含 `.env`、`docker-compose.yaml`、`data/`），而不是仓库中的 `docker/` 模板目录。
- **迁移范围**：仅支持「旧版全本机部署 → docker-v2 全本机部署」。旧版数据层已经连接外部实例时不支持自动迁移；如需连接外部实例，请先完成迁移，再用 `configure.sh` 切换。
- 迁移过程会等待指标写完、下线旧容器、生成新配置并启动健康检查；数据目录不会被移动，旧的 compose 与 `.env` 文件会保留在备份中，可直接回退到旧版部署。迁移时，已有的 ClickHouse 系统日志表会设置为只保留 7 天。
- 稳定运行后，可清理不再使用的旧版数据卷：

```bash
docker volume rm swanlab-house fluent-bit
```

## 8. 日常运维

- 查看容器状态：`cd ./swanlab && docker compose ps`
- 查看服务日志：`docker compose logs -f <service>`
- 运行状态检查：在 `docker-v2/` 目录执行 `./check.sh ./swanlab`
- 内置 ClickHouse 默认关闭 `system` 下的 `*_log` 表（仅保留 `crash_log`，数据保留 7 天），避免日志长期增长占满磁盘。升级或迁移时，已有的系统日志表也会设置为只保留 7 天，由后台自动清理；使用外部 ClickHouse 时需在其实例上自行配置。
