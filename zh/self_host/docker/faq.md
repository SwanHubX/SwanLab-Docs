# 常见问题

## 如何修改端口？

SwanLab 默认使用 `8000` 端口。

### 安装前修改

执行 `./install.sh` 时，在询问访问端口的位置输入需要的端口，例如 `80`。

### 安装后修改

打开 `./swanlab/.env`，把 `EXPOSE_PORT=8000` 改成需要的端口，例如 `EXPOSE_PORT=80`，然后在运行目录应用配置：

```bash
cd ./swanlab
docker compose up -d
```

如果部署在公网，还需要在防火墙或安全组中放行新端口。

## 上传媒体文件报错怎么办

SwanLab Docker 部署内置 MinIO 对象存储，上传请求通过 SwanLab 的访问端口由网关转发，不需要额外开放 `9000` 端口。

如果上传媒体文件时出现报错，请先在 `self-hosted/docker-v2/` 目录执行 `./check.sh` 检查容器健康状态（重点关注 MinIO 与网关容器），并确认客户端能够正常访问 SwanLab 的访问端口。

## 旧版 Docker 如何升级和回滚？ {#legacy-upgrade-rollback}

以下命令均在 `self-hosted/docker-v2/` 中执行。请将示例中的 `./swanlab` 替换为旧部署的实际运行目录。

跨架构迁移和回滚均不支持 Compose 覆盖文件（如 `docker-compose.override.yaml`）。切换前请先另行备份并移出运行目录，确认基础配置可用，切换完成后再按目标架构重新配置。

对 3.7.0 之前的旧版部署执行 `./upgrade.sh` 时：

- 目标版本低于 3.7.0（例如 `./upgrade.sh ./swanlab --version 3.6.4`）会保留旧架构（Fluent Bit）。
- 目标版本为 3.7.0 及以上时，脚本会在你确认后原地迁移到 docker-v2，保留原运行目录、数据路径和已有数据，并将旧配置备份到 `backups/pre-migrate-<时间戳>`。
- 已使用 docker-v2 的部署不能通过 `--version` 直接运行 3.7.0 之前的镜像；如需回到旧版，请使用同一运行目录下的原始迁移备份执行回滚：

```bash
./upgrade.sh ./swanlab --rollback ./swanlab/backups/pre-migrate-<时间戳>
```

旧版回滚会恢复旧版业务和网关配置，PostgreSQL、Redis、ClickHouse 和 MinIO 继续使用当前版本和数据。回滚前请暂停实验上报，脚本会等待缓冲中的指标写入 ClickHouse，无法确认写入完成时会中止回滚。回滚后访问端口可能变化，旧版可能无法显示新版创建的部分图表和指标，相关分组也可能无法加载。

## 已外接数据服务的 docker-v2 部署升级或回滚时会怎样？ {#external-data-services}

如果当前 docker-v2 部署使用外接数据服务，升级或回滚都会切换到本地数据服务。外接数据不会被删除，也不会自动导入。此后升级和回滚继续使用本地数据服务，即使选用切换前的备份也不会重新连接外接服务。原连接配置保存在运行目录的 `backups/pre-upgrade-<时间戳>/.env` 或 `backups/pre-rollback-<时间戳>/.env` 中。
