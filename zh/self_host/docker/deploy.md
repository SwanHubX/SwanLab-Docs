# 旧版 Docker 部署升级指南

从 3.7.0 起，`docker/` 目录不再提供安装和升级脚本。首次安装请参阅 [Docker 私有化部署指南](./deploy-v2.md)。

## 升级版本

如果你之前用 `docker/` 部署了 SwanLab，请先备份数据库和对象存储，安排好维护时间。升级期间服务会中断。

在交互终端中进入 `self-hosted` 仓库根目录。以下示例使用旧版默认运行目录，若安装时自定义了路径，请将 `../docker/swanlab` 换成实际路径。

```bash
git pull
cd docker-v2
./upgrade.sh ../docker/swanlab --check
./upgrade.sh ../docker/swanlab
```

确认预检结果和运行目录无误后，按提示确认迁移。脚本会在原目录中升级，保留已有数据和数据路径。详见[升级与回滚](./deploy-v2.md#_3-升级与回滚)。
