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
