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

使用 SwanLab 内置的对象存储时，上传请求通过 SwanLab 的访问端口处理，不需要额外开放 `9000` 端口。

使用外部对象存储时，如果出现下面的错误：

```bash
swanlab: Upload error: An error occurred (InvalidAccessKeyId) when calling the PutObject operation: The Access Key Id you provided does not exist in our records.
```

请检查 `./swanlab/.env` 中的外部存储配置：

- Access Key 和 Secret Key 是否正确。
- 服务地址和对外访问地址是否正确。
- 公开桶和私有桶的名称是否存在。
- 服务器能否访问外部存储的地址和端口。
