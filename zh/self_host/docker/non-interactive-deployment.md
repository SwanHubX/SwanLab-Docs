# 非交互终端部署

适用于 CI、管道和批量脚本。以下命令在 `self-hosted/docker-v2/` 目录执行。

安装命令使用 `-s` 跳过确认，升级命令使用 `-y` 跳过确认；不要依赖终端类型自动跳过提示。

## 安装

准备环境文件：

```bash
cp .env.example /secure/swanlab.env
chmod 600 /secure/swanlab.env
# 按环境修改文件
```

本机服务的密码可以留空，安装时自动生成。使用外部 PostgreSQL、Redis、ClickHouse 或对象存储时，先填写对应连接信息、账号和桶名；脚本不会连接外部服务验证凭据或桶是否可用。

安装：

```bash
./install.sh /opt/swanlab -e /secure/swanlab.env -s
```

离线安装先加载与当前 SwanLab 版本一致的镜像，再追加 `-o`：

```bash
./install.sh /opt/swanlab -e /secure/swanlab.env -s -o
```

## 升级与回滚

```bash
./upgrade.sh /opt/swanlab --check
./upgrade.sh /opt/swanlab -y

# 指定镜像版本
./upgrade.sh /opt/swanlab --version <版本号> -y

# 离线升级
./upgrade.sh /opt/swanlab -o -y

# 回滚
./upgrade.sh /opt/swanlab --rollback /opt/swanlab/backups/pre-upgrade-<时间戳>/ -y
```

升级前备份数据库。升级失败不会自动回滚，请根据脚本输出继续修复或执行回滚。回滚只恢复配置和镜像，不会撤销数据库迁移或恢复数据；回滚前请确认数据库兼容升级前的镜像，必要时先恢复数据库备份。

## 状态检查

```bash
./check.sh /opt/swanlab
./configure.sh /opt/swanlab --status
```

`configure.sh` 修改数据服务或指标缓冲实例数时需要交互终端。自动化部署时，请先在环境文件中写好外部服务配置。
