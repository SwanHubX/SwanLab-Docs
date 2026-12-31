# API文档

## Develop

- [开放接口](./py-api.md)
- [环境变量](./environment-variable.md)

## REST API

- [REST API 概述](./rest/index.md): 接口总览、Base URL 与认证方式
- [OAuth2 授权](./rest/index.md#oauth2-授权): 用 Access Token 获取当前用户信息与 API Key（仅公有云）
- [私有化后台管理](./rest/index.md#私有化后台管理): 用户、组织、项目协作与 SSO 绑定（仅私有化商业版）

## 命令行

- [swanlab ping](./cli-swanlab-ping.md): 连通性与环境诊断
- [swanlab api](./cli-swanlab-api.md): 通过命令行操作云端工作空间/项目/实验/用户资源
- [swanlab watch](./cli-swanlab-watch.md): 启动离线实验看板
- [swanlab login](./cli-swanlab-login.md): 登录SwanLab
- [swanlab logout](./cli-swanlab-logout.md): 登出SwanLab
- [swanlab verify](./cli-swanlab-verify.md): 验证登录状态
- [swanlab convert](./cli-swanlab-convert.md): 将其他产品的日志转换为SwanLab项目
- [swanlab sync](./cli-swanlab-sync.md): 将本地日志同步到SwanLab云端/私有化部署端
- [swanlab local](./cli-swanlab-local.md): 将SwanLab设置为本地模式
- [swanlab online](./cli-swanlab-online.md): 将SwanLab设置为云端模式
- [swanlab offline](./cli-swanlab-offline.md): 将SwanLab设置为离线模式
- [swanlab disabled](./cli-swanlab-disabled.md): 将SwanLab设置为禁用模式

## Python SDK

- [init](./py-init.md)
- [log](./py-log.md)
- [async_log](./py-async-log.md)
- [define_metric](./py-define_metric.md)
- [watch](./py-watch.md)
- [Settings](./py-settings.md)
- [Image](./py-Image.md)
- [Audio](./py-Audio.md)
- [Text](./py-Text.md)
- [Video](./py-video.md)
- [ECharts](./py-echarts.md)
- [Html](./py-html.md)
- [Object3D](./py-object3d.md)
- [Molecule](./py-molecule.md)
- [Histogram](./py-Histogram.md)
- [pr_curve](./py-pr_curve.md)
- [roc_curve](./py-roc_curve.md)
- [confusion_matrix](./py-confusion_matrix.md)
- [run](./py-run.md)
- [login](./py-login.md)
- [save](./py-save.md)
- [integration](./py-integration.md)
- [converter](./py-converter.md)
- [sync_wandb](./py-sync-wandb.md)
- [sync_tensorboard](./py-sync-tensorboard.md)
- [sync_mlflow](./py-sync-mlflow.md)
- [merge_callbacks](./py-merge-callback.md)
- [register_callbacks](./py-register-callback.md)
- [其他](./py-other.md)
