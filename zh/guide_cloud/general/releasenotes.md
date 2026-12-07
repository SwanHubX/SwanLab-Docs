# 🔄 发布说明 <VersionBadge version="v3.7.0" />

<ReleaseTabs />

SwanLab 的版本更新分为两条线：

- **发布说明**：对应 SwanLab 应用版本（如 `v3.7.0`），面向所有用户，介绍新功能与体验改进
- **SDK 更新日志**：对应 Python SDK 版本（如 `v0.10.6`），记录 API 与行为变更

## v3.7.0 · 2026.12.02

> APP v3.7.0 · 兼容 SDK `v0.7.6` ~ `v0.10.6`

### 🖥️ 训练页面布局焕新

训练页面调整为「表格」「图表」「详情」三个标签页，可按需切换，查看实验数据、训练曲线和实验详情不必再来回跳转。在「表格」中勾选实验后，仪表盘会同步高亮对应曲线，方便快速定位关注的训练结果。

<!-- TODO: 补充训练页面三标签演示（COS 视频/截图）-->

相关文档：[多视图看板](../experiment_track/multi-view.md)

### 🗂️ 按指标目录添加图表

新增「浏览指标」入口，支持按指标目录逐层查找图表并直接添加到仪表盘，减少在大量指标中反复搜索，让图表查找和添加更顺手。

<!-- TODO: 补充按指标目录添加图表演示（COS 视频/截图）-->

### 🔧 其他优化

- 新增 [SwanLab Skill](https://github.com/SwanHubX/SwanLab-Skill) 入口，可一键复制安装命令或提示词，让 AI Agent 自动记录实验、查询并分析实验结果
- 优化图表单向拖动缩放：横向拖动时 Y 轴自适应，纵向拖动时 X 轴自适应

<details>
<summary>私有化部署说明</summary>

- 部署版本：Chart `0.8.1`，APP `v3.7.0`
- 数据库 schema 变更拆分为独立的 pre-upgrade hook job，job 成功后再触发 Pod 滚动更新
- PostgreSQL Series 表新增查询索引
- Kubernetes 升级步骤见 [更新与回滚](../../self_host/kubernetes/upgrade.md)，Docker 部署见 [Docker-v2 部署](../../self_host/docker/deploy-v2.md)

</details>
