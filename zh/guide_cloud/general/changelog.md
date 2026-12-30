# 🔌 SDK 更新日志

SDK 的 API 与行为变更；应用功能更新与版本兼容性见 [发行说明](./release-notes/index.md)。

::: tip 更新指南
升级到最新版：`pip install -U swanlab`  
Github: https://github.com/SwanHubX/SwanLab

:::

## v0.10.7 - 2026.12.09

**🔧 修复**

- 修复本地日志文件多线程并发写入导致校验失败的问题
- 修复请求无法复用连接池、每次新建 TCP/TLS 连接的问题

## v0.10.6 - 2026.11.18

**🚀 新增**

- `swanlab.Video` 现已支持 GIF、MP4、WebM、OGG 四种视频格式，新增 `fps`、`format` 参数，**注意需搭配新版看板**使用，参考 [swanlab.Video](../../api/py-video.md)

## v0.10.5 - 2026.11.10

**🚀 新增**

- 新增 `swanlab.Histogram` 权重直方图图表类型，可用于记录模型权重、梯度、激活值等，可参考 [记录直方图](../experiment_track/log-histogram.md)

## v0.10.4 - 2026.11.04

**⚡️ 优化**

- 新增 `on_online_error` 配置项：online 模式下云端不可用时默认降级为 offline 继续本地记录日志，避免云端不可用时无法，参考 [云端不可用时的降级策略](../../api/py-settings.md#云端不可用时的降级策略)

**🔧 修复**

- 修复登录握手将网络错误误报为 API Key 错误的问题

## v0.10.3 - 2026.10.27

**🚀 新增**

- `swanlab sync` 支持按 **step** 或**时间范围** 区间同步数据：`--start-step` / `--end-step` / `--start-time` / `--end-time`，Python API 同步支持，参考 [指定范围同步](../../api/cli-swanlab-sync.md#指定范围同步)

**⚡️ 优化**

- 优化了数据传输层的重试与失败保护机制
- 优化终端日志大批量输出的处理性能

**🔧 修复**

- 修复 `init` 阶段仅依赖 `SWANLAB_PROJ_NAME` 环境变量设置的项目名不生效的问题
- 修复终端日志单次写入大量文本时部分内容可能丢失的问题

## v0.10.2 - 2026.10.09

**🚀 新增**

- 新增 `skip_store` 配置项：开启后跳过本地日志文件落盘，所有实验指标直接上传云端，参考设置: [跳过本地日志持久化](../../api/py-settings.md#跳过本地日志持久化)

**🔧修复**

- 修复 `sync_wandb()` 不兼容新版 `wandb` sdk 的问题

## v0.10.1 - 2026.09.22

**🚀 新增**

- `OpenAPI/CLI` 实验指标查询时支持自定义 X 轴参数

**🔧修复**

- 修复在 FUSE 等网络文件系统下，可写探针可能触发的IO异常的问题
- 修复 `offline` 模式下通过 `swanlab sync` 无法在前端图表看到实验指标的问题

## v0.10.0 - 2026.09.01

**🚀 新增**

- 新增 `swanlab.define_metric()` API，支持在log前定义指标的图表行为：自定义 X 轴、图表分组等，参考 [swanlab.define_metric()](../../api/py-define_metric.md)
- 新增「指标表达式」功能，支持指标间计算和可视化
<img src="https://swanlab-docs-1301372061.cos.ap-beijing.myqcloud.com/assets/images/20260901152505738.png"/>

**🔧修复**

- 修复仅有写入权限的用户在项目已存在时初始化报错 403 的问题：现在会先查询项目，仅在项目不存在时才创建

**⚠️ 弃用提醒**

- 部分历史兼容 API 现已添加 `DeprecatedWarning` 弃用警告。
- ⚠️ 旧接口当前仍保持兼容，不会直接报错，但后续版本会逐步移除。请尽快切换至新版 API，API 映射对照表如下：

| 弃用 API                                               | 新版 API                             |
| ------------------------------------------------------ | ------------------------------------ |
| `swanlab.roc_curve()`                                  | `swanlab.echarts.roc_curve()`        |
| `swanlab.pr_curve()`                                   | `swanlab.echarts.pr_curve()`         |
| `swanlab.confusion_matrix()`                           | `swanlab.echarts.confusion_matrix()` |
| `swanlab.register_callbacks()`                         | `swanlab.merge_callbacks()`          |
| OpenAPI `experiment.column()` / `experiment.columns()` | `experiment.series()`                |

## v0.9.8 - 2026.08.26

- 更新了一部分提示文案

## v0.9.7 - 2026.08.21

**🔧修复**

- 修复通过 shell 脚本（如 `eval`、命令替换、`/etc/environment`）注入环境变量时，字面引号残留导致解析异常的问题：现在 SDK 会自动剥离环境变量首尾的成对引号（如 `SWANLAB_API_KEY='"abc123"'` 会被正确解析为 `abc123`）
- 修复 `OpenAPI` / `swanlab api` CLI 在服务端返回空值（null）数据时解析异常的问题

## v0.9.6 - 2026.08.20

**🔧修复**

- 修复部分 linux 发行依赖兼容性问题，当前最低兼容版本 `glibc ≥ 2.17`
- 修复 online 模式下，`swanlab.finish()` 后重新 `swanlab.init()` 认证失效的问题，现在 `swanlab.finish()` 方法会重置 client

## v0.9.5 - 2026.08.19

**⚡️ 优化**

- 优化了 SwanLab 进程的内存占用：大规模长程训练任务下，内存占用最高可下降 **~↓99.7%~~**

**💥 破坏性更新**

- 📢 新一代后端架构更新中，部分 **指标查询相关接口** 将进行升级
- ⚠️ 使用 `OpenAPI` / `SwanLab CLI` / `SwanLab-Skill` / `resume`（断点续训）的用户，强烈建议升级到此版本

::: tip 版本迁移说明
本次更新不影响现有版本的正常使用，我们会为大家预留更新窗口期，请大家合理规划版本迁移。
:::

## v0.9.4 - 2026.08.08

**🔧修复**

- 修复登录流程凭据不匹配的问题：更换 host 但未提供新 `api_key` 时，不再错误复用旧凭据，避免用旧 key 登录新 host 导致认证失败

## v0.9.3 - 2026.08.07

**🚀 新增**

- 支持昇腾 `Ascend 950 NPU` 的检测与监控
- 实验标签（tags）默认约束调整：单条 tag 长度上限放宽至 512 字符，tag 数量上限调整为 30 条

**🔧修复**

- `import swanlab` 不再在导入期加载配置：非法环境变量、损坏的 `swanlab.yaml` 或不可用路径不再阻断包导入，配置改为 `init()` / `login()` / `Api()` 等入口首次使用时加载校验
- 修复 `merge_settings` 仅传入 `api_host` 时 `web_host` 未重新推导的问题

## v0.9.2 - 2026.07.29

**🔧修复**

- 修复终端日志上传异常被静默吞掉、导致传输层重试机制失效的问题

## v0.9.1 - 2026.07.24

**🔧修复**

- 修复非主线程环境（如 Ray actor）中 `Run` 初始化崩溃的问题
- 修复显式传入 `timeout=None` 时默认 HTTP 超时未生效的问题
- 修复高频磁盘 I/O 影响数据上传效率的问题

## v0.9.0 - 2026.07.16

**🚀 新增功能**

- 📊 **多视图 View** 功能已全量上线，支持更灵活的自定义图表配置

**💡 更新方式**

<img src="https://swanlab-docs-1301372061.cos.ap-beijing.myqcloud.com/assets/images/20260720174505317.png"/>

- 打开需要升级的 `项目/Project`，点击**右上角**的 **「升级至新版看板」**，即可完成看板升级
- ⚠️ 注意：
  - 升级耗时与项目下的实验数量和图表数量有关，请耐心等待
  - 正在进行中的实验无法升级
  - <span style="color:red">**升级后无法回退到旧版看板**，请务必确认！</span>

**💥 破坏性更新**

- 😈 多视图功能需搭配 `v0.9.0+` 版本的 SDK 使用：
  - 升级为新版看板后，需将 SDK 更新至 `v0.9.0+`，才能新建实验、续传实验并上报指标
  - 未升级新版看板的项目，仍可使用 `v0.9.0` 之前的 SDK 正常上报指标、创建实验；但 `v0.9.0+` 的 SDK 无法向旧版看板的项目上报指标或创建实验

## v0.8.3 - 2026.06.16

**🚀新增功能**

- 🔥 新增 HTML 图表，支持嵌入LLM Vibe Coding 生成页面，参考 [swanlab.Html()](../../api/py-html.md)
- 🧭 Kubenetes 部署 Prometheus + Grafana 方案 上线，参考 [监控与日志配置指南](../../self_host/kubernetes/monitor-logging.md)

## v0.8.0 - 2026.06.05

**🚀 新增功能与优化**

- ⚡️ 重构了 SwanLab SDK，对训练速度影响降低 **~↓95.4%**，日志空间占用降低 **~↓65.1%**
- 🪓 新增 `swanlab ping` 检查网络连通性与运行环境信息
- 🪓 新增 `swanlab.async_log()` 异步打点
- 🪓 新增`swanlab login --local`命令，优化多人训练场景下的体验
- 🪓 新增 OpenAPI CLI 支持，可以通过 `swanlab api` 的 CLI 方式直接读取实验日志
- 🦄 优化错误场景下的报错体验，提供更详细的错误信息
- 🔨 SwanLab 官方 Skill 已上线，详见: [swanlab-skill](https://github.com/SwanHubX/SwanLab-Skill)，可通过以下方式安装:

:::code-group

```bash [npm]
npx skills add SwanHubX/SwanLab-Skill -y -g
```

```bash [bun]
bunx skills add SwanHubX/SwanLab-Skill -y -g
```

:::

**🔧修复**

- 🐞 修复了在某些情况下实验启动时间过长的问题
- 🐞 修复了离线sync场景下实验颜色重复的问题

**💥 破坏性更新**

- 😈 **v0.8.0 不再兼容历史版本的 `backup.swanlab` 日志格式，历史日志需使用对应历史版本读取或处理!!**
- 😈 部分 OpenAPI 的使用方式发生调整，请做好过渡替换
- 😈 移除了部分已废弃的历史框架集成

## v0.7.12 - 2026.03.19

**🚀新增功能与优化**

- 🦜 **实验复制**功能已上线，提高多个项目下进行基线实验对比的体验
- 🪓 **并行模式**上线，现在多个分布式进程可以同时上传指标到一个实验下了
- 🪓 **写入速率升级**，现在SwanLab支持更高的SDK指标写入速率
- 🦄 **resume id**已支持自定义字符
- 🪓 **SDK支持指定实验颜色**

**🔧修复**

- 修复了添加标签时卡顿的Bug
- 修复了一系列其他问题

## v0.7.8 - 2026.02.06

**🚀新增功能与优化**

- ⚡️ LightningBoard（闪电看板）现已上线，专为大模型预训练等超大图表数量级场景打造
- 🔧 新版开放接口`swanlab.Api`，支持通过API获取SwanLab数据，[文档](../../api/py-api.md)
- 📊 新增图表嵌入链接，现在可以把你的图表嵌入到在线文档当中（如Notion、飞书云文档等）
- 📊 新增图表置于分组首位功能
- 📊 Charts Table支持CSV下载
- 🌸 项目分享按钮移动到顶部Header区域

**🔧修复**

- 修复了下载图表PNG时，横轴显示不完全问题
- 修复了图标放大状态下，配置图表面板，点击「应用」按钮卡顿的问题
- 修复了一系列其他问题

## v0.7.6 - 2026.01.06

**🚀新增功能**

- 硬件监控新增与AMD ROCm的适配
- 硬件监控新增与天数智芯的适配
- SDK优化了与平台的连接性能，提升了稳定性

## v0.7.4 - 2025.12.14

发布 SwanLab Kubernetes版本，部署方式见[此文档](../../self_host/kubernetes/deploy.md)

![alt](https://swanlab-docs-1301372061.cos.ap-beijing.myqcloud.com/assets/zh/guide_cloud/self_host/kubernetes/logo.png)

**🚀新增功能**

- 适配SwanLab Kubernetes版本
- 概览表格视图-支持通过表头设置列的隐藏、显示、Pin、升序、降序

## v0.7.3 - 2025.12.11

**🚀新增功能**

- 新增折线图详细信息展示，鼠标悬浮在折线图上时，单击Shift将开启详细模式，支持显示当前log点的时间
- 图表分组支持MIN/MAX区域范围显示
- 新增与NVIDIA-NeMo RL框架的集成，[文档](../integration/integration-nvidia-nemo-rl.md)
- 新增与Telegram通知插件的集成，[文档](../../plugin/notification-telegram.md)

**🤔优化**

- 修复了SDK的网络连接质量问题
- 优化了图表加载性能

## v0.7.2 - 2025.11.17

**🚀新增功能**

- 图表全局设置增加「X轴数据源」
- 图表全局设置增加「悬停模式」，支持设置鼠标Hover某一折线图时，其他图表的悬停模式
- 环境变量新增`SWANLAB_WEBHOOK_VALUE`

**🤔优化**

- 修复了一系列问题

## v0.7.0 - 2025.11.06

**🚀新增功能**

- **实验分组**上线，支持对大批量实验进行分组管理
- 工作区页面升级，支持快捷在多个组织下切换
- `swanlab.init`上线`group`与`job_type`参数

**🤔优化**

- 大幅优化了折线图的渲染性能，折线图交互更丝滑

**🔧修复**

- 修复了一系列已知问题

## v0.6.12 - 2025.10.18

**🚀新增功能**

- 新增Bark通知插件，支持在训练完成/发生错误时，第一时间发送iOS信息通知，[文档](../../plugin/notification-bark.md)
- 优化应用性能

## v0.6.11 - 2025.10.15

**🚀新增功能**

- 全新项目UI界面，表格视图支持全局筛选、排序等能力
- 折线图配置新增 **X轴数据源** 配置功能
- 实验状态新增 **ctrl-c**，标识用户手动中断的实验
- 新增`swanlab local`、`swanlab online`、`swanlab offline`、`swanlab disabled`命令，支持在命令行中快速设置SwanLab模式，[文档](../../api/cli-swanlab-offline.md)

## v0.6.9 - 2025.09.09

**🚀新增功能**

- 项目支持添加协作者功能，[文档](../experiment_track/add-collaborator.md)
- 组织管理页面大升级，提供更强大的权限控制与项目管理能力
- 新增环境变量`SWANLAB_DESCRIPTION`、`SWANLAB_TAGS`、`SWANLAB_DISABLE_GIT`

**🤔优化**

- 更强大的图表渲染性能与低侵入式加载动画，让研究者更聚焦于实验分析本身
- 修复了开放API的一些兼容性问题

**🔌集成**

- 新增与Apple [MLX LM](https://github.com/ml-explore/mlx-lm)框架的集成，[文档](../integration/integration-mlx-lm.md)
- 新增与SGLang [SpecForge](https://github.com/sgl-project/SpecForge)框架的集成

## v0.6.8 - 2025.07.29

**🚀新增功能**

- 侧边栏支持**实验筛选、排序**
- 表格视图上线**列控制面板**，能够方便地实现列的隐藏与显示
- **多API Key管理**上线，让你的数据更安全
- [swanlab sync](../experiment_track/sync-logfile.md) 提高了对日志文件完整性的兼容，适配训练崩溃等场景
- 新图表类型-[PR曲线](../../api/py-pr_curve.md)、[ROC曲线](../../api/py-roc_curve.md)、[混淆矩阵](../../api/py-confusion_matrix.md)上线
- 开放接口新增**获取实验指标**接口

**🤔优化**

- 增加 日语、俄语 语言支持
- 实验卡片中的配置表格支持一键折叠/展开
- 修复了一些问题

## v0.6.7 - 2025.07.17

**🚀新增功能**

- 更强大的折线图配置，支持灵活配置线型、颜色、粗细、网格和图例位置
- 支持`swanlab.Video`数据类型，支持记录与可视化GIF格式文件
- 全局图表仪表盘支持配置Y轴与最大显示实验数
- 更强大的文本图表，适配大语言模型训练场景

**🤔优化**

- 最大实验名提升到250个字符
- 修复了一些问题

## v0.6.5 - 2025.07.05

**🚀新增功能**

- 支持**resume断点续训**
- 支持小折线图局部放大
- 支持配置单个折线图平滑

**⚙️优化**

- 大幅改进了图像图表放大后的交互效果

**🔌集成**

- 🤗集成[accelerate](https://github.com/huggingface/accelerate)框架，[文档](../integration/integration-huggingface-accelerate.md)增强分布式训练中的实验记录体验；
- 集成[ROLL](https://github.com/alibaba/ROLL)框架，[文档](../integration/integration-roll.md)增强分布式训练中的实验记录体验；
- 集成[Ray](https://github.com/ray-project/ray)框架，[文档](../integration/integration-ray.md)增强分布式训练中的实验记录体验；

**🔌插件**

- 新增`LogdirFileWriter`插件，支持将文件写入到日志文件夹

**生态**

- 阿里云计算巢服务上架：[指引](../../self_host/alibabacloud-computenest.md)

## v0.6.4 - 2025.06.18

**🚀新增功能**

- 新增与[AREAL](https://github.com/inclusionAI/AReaL)框架的集成，[PR](https://github.com/inclusionAI/AReaL/pull/98)
- 支持鼠标Hover到侧边栏实验时，高亮相应曲线
- 支持跨组对比折线图
- 启用渐进式图表渲染，提高页面加载速度
- 支持设置实验名裁剪规则

**⚙️修复**

- 修复了`local`模式下，日志文件无法正确`sync`和`watch`的问题

## v0.6.3 - 2025.06.12

**🚀新增功能**

- 新增`swnalab.echarts.table`，支持创建表格图表
- 昇腾/沐曦/海光/寒武纪/昆仑芯 硬件监控 增加显存（MB）记录
- `swanlab sync`支持一次多日志上传
- 工作区增加`公开/私有`筛选
- 表格视图增加`最新/最大/最小值`切换模块

## v0.6.2 - 2025.06.09

**🚀新增功能**

- 新增`swanlab sync`命令，支持将本地日志同步到SwanLab云端/私有化部署端
- 支持在本地存储完整的实验日志文件

## v0.6.1 - 2025.06.05

**🚀新增功能**

- 鼠标放到表头，可以显示缩略的名称了
- 表格视图增加「展开子表」功能
- 硬件监控支持海光DCU
- 硬件监控支持获取昇腾NPU的功耗信息

**🤔优化**

- 优化了HuggigngFace accelerate框架的集成
- 默认不再打印重复step log warning

## v0.6.0 - 2025.06.01

**🚀新增功能**

- 支持 **图表自由拖拽**
- 支持ECharts自定义图表，增加包括柱状图、饼状图、直方图在内的20+图表类型
- 硬件监控已支持 **沐曦** 显卡
- 集成 [PaddleNLP](https://github.com/PaddlePaddle/PaddleNLP) 框架

## v0.5.9 - 2025.05.25

**🚀新增功能**

- 📒 日志记录支持了标准错误流，EvalScope / PyTorch Lightning等这些框架的日志记录体验大幅提升
- 💻 硬件监控已支持 **摩尔线程** 显卡
- 🔐 新增运行命令记录的安全防护功能，API Key将被自动隐藏
- ⚙️ 设置新增「默认空间」和「默认可见性」配置，可以指定你的项目默认创建在哪个组织下啦！

## v0.5.8 - 2025.05.13

**🚀新增功能**

- 新增**实验Tag**功能
- 新增折线图 **Log Scale** 功能
- 新增 **实验分组拖拽** 功能
- 新增实验卡片中**配置**与**指标**表格下载功能
- 新增[开放接口](../../api/py-api.md)，支持通过API获取SwanLab数据
- 大幅优化了指标传输性能，提升上千指标的传输速度
- 集成`paddlenlp`框架

**🤔优化**

- 优化了个人主页的一系列交互

**生态**

- 腾讯云云应用上架：[指引](../../self_host/tencentcloud-app.md)

## v0.5.6 - 2025.04.23

**🚀新增功能**

- 折线图支持**图表配置**功能，本次更新支持配置图表的X、Y轴范围；主标题；X、Y轴标题
- 图表搜索支持**正则表达式**
- SwanLab私有化部署版，已支持离线激活验证
- 支持**昆仑芯XPU**的环境记录与硬件监控
- 适配对使用`uv`环境下的pip环境记录
- 环境记录支持记录**Linux发行版**（如Ubuntu、CentOS、Kylin等）

**🤔优化**

- 修复了侧边栏一键隐藏实验的一些问题

## v0.5.5 - 2025.04.07

**🚀新增功能**

- 新增`swanlab.Molecule`数据类型，支持生物化学分子可视化，为AlphaFold等AI4Science训练任务提供更好的训练体验
- 实验表格，现在支持记忆你的排序、筛选、列拖拽了！
- 支持了寒武纪MLU的温度和功率指标记录
- 新增SWANLAB_PROJ、SWANLAB_WORKSPACE、SWANLAB_EXP_NAME三个环境变量
- 环境中支持显示寒武纪MLU Logo

**🌍生态**

- 大模型评估框架[EvalScope](https://github.com/modelscope/evalscope) 已集成SwanLab！：https://github.com/modelscope/evalscope/pull/453

**🤔优化**

- 优化了网页加载性能

## v0.5.4 - 2025.03.31

**🚀新增功能**

- 新增`swanlab.Settings`方法，支持更精细化的实验行为控制，进一步增强开放性
- 支持了寒武纪MLU的硬件记录和资源监控
- 昇腾NPU的硬件记录支持记录CANN版本
- 英伟达GPU的硬件记录支持记录GPU架构和cuda核心数
- 英伟达GPU的硬件监控支持记录“GPU 访问内存所花费的时间百分比”
- 「个人主页」支持显示你所在的「组织」
- 「概览」页支持编辑"项目描述"文本

**🤔优化**

- 修复了sync_wandb的一些问题
- 修复了Obejct3D类的一些问题
- 优化「常规」设置样式
- 大幅优化了打开项目的性能

**🔌插件**

- 官方插件增加Slack通知、Discord通知，进一步打通海外生态

## v0.5.3 - 2025.03.20

![swanlab x huggingface](https://swanlab-docs-1301372061.cos.ap-beijing.myqcloud.com/assets/zh/guide_cloud/general/changelog/hf.png)

**🚀新增功能**

- SwanLab已正式加入 **🤗HuggingFace生态**！Transformers 4.50.0版本开始 正式将SwanLab集成为实验跟踪工具，在TrainingArguments中加入`report_to="swanlab"`即可开始跟踪训练。
- 新增了`swanlab.Object3D`，支持记录三维点云，[文档](../../api/py-object3d.md)
- 硬件监控支持了 GPU显存（MB）、磁盘利用率、网络上下行 的记录

**优化**

- 修复了一些问题

## v0.5.0 - 2025.03.12

![logo](https://swanlab-docs-1301372061.cos.ap-beijing.myqcloud.com/assets/zh/guide_cloud/self_host/docker-deploy/swanlab-docker.jpg)

**🎉🎉SwanLab私有化部署（社区版）现已重磅发布！！**[部署文档](../../self_host/docker/deploy-v2.md)

**🚀新增功能**

- `swanlab.init`新增参数`callbacks`，支持在初始化时注册回调函数，以支持各式各样的自定义插件类
- 新增`swanlab.register_callback()`，支持在`init`外部注册回调函数，[文档](../../api/py-register-callback.md)
- `swanlab.login()`升级，新增`host`、`web_host`、`save`参数，适配了私有化部署服务的特性，同时支持不将用户登录凭证写入本地，以适应共用服务器场景。[文档](../../api/py-login.md)
- `swanlab login`升级，新增`host`、`web_host`、`api-key`参数，[文档](../../api/cli-swanlab-login.md)
- 新增支持使用`swanlab.sync_mlflow()`将MLflow项目同步到SwanLab，[文档](../integration/integration-mlflow.md)

**🤔优化**

- 我们大幅优化了sdk架构，提升了sdk在大量metric场景下的性能
- 实验侧边栏可以拉伸了！
- 实验页面右上角增加了「Git代码」按钮，一键跳转到对应的仓库

**🔌插件**：

- 新增**通知类插件**，支持在训练结束时使用**邮件、飞书、钉钉、企业微信**进行通知
- 新增**记录类插件**，支持在训练过程中将元数据、配置、指标写入到**本地CSV文件**
