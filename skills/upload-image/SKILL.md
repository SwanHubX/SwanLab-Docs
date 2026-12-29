---
name: upload-image
description: 把图片上传到 SwanLab 的腾讯云 COS 并返回可直接访问的 URL。当用户给出一张图片（本地路径，或在对话里粘贴/附件的图片），说「上传图片」「传图」「要图片 URL」「把这张图传到 COS」等时使用。加载后全自动：直接上传并只返回 URL，不要让用户手动敲命令。
---

# upload-image

用户只需要给图片，agent 负责跑脚本上传，拿到 URL 返回。

## 使用方式

本文件是完整、自包含的说明，不依赖特定 agent 工具的 skill 自动发现机制，也不需要创建软链。任意 AI/agent 只要读取本文件（或直接提供本文件内容），按下面流程执行即可。

如果所用工具支持自动发现 skill 且希望自动触发，可以自行把本目录接入对应 skills 目录；不接入也不影响使用。

## 流程

1. **拿到图片本地路径**
   - 用户给了路径：直接用。
   - 图片是对话里粘贴/附件的、拿不到可读路径：先用 `tempfile`/`mktemp` 落盘到临时文件（例如 `/tmp/cos-upload-<随机>.<ext>`）再用；上传结束后删除这个临时文件，不要删除用户自己提供的原始路径。
2. **上传**（在 SwanLab-Docs 仓库根目录执行）：
   ```bash
   python3 skills/upload-image/scripts/upload_cos.py <图片路径>
   ```
3. 把脚本 stdout 打印的 URL 原样返回给用户。任务完成，不需要再让用户做别的操作。

不要把凭证、签名、命令过程发给用户。
不要回显 skills/.env 内容。

## 凭证

脚本会自动读取仓库里的 `skills/.env`（该文件已被 .gitignore 忽略，禁止提交），也支持同名环境变量（环境变量优先）。格式为：

COS_SECRET_ID=...
COS_SECRET_KEY=...
COS_BUCKET=swanlab-docs-1301372061
COS_REGION=ap-beijing

`skills/.env` 不存在时，脚本会自动创建模板（权限 600），已经填好 bucket 和 region。此时要提醒使用者自己在本地补上 `COS_SECRET_ID` 和 `COS_SECRET_KEY`；不要让使用者把密钥发到对话里，也不要把 `.env` 提交到仓库。文件存在但缺少某个键时，脚本会报错并列出缺少的键名；提醒使用者本地补上即可，不要自己去猜凭证，也不要在对话里展示密钥值。

## 上传规则

支持 png、jpg/jpeg、gif、svg、webp、bmp、avif、ico，其他后缀会报错；单张图片上限 50 MB。

COS key 形如 `assets/images/<YYYYmmddHHMMSS>-<6位随机hex>.<ext>`，避免覆盖同名文件。

返回的 URL 形如 `https://<bucket>.cos.<region>.myqcloud.com/<key>`。

脚本上传后会直接请求 COS 源站 URL 做 HTTP GET 校验 200；失败会重试几次并报错退出，输出最后一次错误和已上传对象的 URL。
