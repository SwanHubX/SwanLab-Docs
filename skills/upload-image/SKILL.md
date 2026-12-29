---
name: upload-image
description: 把图片上传到 SwanLab 的腾讯云 COS 并返回可直接访问的 URL。当用户给出一张图片（本地路径，或在对话里粘贴/附件的图片），说「上传图片」「传图」「要图片 URL」「把这张图传到 COS」等时使用。加载后全自动：直接上传并只返回 URL，不要让用户手动敲命令。
---

# upload-image

用户只需要给图片，agent 负责跑脚本上传，拿到 URL 返回。

## 流程

1. **拿到图片本地路径**
   - 用户给了路径：直接用。
   - 图片是对话里粘贴/附件的、拿不到可读路径：先落盘到 `/tmp/cos-upload-<时间戳>.<ext>` 再用。
2. **上传**（在 SwanLab-Docs 仓库根目录执行）：
   ```bash
   python3 skills/upload-image/scripts/upload_cos.py <图片路径>
   ```
3. 把脚本 stdout 打印的 URL 原样返回给用户。任务完成，不需要再让用户做别的操作。

不要把凭证、签名、命令过程发给用户。
不要回显 skills/.env 内容。

## 凭证

脚本自动读取仓库里的 skills/.env（已被 .gitignore 忽略，不要提交）：

COS_SECRET_ID=...
COS_SECRET_KEY=...
COS_BUCKET=swanlab-docs-1301372061
COS_REGION=ap-beijing

文件不存在或缺少键时，脚本会报错并列出缺哪个键名；这时让用户补上即可，不要自己去猜凭证，也不要在对话里展示密钥值。

## 上传规则

COS key 形如 `assets/images/<YYYYmmddHHMMSS>-<6位随机hex>.<ext>`，避免覆盖同名文件。

返回的 URL 形如 `https://<bucket>.cos.<region>.myqcloud.com/<key>`。

脚本上传后会 HTTP GET 校验 200；失败会报错退出。CDN 延迟时脚本会自动重试几次。
