#!/usr/bin/env python3
"""上传图片到 SwanLab 腾讯云 COS，并打印可访问的 URL。

用法:
    python3 skills/upload-image/scripts/upload_cos.py <图片路径>

凭证从仓库的 skills/.env 读取（COS_SECRET_ID / COS_SECRET_KEY / COS_BUCKET / COS_REGION），
也支持同名环境变量。文件不存在时自动创建模板。仅用 Python 标准库，无第三方依赖。
"""

from __future__ import annotations

import hashlib
import hmac
import os
import secrets
import sys
import time
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path

CONTENT_TYPES = {
    ".png": "image/png",
    ".jpg": "image/jpeg",
    ".jpeg": "image/jpeg",
    ".gif": "image/gif",
    ".svg": "image/svg+xml",
    ".webp": "image/webp",
    ".bmp": "image/bmp",
    ".avif": "image/avif",
    ".ico": "image/x-icon",
}

MAX_IMAGE_BYTES = 50 * 1024 * 1024


def load_env(path: Path) -> None:
    if not path.is_file():
        return
    for line in path.read_text().splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, value = line.split("=", 1)
        os.environ.setdefault(key.strip(), value.strip().strip('"').strip("'"))


def create_env_template(path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
    with os.fdopen(fd, "w", encoding="utf-8") as f:
        f.write(
            "COS_SECRET_ID=\n"
            "COS_SECRET_KEY=\n"
            "COS_BUCKET=swanlab-docs-1301372061\n"
            "COS_REGION=ap-beijing\n"
        )


def get_creds() -> dict[str, str]:
    root = Path(__file__).resolve().parents[3]
    env_path = root / "skills" / ".env"
    names = {
        "secret_id": "COS_SECRET_ID",
        "secret_key": "COS_SECRET_KEY",
        "bucket": "COS_BUCKET",
        "region": "COS_REGION",
    }
    created = False
    if not env_path.is_file() and not all(
        os.environ.get(v, "").strip() for v in names.values()
    ):
        try:
            create_env_template(env_path)
            created = True
        except OSError:
            pass
    load_env(env_path)
    creds = {k: os.environ.get(v, "").strip() for k, v in names.items()}
    missing = [names[k] for k, v in creds.items() if not v]
    if missing:
        hint = (
            f"已创建 {env_path}，请在本地填写 COS_SECRET_ID / COS_SECRET_KEY 后重试"
            if created
            else f"请在 {env_path} 中配置 "
            "COS_SECRET_ID / COS_SECRET_KEY / COS_BUCKET / COS_REGION"
        )
        sys.exit("缺少 COS 凭证: " + ", ".join(missing) + "\n" + hint)
    return creds


def cos_authorization(creds: dict[str, str], method: str, path: str) -> str:
    """腾讯云 COS XML API 签名（q-sign-algorithm=sha1，仅签 host 头）。"""
    host = f"{creds['bucket']}.cos.{creds['region']}.myqcloud.com"
    now = int(time.time())
    key_time = f"{now - 60};{now + 3600}"
    sign_key = hmac.new(
        creds["secret_key"].encode(), key_time.encode(), hashlib.sha1
    ).hexdigest()
    http_string = f"{method.lower()}\n{path}\n\nhost={host}\n"
    string_to_sign = (
        f"sha1\n{key_time}\n"
        f"{hashlib.sha1(http_string.encode()).hexdigest()}\n"
    )
    signature = hmac.new(
        sign_key.encode(), string_to_sign.encode(), hashlib.sha1
    ).hexdigest()
    return (
        "q-sign-algorithm=sha1"
        f"&q-ak={creds['secret_id']}"
        f"&q-sign-time={key_time}"
        f"&q-key-time={key_time}"
        "&q-header-list=host"
        "&q-url-param-list="
        f"&q-signature={signature}"
    )


def request(creds: dict[str, str], method: str, key: str, body: bytes = b"",
            content_type: str | None = None) -> urllib.request.Request:
    host = f"{creds['bucket']}.cos.{creds['region']}.myqcloud.com"
    path = "/" + urllib.parse.quote(key, safe="/~")
    url = f"https://{host}{path}"
    headers = {
        "Host": host,
        "Authorization": cos_authorization(creds, method, path),
    }
    if content_type:
        headers["Content-Type"] = content_type
    return urllib.request.Request(
        url, data=body if method in ("PUT", "POST") else None,
        headers=headers, method=method,
    )


def main() -> None:
    if len(sys.argv) != 2:
        sys.exit("用法: python3 upload_cos.py <图片路径>")
    image = Path(sys.argv[1]).expanduser()
    if not image.is_file():
        sys.exit(f"找不到图片: {image}")

    ext = image.suffix.lower()
    if ext not in CONTENT_TYPES:
        supported = ", ".join(sorted(CONTENT_TYPES))
        sys.exit(f"不支持的图片格式: {ext or '(无后缀)'}\n支持的格式: {supported}")
    size = image.stat().st_size
    if size > MAX_IMAGE_BYTES:
        sys.exit(
            f"图片过大: {size / 1024 / 1024:.1f} MB，"
            f"最大支持 {MAX_IMAGE_BYTES // 1024 // 1024} MB"
        )

    creds = get_creds()
    key = f"assets/images/{time.strftime('%Y%m%d%H%M%S')}-{secrets.token_hex(3)}{ext}"
    content_type = CONTENT_TYPES[ext]
    body = image.read_bytes()

    try:
        with urllib.request.urlopen(
            request(creds, "PUT", key, body, content_type), timeout=30
        ) as resp:
            if resp.status not in (200, 204):
                sys.exit(f"上传失败: HTTP {resp.status}")
    except urllib.error.HTTPError as e:
        sys.exit(f"上传失败: HTTP {e.code} {e.read().decode(errors='replace')[:300]}")
    except urllib.error.URLError as e:
        sys.exit(f"上传失败: {e.reason}")

    url = f"https://{creds['bucket']}.cos.{creds['region']}.myqcloud.com/{key}"
    last_error = "未知错误"
    for attempt in range(3):
        try:
            with urllib.request.urlopen(url, timeout=15) as resp:
                if resp.status == 200:
                    print(url)
                    return
                last_error = f"HTTP {resp.status}"
        except urllib.error.HTTPError as e:
            last_error = f"HTTP {e.code}"
        except urllib.error.URLError as e:
            last_error = str(e.reason)
        except Exception as e:
            last_error = str(e) or type(e).__name__
        if attempt < 2:
            time.sleep(1)
    sys.exit(f"对象已上传，但 URL 访问校验失败（最后一次: {last_error}）: {url}")


if __name__ == "__main__":
    main()
