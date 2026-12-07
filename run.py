"""项目启动入口。

用法：
    python run.py                      # 默认 127.0.0.1:8000
    python run.py --port 8080 --reload # 开发模式（改代码自动重启）

等价于：uvicorn app.main:app --host 127.0.0.1 --port 8000
"""
from __future__ import annotations

import argparse
import sys
import webbrowser
from threading import Timer

import uvicorn


def main() -> int:
    parser = argparse.ArgumentParser(description="启动手写数字识别系统 Web 服务")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8000)
    parser.add_argument("--reload", action="store_true", help="代码变更自动重载（开发用）")
    parser.add_argument("--open", action="store_true", help="启动后自动打开浏览器")
    args = parser.parse_args()

    url = f"http://{args.host}:{args.port}/"
    print(f"[启动] 服务地址 {url}")
    if args.open:
        Timer(1.5, lambda: webbrowser.open(url)).start()

    uvicorn.run(
        "app.main:app",
        host=args.host,
        port=args.port,
        reload=args.reload,
        log_level="info",
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
