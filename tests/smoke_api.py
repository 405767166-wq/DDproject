"""API 冒烟测试：页面、配置、图片识别、画板识别、保存与记录。

用法：
    python run.py --port 8010           # 先在另一个终端启动服务
    python tests/smoke_api.py           # 默认测 http://127.0.0.1:8010
    python tests/smoke_api.py --base http://127.0.0.1:8000
"""
import argparse
import base64
import io
import sys
from pathlib import Path

import requests
from PIL import Image, ImageDraw

WS = Path(__file__).resolve().parent.parent
ok = fail = 0


def check(name, cond, extra=""):
    global ok, fail
    ok += int(cond)
    fail += int(not cond)
    print(f"[{'PASS' if cond else 'FAIL'}] {name} {extra}", flush=True)


_parser = argparse.ArgumentParser(description="接口冒烟测试")
_parser.add_argument("--base", default="http://127.0.0.1:8010",
                     help="被测服务地址")
BASE = _parser.parse_args().base.rstrip("/")


# 1) 页面与配置
r = requests.get(f"{BASE}/", timeout=20)
check("GET / 返回 HTML", r.status_code == 200 and "手写数字识别" in r.text,
      f"status={r.status_code} len={len(r.text)}")

cfg = requests.get(f"{BASE}/api/config", timeout=20).json()
check("GET /api/config", "classifiers" in cfg and "defaults" in cfg,
      f"可用分类器={[c['key'] for c in cfg['classifiers'] if c['available']]}")

h = requests.get(f"{BASE}/api/health", timeout=20).json()
check("GET /api/health", h.get("status") == "ok")

# 2) 图片识别（多字符示例图）
samples = sorted((WS / "results" / "samples").glob("demo_*.png"))
png = samples[0].read_bytes()
truth = samples[0].stem.split("_")[-1]

for clf in [c["key"] for c in cfg["classifiers"] if c["available"]]:
    files = {"file": ("demo.png", png, "image/png")}
    data = {"classifier": clf, "binary_mode": "otsu", "segment_mode": "connected",
            "min_area": "30", "morph_open": "true", "invert_auto": "true", "threshold": "128"}
    r = requests.post(f"{BASE}/api/recognize", files=files, data=data, timeout=120)
    body = r.json() if r.status_code == 200 else {}
    check(f"POST /api/recognize [{clf}]", r.status_code == 200,
          f"真值={truth} 预测={body.get('sequence')} 字符={body.get('count')} "
          f"耗时={body.get('timings', {}).get('total_ms')}ms")
    if r.status_code == 200:
        check(f"  返回图像字段 [{clf}]",
              all(k in body["images"] for k in ("binary", "overlay", "input"))
              and body["images"]["overlay"].startswith("data:image/png;base64,"))

# 3) 画板识别：白底黑字（测试极性自动判断）
canvas = Image.new("L", (560, 300), 255)
draw = ImageDraw.Draw(canvas)
draw.line([(120, 70), (150, 240)], fill=0, width=16)     # 1
draw.ellipse([(260, 80), (380, 240)], outline=0, width=14)  # 0
buf = io.BytesIO()
canvas.save(buf, format="PNG")
b64 = "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode()
r = requests.post(f"{BASE}/api/recognize-canvas",
                  json={"image": b64, "classifier": "svm"}, timeout=120)
body = r.json() if r.status_code == 200 else {}
check("POST /api/recognize-canvas（白底黑字）", r.status_code == 200,
      f"预测={body.get('sequence')} 字符数={body.get('count')}")

# 4) 保存结果 + 记录
if body:
    r = requests.post(f"{BASE}/api/save", json={"result": body, "source": "canvas"}, timeout=30)
    saved = r.json() if r.status_code == 200 else {}
    check("POST /api/save", r.status_code == 200 and saved.get("saved"),
          str(saved.get("record", "")))
    recs = requests.get(f"{BASE}/api/records", timeout=20).json()
    check("GET /api/records", recs.get("count", 0) >= 1, f"记录数={recs.get('count')}")

# 5) 异常处理：非图片文件
r = requests.post(f"{BASE}/api/recognize",
                  files={"file": ("a.txt", b"not an image", "text/plain")},
                  data={"classifier": "svm"}, timeout=60)
check("异常输入返回 4xx", 400 <= r.status_code < 500, f"status={r.status_code}")

# 6) 评估数据接口
ev = requests.get(f"{BASE}/api/evaluation", timeout=20).json()
check("GET /api/evaluation", "evaluation" in ev)

print(f"\n通过 {ok} 项，失败 {fail} 项", flush=True)
sys.exit(1 if fail else 0)
