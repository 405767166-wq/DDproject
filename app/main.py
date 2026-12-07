"""FastAPI 应用：手写数字识别系统的 Web 交互界面与接口。

对应 B07 软件界面要求：
  通过界面输入手写数字图像 → 启动分割与识别 → 展示字符区域、预测类别、
  完整序列及置信度/评价信息，并可保存结果。
"""
from __future__ import annotations

import base64
import csv
import io
import json
import time
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI, File, Form, HTTPException, Request, UploadFile
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from fastapi.templating import Jinja2Templates
from PIL import Image

from app.config import (
    CLASSIFIERS,
    DEFAULT_PARAMS,
    PARAM_BOUNDS,
    RESULT_DIR,
    STATIC_DIR,
    TEMPLATE_DIR,
)
from app.core.models import available_classifiers, warmup
from app.core.pipeline import recognize, result_to_dict

RECORD_DIR = RESULT_DIR / "records"
RECORD_DIR.mkdir(parents=True, exist_ok=True)
SAMPLE_DIR = RESULT_DIR / "samples"


@asynccontextmanager
async def lifespan(app: FastAPI):
    print("[启动] 预加载分类器…")
    status = warmup()
    for key, value in status.items():
        print(f"  - {CLASSIFIERS[key]['name']}: {value}")
    missing = [k for k, v in status.items() if v != "loaded"]
    if missing:
        print(f"[提示] 以下分类器尚未训练：{missing}，"
              f"请运行 scripts/train_baselines.py 与 scripts/train_cnn.py")
    yield


app = FastAPI(
    title="手写数字识别系统（B07）",
    description="传统特征（HOG）+ 机器学习（KNN/SVM）基线，Keras 轻量 CNN 对比",
    version="1.0.0",
    lifespan=lifespan,
)
app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")
templates = Jinja2Templates(directory=str(TEMPLATE_DIR))


# ---------------------------------------------------------------------------
# 页面与配置
# ---------------------------------------------------------------------------
@app.get("/")
async def index(request: Request):
    return templates.TemplateResponse(
        request,
        "index.html",
        {
            "defaults": DEFAULT_PARAMS,
            "classifiers": available_classifiers(),
            "bounds": PARAM_BOUNDS,
        },
    )


@app.get("/api/config")
async def api_config() -> dict:
    return {
        "defaults": DEFAULT_PARAMS,
        "bounds": PARAM_BOUNDS,
        "classifiers": available_classifiers(),
    }


@app.get("/api/health")
async def api_health() -> dict:
    return {"status": "ok", "time": time.strftime("%Y-%m-%d %H:%M:%S")}


# ---------------------------------------------------------------------------
# 识别
# ---------------------------------------------------------------------------
def _parse_params(
    classifier: str, binary_mode: str, threshold: int, segment_mode: str,
    min_area: int, morph_open: bool, invert_auto: bool,
) -> dict:
    return {
        "classifier": classifier,
        "binary_mode": binary_mode,
        "threshold": threshold,
        "segment_mode": segment_mode,
        "min_area": min_area,
        "morph_open": morph_open,
        "invert_auto": invert_auto,
    }


def _run(data: bytes, params: dict) -> dict:
    try:
        return result_to_dict(recognize(data, params))
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except FileNotFoundError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc
    except RuntimeError as exc:      # 模型加载失败
        raise HTTPException(status_code=503, detail=str(exc)) from exc


@app.post("/api/recognize")
async def api_recognize(
    file: UploadFile = File(..., description="待识别的手写数字图像"),
    classifier: str = Form(DEFAULT_PARAMS["classifier"]),
    binary_mode: str = Form(DEFAULT_PARAMS["binary_mode"]),
    threshold: int = Form(DEFAULT_PARAMS["threshold"]),
    segment_mode: str = Form(DEFAULT_PARAMS["segment_mode"]),
    min_area: int = Form(DEFAULT_PARAMS["min_area"]),
    morph_open: bool = Form(DEFAULT_PARAMS["morph_open"]),
    invert_auto: bool = Form(DEFAULT_PARAMS["invert_auto"]),
) -> JSONResponse:
    """上传图片文件识别（多字符会自动分割）。"""
    data = await file.read()
    if not data:
        raise HTTPException(status_code=400, detail="上传的文件为空")
    if len(data) > 20 * 1024 * 1024:
        raise HTTPException(status_code=413, detail="文件过大（上限 20MB）")
    params = _parse_params(classifier, binary_mode, threshold, segment_mode,
                           min_area, morph_open, invert_auto)
    return JSONResponse(_run(data, params))


@app.post("/api/recognize-canvas")
async def api_recognize_canvas(payload: dict) -> JSONResponse:
    """接收前端画板导出的 PNG（dataURL），识别手写内容。"""
    raw = (payload or {}).get("image", "")
    if "," in raw:
        raw = raw.split(",", 1)[1]
    if not raw:
        raise HTTPException(status_code=400, detail="缺少画板图像数据")
    try:
        data = base64.b64decode(raw)
    except Exception as exc:  # noqa: BLE001
        raise HTTPException(status_code=400, detail=f"图像解码失败：{exc}") from exc
    params = _parse_params(
        payload.get("classifier", DEFAULT_PARAMS["classifier"]),
        payload.get("binary_mode", DEFAULT_PARAMS["binary_mode"]),
        payload.get("threshold", DEFAULT_PARAMS["threshold"]),
        payload.get("segment_mode", DEFAULT_PARAMS["segment_mode"]),
        payload.get("min_area", DEFAULT_PARAMS["min_area"]),
        payload.get("morph_open", DEFAULT_PARAMS["morph_open"]),
        payload.get("invert_auto", DEFAULT_PARAMS["invert_auto"]),
    )
    return JSONResponse(_run(data, params))


# ---------------------------------------------------------------------------
# 结果保存
# ---------------------------------------------------------------------------
@app.post("/api/save")
async def api_save(payload: dict) -> dict:
    """把一次识别结果保存为 JSON 记录并追加到总表 CSV（界面“结果保存”功能）。"""
    result = payload.get("result")
    if not isinstance(result, dict):
        raise HTTPException(status_code=400, detail="缺少识别结果数据")
    source = str(payload.get("source", "upload"))

    ts = time.strftime("%Y%m%d_%H%M%S")
    record_path = RECORD_DIR / f"record_{ts}.json"
    slim = {k: v for k, v in result.items() if k != "images"}  # 不保存大体积 base64
    slim["source"] = source
    record_path.write_text(
        json.dumps(slim, ensure_ascii=False, indent=2), encoding="utf-8")

    csv_path = RESULT_DIR / "records.csv"
    new_file = not csv_path.exists()
    with csv_path.open("a", newline="", encoding="utf-8-sig") as f:
        writer = csv.writer(f)
        if new_file:
            writer.writerow(["时间", "来源", "分类器", "识别序列",
                             "字符数", "平均置信度", "耗时ms"])
        confs = [d["confidence"] for d in result.get("digits", [])] or [0]
        writer.writerow([
            ts, source, result.get("classifier", {}).get("name", ""),
            result.get("sequence", ""), result.get("count", 0),
            round(sum(confs) / len(confs), 4),
            result.get("timings", {}).get("total_ms", ""),
        ])

    return {
        "saved": True,
        "record": str(record_path.relative_to(RESULT_DIR.parent)),
        "csv": str(csv_path.relative_to(RESULT_DIR.parent)),
    }


@app.get("/api/records")
async def api_records(limit: int = 20) -> dict:
    """最近保存的识别记录，供界面确认“可重新打开”。"""
    files = sorted(RECORD_DIR.glob("record_*.json"), reverse=True)[:limit]
    items = []
    for p in files:
        try:
            data = json.loads(p.read_text("utf-8"))
        except Exception:  # noqa: BLE001
            continue
        items.append({
            "file": p.name,
            "saved_at": p.stem.replace("record_", ""),
            "source": data.get("source", ""),
            "sequence": data.get("sequence", ""),
            "classifier": data.get("classifier", {}).get("name", ""),
        })
    return {"items": items, "count": len(items)}


@app.get("/api/record/{name}")
async def api_record_detail(name: str) -> dict:
    path = RECORD_DIR / name
    if not path.exists() or path.suffix != ".json":
        raise HTTPException(status_code=404, detail="记录不存在")
    return json.loads(path.read_text("utf-8"))


# ---------------------------------------------------------------------------
# 实验评估数据（供“实验评估”页签展示）
# ---------------------------------------------------------------------------
@app.get("/api/evaluation")
async def api_evaluation() -> dict:
    def load(name: str):
        p = RESULT_DIR / name
        return json.loads(p.read_text("utf-8")) if p.exists() else None

    return {
        "evaluation": load("evaluation.json"),
        "baselines": load("baselines_metrics.json"),
        "cnn": load("cnn_metrics.json"),
    }


@app.get("/api/samples")
async def api_samples() -> dict:
    """多字符实验生成的样例图，可用于界面快速演示。"""
    if not SAMPLE_DIR.exists():
        return {"items": []}
    items = []
    for p in sorted(SAMPLE_DIR.glob("*.png")):
        items.append({"name": p.name, "url": f"/api/samples/{p.name}"})
    return {"items": items[:24]}


@app.get("/api/samples/{name}")
async def api_sample_file(name: str) -> FileResponse:
    path = SAMPLE_DIR / name
    if not path.exists() or path.suffix.lower() != ".png":
        raise HTTPException(status_code=404, detail="样例不存在")
    return FileResponse(path)


@app.post("/api/annotate")
async def api_annotate(payload: dict) -> dict:
    """返回标注图 PNG 的字节大小（前端直接下载 dataURL，这里只做校验与统计）。"""
    data = payload.get("image", "")
    if not data:
        raise HTTPException(status_code=400, detail="缺少图像数据")
    raw = data.split(",", 1)[1] if "," in data else data
    blob = base64.b64decode(raw)
    with Image.open(io.BytesIO(blob)) as im:
        return {"ok": True, "size": len(blob), "width": im.width, "height": im.height}
