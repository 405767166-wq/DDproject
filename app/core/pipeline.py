"""端到端识别流水线：图像 → 预处理 → 分割 → 特征/分类 → 结果与可视化。

对应 B07 核心任务（4）：显示各数字及完整数字序列。
"""
from __future__ import annotations

import base64
import io
import time
from dataclasses import asdict, dataclass, field

import numpy as np
from PIL import Image, ImageDraw

from app.config import DEFAULT_PARAMS, PARAM_BOUNDS, classifier_available
from app.core.models import get_classifier
from app.core.preprocess import (
    binarize,
    is_dark_on_light,
    load_gray,
    mask_to_png_bytes,
    normalize_to_mnist,
    pad_to_square,
)
from app.core.segmentation import crop_box, segment


@dataclass
class DigitResult:
    index: int
    box: list[int]
    digit: int
    confidence: float
    topk: list[dict] = field(default_factory=list)


@dataclass
class RecognizeResult:
    sequence: str
    digits: list[DigitResult]
    count: int
    classifier: dict
    params: dict
    images: dict
    timings: dict


def _merge_params(overrides: dict | None) -> dict:
    """合并并校验前端传入的参数。"""
    params = dict(DEFAULT_PARAMS)
    for k, v in (overrides or {}).items():
        if k in params and v is not None and v != "":
            params[k] = v
    for key, (lo, hi) in PARAM_BOUNDS.items():
        if key in params:
            params[key] = int(min(hi, max(lo, int(float(params[key])))))
    if params["classifier"] not in ("knn", "svm", "cnn"):
        params["classifier"] = DEFAULT_PARAMS["classifier"]
    if params["binary_mode"] not in ("otsu", "adaptive", "manual"):
        params["binary_mode"] = "otsu"
    if params["segment_mode"] not in ("connected", "projection", "none"):
        params["segment_mode"] = "connected"
    params["morph_open"] = bool(params["morph_open"])
    params["invert_auto"] = bool(params["invert_auto"])
    return params


def _png_data_uri(png_bytes: bytes) -> str:
    return "data:image/png;base64," + base64.b64encode(png_bytes).decode("ascii")


def _to_png_bytes(img: Image.Image) -> bytes:
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    return buf.getvalue()


def _draw_overlay(gray: np.ndarray, digits: list[DigitResult]) -> Image.Image:
    """在原图上画出字符框、序号与预测结果（标注用 ASCII，避免中文字体依赖）。"""
    canvas = Image.fromarray(gray, mode="L").convert("RGB")
    draw = ImageDraw.Draw(canvas)
    lw = max(2, int(min(canvas.size) / 120))
    for d in digits:
        x0, y0, x1, y1 = d.box
        color = (0, 200, 0) if d.confidence >= 0.8 else (230, 140, 0) \
            if d.confidence >= 0.5 else (220, 40, 40)
        draw.rectangle([x0, y0, x1, y1], outline=color, width=lw)
        label = f"{d.digit} {d.confidence * 100:.0f}%"
        tx, ty = x0, max(0, y0 - 12)
        draw.rectangle([tx, ty, tx + 7 * len(label), ty + 12], fill=color)
        draw.text((tx + 2, ty + 1), label, fill=(255, 255, 255))
    return canvas


def recognize(image_bytes: bytes, overrides: dict | None = None) -> RecognizeResult:
    """完整识别流程。异常以 ValueError 抛出，由接口层转成 4xx。"""
    t_start = time.perf_counter()
    params = _merge_params(overrides)

    if not classifier_available(params["classifier"]):
        raise ValueError(
            f"分类器 {params['classifier']} 尚未训练，请先运行训练脚本生成模型文件"
        )

    t0 = time.perf_counter()
    gray_raw = load_gray(image_bytes)
    if gray_raw.size == 0:
        raise ValueError("图像为空，无法识别")
    gray = pad_to_square(gray_raw)
    mask = binarize(
        gray,
        mode=params["binary_mode"],
        threshold=params["threshold"],
        invert_auto=params["invert_auto"],
    )
    t_pre = (time.perf_counter() - t0) * 1000

    t0 = time.perf_counter()
    boxes = segment(
        mask,
        min_area=params["min_area"],
        method=params["segment_mode"],
        morph_open=params["morph_open"],
    )
    if not boxes:
        # 兜底：整图当作单个字符（对应“只画一个数字”的输入）
        ys, xs = np.nonzero(mask)
        if ys.size == 0:
            raise ValueError("未检测到任何前景像素，请检查图像或调整二值化参数")
        from app.core.segmentation import Box

        boxes = [Box(int(xs.min()), int(ys.min()), int(xs.max()) + 1, int(ys.max()) + 1)]
        params["segment_mode"] = "none(fallback)"
    t_seg = (time.perf_counter() - t0) * 1000

    t0 = time.perf_counter()
    # 分类器输入必须与训练数据一致：MNIST 是“黑底白字”的灰度图。
    # 因此这里用灰度切片（白底黑字时反相），而不是二值图；二值图只用于分割。
    fg_is_dark = is_dark_on_light(gray) if params["invert_auto"] else False
    classifier_gray = (255 - gray) if fg_is_dark else gray

    patches, valid_boxes = [], []
    for b in boxes:
        mask_patch = crop_box(mask, b, margin=1)
        if mask_patch.size == 0 or not mask_patch.any():
            continue
        gray_patch = crop_box(classifier_gray, b, margin=1)
        tensor = normalize_to_mnist(gray_patch)
        if tensor.sum() <= 0.5:  # 归一化后几乎无前景，判为噪声
            continue
        patches.append(tensor)
        valid_boxes.append(b)
    if not patches:
        raise ValueError("字符区域为空，请调小最小面积阈值或改用其他二值化方式")

    probs = get_classifier(params["classifier"]).predict_proba(np.stack(patches))
    t_infer = (time.perf_counter() - t0) * 1000

    digits: list[DigitResult] = []
    for i, (prob, box) in enumerate(zip(probs, valid_boxes)):
        order = np.argsort(prob)[::-1][:3]
        digits.append(DigitResult(
            index=i,
            box=box.as_list(),
            digit=int(order[0]),
            confidence=round(float(prob[order[0]]), 4),
            topk=[{"digit": int(d), "prob": round(float(prob[d]), 4)} for d in order],
        ))

    overlay = _draw_overlay(gray, digits)
    images = {
        "binary": _png_data_uri(mask_to_png_bytes(mask)),
        "overlay": _png_data_uri(_to_png_bytes(overlay)),
        "input": _png_data_uri(_to_png_bytes(Image.fromarray(gray, mode="L"))),
    }

    meta = params["classifier"]
    return RecognizeResult(
        sequence="".join(str(d.digit) for d in digits),
        digits=digits,
        count=len(digits),
        classifier={"key": meta, "name": get_classifier(meta).name},
        params=params,
        images=images,
        timings={
            "preprocess_ms": round(t_pre, 1),
            "segment_ms": round(t_seg, 1),
            "infer_ms": round(t_infer, 1),
            "total_ms": round((time.perf_counter() - t_start) * 1000, 1),
        },
    )


def result_to_dict(result: RecognizeResult) -> dict:
    """给 FastAPI 用的可序列化结构。"""
    data = asdict(result)
    return data
