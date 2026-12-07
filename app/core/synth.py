"""合成多字符整串图：把若干 MNIST 单数字拼成一张"白底黑字"的数字串图像。

用途：
  * 验证"MNIST 单数字训练 → 多字符分割识别"链路（任务书实施边界要求）
  * 生成界面演示样例（scripts/make_samples.py）
  * 绘制报告插图（scripts/make_figures.py）

注意：这是**评测用**的合成数据，不参与训练，避免数据泄漏。
"""
from __future__ import annotations

import io

import numpy as np
from PIL import Image


def make_digit_strip(images_u8: np.ndarray, labels: np.ndarray,
                     rng: np.random.Generator) -> tuple[bytes, str]:
    """随机取 3~5 个 MNIST 数字，拼成一张整串图。

    参数
        images_u8: (N,28,28) uint8 的 MNIST 图像（黑底白字）
        labels:    (N,) uint8 标签
        rng:       numpy 随机数发生器
    返回
        (PNG 字节流, 该串的真值字符串)
    """
    n = int(rng.integers(3, 6))
    idx = rng.integers(0, len(images_u8), n)
    digits = [str(int(labels[i])) for i in idx]
    gap = int(rng.integers(6, 16))
    height = 56
    canvas_w = int(n * 34 + gap * (n + 1))
    canvas = np.full((height, canvas_w), 255, dtype=np.uint8)

    x = gap
    for i in idx:
        patch = images_u8[i]                              # 黑底白字
        mask = patch > 60
        ys, xs = np.nonzero(mask)
        if ys.size == 0:
            continue
        crop = 255 - patch[ys.min():ys.max() + 1, xs.min():xs.max() + 1]  # 转白底黑字
        h, w = crop.shape
        scale_f = 34.0 / max(h, w)
        new_h, new_w = max(1, int(h * scale_f)), max(1, int(w * scale_f))
        resized = np.asarray(
            Image.fromarray(crop, mode="L").resize((new_w, new_h), Image.BILINEAR))
        y0 = int(rng.integers(6, max(7, height - new_h - 6)))
        canvas[y0:y0 + new_h, x:x + new_w] = resized
        x += new_w + gap

    buf = io.BytesIO()
    Image.fromarray(canvas, mode="L").save(buf, format="PNG")
    return buf.getvalue(), "".join(digits)
