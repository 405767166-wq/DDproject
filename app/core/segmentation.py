"""字符区域提取与分割。

对应 B07 核心任务（2）：对多数字图像进行字符区域提取或分割。
实现两种策略：
  - connected  : 连通域分析（默认，抗噪、能处理字符间距不均）
  - projection : 垂直投影切分（经典教材方法，遇到粘连字符表现不同，便于对比实验）
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy import ndimage
from skimage.morphology import disk, opening

from app.core.preprocess import remove_small_objects as _drop_small

STRUCT = np.ones((3, 3), dtype=bool)


@dataclass
class Box:
    x0: int
    y0: int
    x1: int
    y1: int

    @property
    def width(self) -> int:
        return self.x1 - self.x0

    @property
    def height(self) -> int:
        return self.y1 - self.y0

    def as_list(self) -> list[int]:
        return [int(self.x0), int(self.y0), int(self.x1), int(self.y1)]


def clean_mask(mask: np.ndarray, morph_open: bool = True) -> np.ndarray:
    """形态学开运算去毛刺 —— 仅在“笔画足够粗”时执行。

    注意：小图（如 28x28 的单个数字）笔画往往只有 1~2 个像素宽，开运算会把笔画切断，
    导致一个数字被拆成多个连通域、识别率骤降（实测 28x28 MNIST 上会从 96% 掉到 64%）。
    因此这里用距离变换估计笔画半宽，太细时跳过开运算；噪点改由面积过滤负责。
    """
    if not morph_open or not mask.any():
        return mask
    if min(mask.shape) < 96:
        return mask
    half_width = float(ndimage.distance_transform_edt(mask).max())
    if half_width < 2.0:
        return mask
    radius = 1 if min(mask.shape) < 400 else 2
    return opening(mask, disk(radius))


def _boxes_connected(mask: np.ndarray, min_area: int,
                     bridge_radius: int | None = None) -> list[Box]:
    """连通域分割。

    先对掩膜做一次轻度膨胀再标记：手写数字的细笔画在二值化后常断成几块，
    不桥接就会被当成多个字符（实测整串识别率会从 85% 掉到 67%）。
    面积过滤仍以原始掩膜为准，避免膨胀把噪点撑大后混进来。
    """
    if bridge_radius is None:
        bridge_radius = 1 if min(mask.shape) < 200 else 2
    grown = ndimage.binary_dilation(mask, disk(bridge_radius)) if bridge_radius > 0 else mask
    labeled, num = ndimage.label(grown, structure=STRUCT)
    if num == 0:
        return []
    boxes: list[Box] = []
    for sl in ndimage.find_objects(labeled):
        if sl is None:
            continue
        y_sl, x_sl = sl
        if int(mask[y_sl, x_sl].sum()) < min_area:
            continue
        boxes.append(Box(x_sl.start, y_sl.start, x_sl.stop, y_sl.stop))
    return boxes


def _boxes_projection(mask: np.ndarray, min_area: int) -> list[Box]:
    """垂直投影法：按列求和找空白间隙切分，再在每段内找行范围。"""
    col_sum = mask.sum(axis=0)
    if col_sum.max() == 0:
        return []
    active = col_sum > max(1, int(0.02 * mask.shape[0]))
    segments: list[tuple[int, int]] = []
    start = None
    for x, flag in enumerate(active):
        if flag and start is None:
            start = x
        elif not flag and start is not None:
            segments.append((start, x))
            start = None
    if start is not None:
        segments.append((start, len(active)))

    boxes: list[Box] = []
    for x0, x1 in segments:
        col_strip = mask[:, x0:x1]
        rows = np.nonzero(col_strip.sum(axis=1) > 0)[0]
        if rows.size == 0:
            continue
        y0, y1 = int(rows.min()), int(rows.max()) + 1
        if col_strip[y0:y1].sum() < min_area:
            continue
        boxes.append(Box(x0, y0, x1, y1))
    return boxes


def segment(mask: np.ndarray, min_area: int = 30, method: str = "connected",
            morph_open: bool = True, bridge_radius: int | None = None) -> list[Box]:
    """返回按从左到右排序的字符外接框列表。

    bridge_radius 仅在 method="connected" 时生效：用于对比"是否做膨胀桥接"的消融实验，
    默认 None 表示按图像尺寸自动选择。
    """
    mask = clean_mask(mask, morph_open=morph_open)
    mask = _drop_small(mask, min_area)
    if not mask.any():
        return []

    if method == "projection":
        boxes = _boxes_projection(mask, min_area)
    elif method == "none":
        ys, xs = np.nonzero(mask)
        boxes = [Box(int(xs.min()), int(ys.min()), int(xs.max()) + 1, int(ys.max()) + 1)]
        return boxes
    else:
        boxes = _boxes_connected(mask, min_area, bridge_radius=bridge_radius)

    # 去掉与图像同宽同高的整体框（避免把残留噪点当作一个字符）
    h, w = mask.shape
    boxes = [b for b in boxes if not (b.width >= w and b.height >= h)]
    boxes.sort(key=lambda b: (b.x0, b.y0))
    return boxes


def crop_box(mask: np.ndarray, box: Box, margin: int = 1) -> np.ndarray:
    """按外接框裁剪二值图，带一点外扩余量。"""
    h, w = mask.shape
    x0 = max(0, box.x0 - margin)
    y0 = max(0, box.y0 - margin)
    x1 = min(w, box.x1 + margin)
    y1 = min(h, box.y1 + margin)
    return mask[y0:y1, x0:x1]
