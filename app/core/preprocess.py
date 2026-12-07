"""图像预处理：灰度化、二值化、MNIST 规范归一化。

对应 B07 核心任务（1）：实现灰度化、二值化及归一化等预处理。
"""
from __future__ import annotations

import io

import numpy as np
from PIL import Image, ImageOps
from scipy import ndimage
from skimage.filters import threshold_local, threshold_otsu

from app.config import DIGIT_BOX_SIZE, IMAGE_SIZE


# ---------------------------------------------------------------------------
# 读取与灰度化
# ---------------------------------------------------------------------------
def load_gray(data: bytes) -> np.ndarray:
    """从字节流读取图像并转灰度（uint8，HxW）。

    无法解析时抛 ValueError（接口层会转成 400），而不是让 PIL 的异常直接冒到 500。
    """
    try:
        with Image.open(io.BytesIO(data)) as im:
            im = ImageOps.exif_transpose(im)
            if im.mode in ("RGBA", "LA", "P"):
                # 透明背景按白底处理，避免透明区域被当成黑色前景
                background = Image.new("RGBA", im.size, (255, 255, 255, 255))
                im = Image.alpha_composite(background, im.convert("RGBA"))
            gray = im.convert("L")
            return np.asarray(gray, dtype=np.uint8)
    except ValueError:
        raise
    except Exception as exc:  # noqa: BLE001 - PIL 的解码异常类型较杂
        raise ValueError(f"无法解析该文件为图像（{exc.__class__.__name__}），"
                         f"请使用 PNG/JPG/BMP 格式") from exc


def _border_median(gray: np.ndarray) -> float:
    """图像四边像素的中位数，代表背景亮度。"""
    h, w = gray.shape
    border = np.concatenate([gray[0, :], gray[-1, :], gray[:, 0], gray[:, -1]])
    return float(np.median(border))


def pad_to_square(gray: np.ndarray, pad_ratio: float = 0.08) -> np.ndarray:
    """补边成正方形并留白，避免分割时贴边字符被裁掉。

    填充值取原图边框的中位数（而不是固定白色）：这样“黑底白字”的输入补出的仍是黑边，
    不会破坏后续的黑白极性判断。
    """
    h, w = gray.shape
    side = int(max(h, w) * (1 + 2 * pad_ratio))
    fill = int(round(_border_median(gray)))
    canvas = np.full((side, side), fill, dtype=np.uint8)
    y0 = (side - h) // 2
    x0 = (side - w) // 2
    canvas[y0:y0 + h, x0:x0 + w] = gray
    return canvas


# ---------------------------------------------------------------------------
# 极性判断与二值化
# ---------------------------------------------------------------------------
def is_dark_on_light(gray: np.ndarray) -> bool:
    """判断是否为“白底黑字”（手机拍照/扫描的常见情形）。

    用图像四边像素的中位数代表背景亮度：背景亮 → 前景是暗的字。
    """
    return _border_median(gray) > 127.0


def binarize(gray: np.ndarray, mode: str = "otsu", threshold: int = 128,
             invert_auto: bool = True) -> np.ndarray:
    """返回“前景（笔画）为 True”的二值图。

    mode:
      - otsu      : 全局 Otsu 阈值（默认）
      - adaptive  : 局部自适应阈值（应对光照不均）
      - manual    : 使用调用方给定的 threshold

    invert_auto:
      - True  : 依据边框亮度自动判断是“白底黑字”还是“黑底白字”
      - False : 一律按 MNIST 的“黑底白字”处理
    """
    if mode == "adaptive":
        block = max(15, (min(gray.shape) // 8) | 1)
        dark_mask = gray <= threshold_local(gray, block_size=block, offset=10)
    elif mode == "manual":
        dark_mask = gray <= int(threshold)
    else:
        try:
            thr = threshold_otsu(gray)
        except ValueError:  # 全为同一种灰度的极端情况
            thr = 128
        # 用 <= 而不是 <：纯黑白图（只有 0 和 255 两级）时 Otsu 会返回 0，
        # 此时 gray < 0 恒为假，会把笔画全部漏掉。
        dark_mask = gray <= thr
        if not dark_mask.any() and thr == 0:
            dark_mask = gray <= 128

    # 前景是否比背景暗：白底黑字为 True，黑底白字为 False
    fg_is_dark = is_dark_on_light(gray) if invert_auto else False
    return dark_mask if fg_is_dark else ~dark_mask


def remove_small_objects(mask: np.ndarray, min_area: int) -> np.ndarray:
    """去掉面积小于 min_area 的连通域。"""
    if min_area <= 1 or not mask.any():
        return mask
    labeled, num = ndimage.label(mask, structure=np.ones((3, 3)))
    if num <= 1:
        return mask
    counts = np.bincount(labeled.ravel())
    keep = np.zeros(counts.shape[0], dtype=bool)
    keep[1:] = counts[1:] >= min_area
    return keep[labeled]


# ---------------------------------------------------------------------------
# 单字符归一化（MNIST 规范：按长边缩放到 20x20，居中补到 28x28）
# ---------------------------------------------------------------------------
def crop_to_content(mask: np.ndarray) -> np.ndarray | None:
    """裁剪到前景外接框；无前景返回 None。"""
    ys, xs = np.nonzero(mask)
    if ys.size == 0:
        return None
    return mask[ys.min():ys.max() + 1, xs.min():xs.max() + 1]


def normalize_to_mnist(image: np.ndarray) -> np.ndarray:
    """单字符图像 → 28x28 float32（0~1），前景为亮。

    输入可以是二值掩膜（True/False）或灰度图（前景比背景亮）。为了与训练数据
    （MNIST 原图，未二值化的灰度）保持一致，推理时应传入**灰度**切片而不是二值图，
    否则 HOG/CNN 的输入分布会与训练时不同，准确率明显下降。

    归一化流程与 MNIST 生成方式一致：外接框按长边缩放到 20 像素，再按质心居中
    放入 28x28。
    """
    img = np.asarray(image, dtype=np.float32)
    if img.size == 0:
        return np.zeros((IMAGE_SIZE, IMAGE_SIZE), dtype=np.float32)
    if img.max() > 1.0:
        img = img / 255.0

    fg = img > 0.1                      # 前景判定（对二值图与灰度图都适用）
    if not fg.any():
        return np.zeros((IMAGE_SIZE, IMAGE_SIZE), dtype=np.float32)
    ys, xs = np.nonzero(fg)
    crop = img[ys.min():ys.max() + 1, xs.min():xs.max() + 1]

    h, w = crop.shape
    scale = DIGIT_BOX_SIZE / max(h, w)
    new_h, new_w = max(1, int(round(h * scale))), max(1, int(round(w * scale)))
    small = Image.fromarray((np.clip(crop, 0, 1) * 255).astype(np.uint8), mode="L").resize(
        (new_w, new_h), Image.BILINEAR
    )
    arr = np.asarray(small, dtype=np.float32) / 255.0

    canvas = np.zeros((IMAGE_SIZE, IMAGE_SIZE), dtype=np.float32)
    y0 = (IMAGE_SIZE - new_h) // 2
    x0 = (IMAGE_SIZE - new_w) // 2
    canvas[y0:y0 + new_h, x0:x0 + new_w] = arr

    # 按质心平移，让字符真正居中（MNIST 的预处理就是这样做的）
    total = canvas.sum()
    if total > 0:
        cy = float((canvas.sum(axis=1) * np.arange(IMAGE_SIZE)).sum() / total)
        cx = float((canvas.sum(axis=0) * np.arange(IMAGE_SIZE)).sum() / total)
        shift_y, shift_x = int(round(IMAGE_SIZE / 2 - cy)), int(round(IMAGE_SIZE / 2 - cx))
        canvas = ndimage.shift(canvas, (shift_y, shift_x), order=1, mode="constant", cval=0)
    return np.clip(canvas, 0.0, 1.0).astype(np.float32)


def mask_to_png_bytes(mask: np.ndarray) -> bytes:
    """二值/浮点图 → PNG（前景白、背景黑），用于前端展示二值化结果。"""
    arr = mask.astype(np.float32)
    if arr.max() <= 1.0:
        arr = arr * 255.0
    buf = io.BytesIO()
    Image.fromarray(arr.astype(np.uint8), mode="L").save(buf, format="PNG")
    return buf.getvalue()
