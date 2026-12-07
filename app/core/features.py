"""手工特征：HOG（方向梯度直方图）。

对应 B07 核心任务（3）：采用 HOG 等特征及 KNN/SVM 分类器完成识别。
"""
from __future__ import annotations

import numpy as np
from skimage.feature import hog

from app.config import HOG_PARAMS


def hog_features(image: np.ndarray, params: dict | None = None) -> np.ndarray:
    """对单张 28x28 图像提取 HOG 特征向量。

    输入应是 0~1 的浮点图（前景为 1）。返回一维 float32 向量。
    """
    p = dict(HOG_PARAMS)
    if params:
        p.update(params)
    feat = hog(
        image.astype(np.float32),
        orientations=p["orientations"],
        pixels_per_cell=p["pixels_per_cell"],
        cells_per_block=p["cells_per_block"],
        block_norm=p["block_norm"],
        visualize=False,
        feature_vector=True,
    )
    return feat.astype(np.float32)


def hog_feature_matrix(images: np.ndarray, params: dict | None = None) -> np.ndarray:
    """批量提取 HOG 特征，images 形状 (N, 28, 28)。"""
    return np.stack([hog_features(im, params) for im in images]).astype(np.float32)


def hog_dim() -> int:
    """返回默认参数下的特征维度，用于模型一致性校验。"""
    return int(hog_features(np.zeros((28, 28), dtype=np.float32)).shape[0])
