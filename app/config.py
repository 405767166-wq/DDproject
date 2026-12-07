"""项目全局配置：路径、默认参数、分类器注册信息。"""
from __future__ import annotations

import os
from pathlib import Path

# Keras 3 需要一个后端，本项目统一使用 TensorFlow（Windows 上即 CPU 版）
os.environ.setdefault("KERAS_BACKEND", "tensorflow")
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")  # 只保留 WARNING 及以上

BASE_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = BASE_DIR / "data"
MODEL_DIR = BASE_DIR / "models"
RESULT_DIR = BASE_DIR / "results"
STATIC_DIR = BASE_DIR / "app" / "static"
TEMPLATE_DIR = BASE_DIR / "app" / "templates"

for _d in (DATA_DIR, MODEL_DIR, RESULT_DIR):
    _d.mkdir(parents=True, exist_ok=True)

MNIST_DIR = DATA_DIR / "mnist"

# ---------------------------------------------------------------------------
# 图像与识别默认参数（前端可调，均可通过接口覆盖）
# ---------------------------------------------------------------------------
IMAGE_SIZE = 28            # 分类器输入尺寸
DIGIT_BOX_SIZE = 20        # 按 MNIST 规范，把字符缩放到 20x20 后补边到 28x28

DEFAULT_PARAMS = {
    "classifier": "svm",       # svm / knn / cnn
    "binary_mode": "otsu",     # otsu / adaptive / manual
    "threshold": 128,          # binary_mode=manual 时生效
    "segment_mode": "connected",  # connected / projection / none
    "min_area": 30,            # 连通域最小面积，过滤噪点
    "morph_open": True,        # 形态学开运算去噪
    "invert_auto": True,       # 自动判断黑底白字 / 白底黑字
}

PARAM_BOUNDS = {
    "threshold": (0, 255),
    "min_area": (1, 2000),
}

# HOG 特征参数（与训练脚本共用，改动后需重新训练）
HOG_PARAMS = {
    "orientations": 9,
    "pixels_per_cell": (7, 7),
    "cells_per_block": (2, 2),
    "block_norm": "L2-Hys",
    "visualize": False,
}

# ---------------------------------------------------------------------------
# 分类器元信息：供前端下拉框与评估页展示
# ---------------------------------------------------------------------------
CLASSIFIERS = {
    "knn": {
        "name": "HOG + KNN",
        "kind": "baseline",
        "file": MODEL_DIR / "hog_knn.joblib",
        "desc": "手工 HOG 特征 + K 近邻分类器（B07 核心任务基线）",
    },
    "svm": {
        "name": "HOG + SVM",
        "kind": "baseline",
        "file": MODEL_DIR / "hog_svm.joblib",
        "desc": "手工 HOG 特征 + RBF 核支持向量机（B07 核心任务基线）",
    },
    "cnn": {
        "name": "轻量 CNN (Keras)",
        "kind": "deep",
        "file": MODEL_DIR / "cnn_mnist.weights.h5",
        "desc": "Keras 轻量卷积网络，作为传统特征基线的对照（B07 提高任务）",
    },
}


def classifier_available(key: str) -> bool:
    meta = CLASSIFIERS.get(key)
    return bool(meta and Path(meta["file"]).exists())
