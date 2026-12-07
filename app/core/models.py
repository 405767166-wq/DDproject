"""分类器加载与推理：HOG+KNN、HOG+SVM（传统基线）与 Keras CNN（对照）。

对应 B07 核心任务（3）与提高任务（轻量级 CNN 对比）。
"""
from __future__ import annotations

import threading
from typing import Iterable

import numpy as np

from app.config import CLASSIFIERS, classifier_available
from app.core.features import hog_features

_CACHE: dict[str, "DigitClassifier"] = {}
_FAILED: dict[str, str] = {}      # 记录加载失败的分类器，供 /api/config 如实上报
_LOCK = threading.Lock()


class DigitClassifier:
    """分类器统一接口：输入一批 28x28 归一化图像，输出 (N,10) 概率。"""

    key: str

    def __init__(self, key: str):
        self.key = key
        self.meta = CLASSIFIERS[key]

    @property
    def name(self) -> str:
        return self.meta["name"]

    def predict_proba(self, batch: np.ndarray) -> np.ndarray:  # pragma: no cover
        raise NotImplementedError


class SklearnClassifier(DigitClassifier):
    """HOG 特征 + sklearn 分类器（KNN / SVM）。"""

    def __init__(self, key: str):
        super().__init__(key)
        import joblib  # 延迟导入，加快无关接口的启动速度

        bundle = joblib.load(self.meta["file"])
        self.model = bundle["model"]
        self.hog_params = bundle.get("hog_params")
        self.scaler = bundle.get("scaler")

    def predict_proba(self, batch: np.ndarray) -> np.ndarray:
        feats = np.stack([hog_features(img, self.hog_params) for img in batch])
        if self.scaler is not None:
            feats = self.scaler.transform(feats)
        if hasattr(self.model, "predict_proba"):
            proba = self.model.predict_proba(feats)
        else:  # 例如 SVC(probability=False)：用 one-vs-rest 决策函数近似置信度
            decision = self.model.decision_function(feats)
            e = np.exp(decision - decision.max(axis=1, keepdims=True))
            proba = e / e.sum(axis=1, keepdims=True)
        return _align_classes(np.asarray(proba, dtype=np.float32),
                              getattr(self.model, "classes_", None))


class KerasClassifier(DigitClassifier):
    """Keras 轻量 CNN：由 app/core/cnn.py 重建结构后加载权重。

    只保存权重而不是整模型（.keras 打包格式在受限环境下写 zip 会失败），
    结构定义与训练脚本共用同一份代码，避免版本漂移。
    """

    def __init__(self, key: str):
        super().__init__(key)
        from tensorflow import keras

        from app.core.cnn import build_model

        self.model = build_model(keras, augment=True)
        self.model.load_weights(str(self.meta["file"]))

    def predict_proba(self, batch: np.ndarray) -> np.ndarray:
        x = batch.reshape((-1, 28, 28, 1)).astype(np.float32)
        return np.asarray(self.model.predict(x, verbose=0), dtype=np.float32)


def _align_classes(proba: np.ndarray, classes: Iterable[int] | None) -> np.ndarray:
    """把只有部分类别的概率矩阵补齐成 10 列（0~9）。"""
    if classes is None:
        return proba
    classes = np.asarray(list(classes))
    if proba.shape[1] == 10 and (classes == np.arange(10)).all():
        return proba
    out = np.zeros((proba.shape[0], 10), dtype=np.float32)
    out[:, classes.astype(int)] = proba
    return out


def get_classifier(key: str) -> DigitClassifier:
    """按需加载并缓存分类器实例。"""
    key = (key or "svm").lower()
    if key not in CLASSIFIERS:
        raise ValueError(f"未知分类器: {key}")
    if not classifier_available(key):
        raise FileNotFoundError(
            f"分类器 {key} 的模型文件不存在：{CLASSIFIERS[key]['file']}，"
            f"请先运行 scripts/train_baselines.py 或 scripts/train_cnn.py"
        )
    with _LOCK:
        if key in _CACHE:
            return _CACHE[key]
        cls = KerasClassifier if CLASSIFIERS[key]["kind"] == "deep" else SklearnClassifier
        try:
            inst = cls(key)
        except Exception as exc:  # noqa: BLE001 - 记录失败原因，避免反复重试拖慢接口
            _FAILED[key] = f"{exc.__class__.__name__}: {exc}"
            raise RuntimeError(
                f"分类器 {CLASSIFIERS[key]['name']} 加载失败：{exc}。"
                f"若是训练尚未完成，请等训练结束后再试") from exc
        _FAILED.pop(key, None)
        _CACHE[key] = inst
        return inst


def available_classifiers() -> list[dict]:
    """返回分类器状态，供前端下拉框使用（包含加载失败原因）。"""
    out = []
    for key, meta in CLASSIFIERS.items():
        exists = classifier_available(key)
        error = _FAILED.get(key)
        out.append({
            "key": key,
            "name": meta["name"],
            "kind": meta["kind"],
            "desc": meta["desc"],
            "available": exists and error is None,
            "error": error or (None if exists else "模型文件不存在"),
        })
    return out


def warmup(keys: Iterable[str] | None = None) -> dict[str, str]:
    """预加载指定分类器（服务启动时调用），返回加载状态。"""
    status = {}
    for key in (keys or CLASSIFIERS.keys()):
        try:
            get_classifier(key)
            status[key] = "loaded"
        except Exception as exc:  # noqa: BLE001 - 启动阶段只汇报，不阻断服务
            status[key] = f"unavailable: {exc}"[:160]
    return status
