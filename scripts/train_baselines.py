"""训练传统特征基线：HOG + KNN、HOG + SVM。

用法：
    python scripts/train_baselines.py                # 训练两种基线
    python scripts/train_baselines.py --only svm     # 只训练 SVM
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import joblib
import numpy as np
from sklearn.metrics import accuracy_score, confusion_matrix
from sklearn.neighbors import KNeighborsClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from app.config import HOG_PARAMS, MODEL_DIR, RESULT_DIR  # noqa: E402
from app.core.features import hog_feature_matrix  # noqa: E402
from app.core.mnist import load_train_val, to_float  # noqa: E402


def build_features(images: np.ndarray, tag: str) -> np.ndarray:
    t0 = time.perf_counter()
    feats = hog_feature_matrix(to_float(images), HOG_PARAMS)
    print(f"  [HOG] {tag}: {feats.shape[0]} 样本 × {feats.shape[1]} 维，"
          f"耗时 {time.perf_counter() - t0:.1f}s")
    return feats


def evaluate(model, scaler, x_val, y_val) -> dict:
    t0 = time.perf_counter()
    pred = model.predict(scaler.transform(x_val) if scaler else x_val)
    infer_s = time.perf_counter() - t0
    acc = float(accuracy_score(y_val, pred))
    cm = confusion_matrix(y_val, pred, labels=list(range(10)))
    return {
        "val_accuracy": round(acc, 4),
        "confusion_matrix": cm.tolist(),
        "predict_seconds": round(infer_s, 2),
        "ms_per_sample": round(infer_s / len(x_val) * 1000, 3),
    }


def train_knn(x_train, y_train, x_val, y_val) -> dict:
    print("[KNN] 训练中（k=3，距离加权）…")
    t0 = time.perf_counter()
    model = KNeighborsClassifier(n_neighbors=3, weights="distance", n_jobs=-1)
    model.fit(x_train, y_train)
    fit_s = time.perf_counter() - t0
    metrics = evaluate(model, None, x_val, y_val)
    metrics.update({"fit_seconds": round(fit_s, 2), "train_size": int(len(x_train)),
                    "params": {"n_neighbors": 3, "weights": "distance"}})
    joblib.dump({"model": model, "hog_params": HOG_PARAMS, "scaler": None},
                MODEL_DIR / "hog_knn.joblib", compress=3)
    print(f"[KNN] 验证集准确率 {metrics['val_accuracy']:.4f}，"
          f"训练 {fit_s:.1f}s，预测 {metrics['ms_per_sample']:.3f} ms/样本")
    return metrics


def train_svm(x_train, y_train, x_val, y_val, max_train: int = 20000) -> dict:
    """RBF 核 SVM。为控制 CPU 训练时间，默认只用前 20000 个样本。"""
    if len(x_train) > max_train:
        rng = np.random.default_rng(0)
        idx = rng.permutation(len(x_train))[:max_train]
        x_train, y_train = x_train[idx], y_train[idx]
        print(f"[SVM] 为控制训练时间，抽取 {max_train} 个训练样本")
    print("[SVM] 训练中（RBF 核，C=10，gamma=scale，启用概率校准）…")
    # 特征标准化对 RBF 核 SVM 有明显帮助
    scaler = StandardScaler().fit(x_train)
    t0 = time.perf_counter()
    # probability=True 会做额外的 Platt 校准（内部交叉验证），训练变慢，
    # 但界面上展示的置信度才是真正校准过的概率，而不是决策函数的近似。
    model = SVC(C=10.0, kernel="rbf", gamma="scale", cache_size=1000,
                probability=True, random_state=0)
    model.fit(scaler.transform(x_train), y_train)
    fit_s = time.perf_counter() - t0
    metrics = evaluate(model, scaler, x_val, y_val)
    metrics.update({"fit_seconds": round(fit_s, 2), "train_size": int(len(x_train)),
                    "params": {"C": 10.0, "kernel": "rbf", "gamma": "scale",
                               "probability": True}})
    joblib.dump({"model": model, "hog_params": HOG_PARAMS, "scaler": scaler},
                MODEL_DIR / "hog_svm.joblib", compress=3)
    print(f"[SVM] 验证集准确率 {metrics['val_accuracy']:.4f}，"
          f"训练 {fit_s:.1f}s，预测 {metrics['ms_per_sample']:.3f} ms/样本")
    return metrics


def main() -> int:
    parser = argparse.ArgumentParser(description="训练 HOG+KNN / HOG+SVM 基线")
    parser.add_argument("--only", choices=["knn", "svm"], default=None)
    parser.add_argument("--svm-train-size", type=int, default=20000)
    args = parser.parse_args()

    (x_tr, y_tr), (x_val, y_val) = load_train_val()
    print(f"[数据] 训练 {len(x_tr)}，验证 {len(x_val)}（MNIST 官方测试集留作最终评估）")

    x_tr_f = build_features(x_tr, "train")
    x_val_f = build_features(x_val, "val")

    results: dict[str, dict] = {}
    if args.only in (None, "knn"):
        results["knn"] = train_knn(x_tr_f, y_tr, x_val_f, y_val)
    if args.only in (None, "svm"):
        results["svm"] = train_svm(x_tr_f, y_tr, x_val_f, y_val, args.svm_train_size)

    out = RESULT_DIR / "baselines_metrics.json"
    existing = json.loads(out.read_text("utf-8")) if out.exists() else {}
    existing.update({k: {"hog_params_str": str(HOG_PARAMS), **v} for k, v in results.items()})
    out.write_text(json.dumps(existing, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"[完成] 指标已写入 {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
