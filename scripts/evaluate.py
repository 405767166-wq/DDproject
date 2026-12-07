"""实验评估：测试集指标、混淆矩阵、噪声/几何鲁棒性、多字符整串识别。

对应 B07 实验评价任务：规范划分训练/验证/测试集，报告准确率、混淆矩阵，
并测试风格或噪声变化；同时按“实施边界”要求单独验证多字符分割流程。

用法：
    python scripts/evaluate.py                 # 全部评估（默认每个条件 2000 样本）
    python scripts/evaluate.py --subset 1000
"""
from __future__ import annotations

import argparse
import csv
import io
import json
import sys
import time
from pathlib import Path

import numpy as np
from PIL import Image
from scipy import ndimage
from sklearn.metrics import accuracy_score, confusion_matrix

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from app.config import CLASSIFIERS, DEFAULT_PARAMS, RESULT_DIR  # noqa: E402
from app.core.mnist import load_split, to_float  # noqa: E402
from app.core.models import available_classifiers, get_classifier  # noqa: E402
from app.core.pipeline import recognize  # noqa: E402

SAMPLE_DIR = RESULT_DIR / "samples"


# ---------------------------------------------------------------------------
# 扰动函数：模拟“风格或噪声变化”
# ---------------------------------------------------------------------------
def add_gaussian(images: np.ndarray, sigma: float, seed: int = 0) -> np.ndarray:
    rng = np.random.default_rng(seed)
    noisy = images + rng.normal(0, sigma, images.shape)
    return np.clip(noisy, 0.0, 1.0)


def add_salt_pepper(images: np.ndarray, amount: float, seed: int = 0) -> np.ndarray:
    rng = np.random.default_rng(seed)
    out = images.copy()
    for i in range(len(out)):
        n = int(amount * out[i].size)
        idx = rng.choice(out[i].size, n, replace=False)
        out[i].flat[idx[: n // 2]] = 1.0   # 盐
        out[i].flat[idx[n // 2:]] = 0.0    # 椒
    return out


def rotate(images: np.ndarray, angle: float) -> np.ndarray:
    return np.stack([ndimage.rotate(im, angle, reshape=False, order=1)
                     for im in images]).clip(0, 1)


def translate(images: np.ndarray, shift: int) -> np.ndarray:
    return np.stack([ndimage.shift(im, (shift, shift), order=1,
                                   mode="constant", cval=0.0) for im in images])


def scale(images: np.ndarray, factor: float) -> np.ndarray:
    out = []
    for im in images:
        pil = Image.fromarray((im * 255).astype(np.uint8), mode="L").resize(
            (max(1, int(28 * factor)),) * 2, Image.BILINEAR)
        canvas = np.zeros((28, 28), dtype=np.float32)
        arr = np.asarray(pil, dtype=np.float32) / 255.0
        h, w = arr.shape
        y0, x0 = (28 - h) // 2, (28 - w) // 2
        canvas[y0:y0 + h, x0:x0 + w] = arr
        out.append(canvas)
    return np.stack(out)


CONDITIONS = {
    "干净测试集": lambda x: x,
    "高斯噪声 σ=0.1": lambda x: add_gaussian(x, 0.10),
    "高斯噪声 σ=0.2": lambda x: add_gaussian(x, 0.20),
    "高斯噪声 σ=0.3": lambda x: add_gaussian(x, 0.30),
    "椒盐噪声 5%": lambda x: add_salt_pepper(x, 0.05),
    "椒盐噪声 10%": lambda x: add_salt_pepper(x, 0.10),
    "旋转 +10°": lambda x: rotate(x, 10),
    "旋转 -10°": lambda x: rotate(x, -10),
    "平移 2 像素": lambda x: translate(x, 2),
    "缩放 0.8": lambda x: scale(x, 0.8),
}


def predict_batch(clf_key: str, images_float: np.ndarray) -> np.ndarray:
    clf = get_classifier(clf_key)
    preds = []
    for i in range(0, len(images_float), 256):
        batch = images_float[i:i + 256]
        preds.append(clf.predict_proba(batch).argmax(axis=1))
    return np.concatenate(preds)


# ---------------------------------------------------------------------------
# 多字符整串识别（合成白底黑字图像，走真实预处理+分割+识别链路）
# ---------------------------------------------------------------------------
def evaluate_multidigit(n_images: int = 60, seed: int = 7) -> dict:
    from app.core.synth import make_digit_strip

    images_u8, labels = load_split("test")
    rng = np.random.default_rng(seed)
    SAMPLE_DIR.mkdir(parents=True, exist_ok=True)
    out: dict[str, dict] = {}

    for key in ["knn", "svm", "cnn"]:
        if not any(c["key"] == key and c["available"] for c in available_classifiers()):
            continue
        digit_ok = digit_total = seq_ok = 0
        examples = []
        for k in range(n_images):
            png, truth = make_digit_strip(images_u8, labels, rng)
            try:
                res = recognize(png, {**DEFAULT_PARAMS, "classifier": key})
                pred = res.sequence
            except Exception as exc:  # noqa: BLE001
                pred = f"<错误: {exc}>"
            digit_total += len(truth)
            digit_ok += sum(1 for a, b in zip(pred, truth) if a == b)
            if pred == truth:
                seq_ok += 1
            if k < 3:
                path = SAMPLE_DIR / f"multidigit_{key}_{k + 1}.png"
                path.write_bytes(png)
                examples.append({"file": path.name, "truth": truth, "pred": pred})
        out[key] = {
            "test_images": n_images,
            "digit_accuracy": round(digit_ok / max(1, digit_total), 4),
            "sequence_accuracy": round(seq_ok / max(1, n_images), 4),
            "note": "序列准确率要求每一位且位数完全一致；数字准确率按位统计",
            "examples": examples,
        }
        print(f"[多字符] {CLASSIFIERS[key]['name']}: "
              f"按位准确率 {out[key]['digit_accuracy']:.4f}，"
              f"整串准确率 {out[key]['sequence_accuracy']:.4f}")
    return out


def write_confusion_csv(name: str, cm: list[list[int]]) -> Path:
    path = RESULT_DIR / f"confusion_{name}.csv"
    with path.open("w", newline="", encoding="utf-8-sig") as f:
        writer = csv.writer(f)
        writer.writerow(["真实\\预测"] + list(range(10)))
        for i, row in enumerate(cm):
            writer.writerow([i] + row)
    return path


def main() -> int:
    parser = argparse.ArgumentParser(description="评估三种分类器")
    parser.add_argument("--subset", type=int, default=2000,
                        help="鲁棒性实验中每种条件使用的样本数")
    parser.add_argument("--multi", type=int, default=60,
                        help="多字符整串实验的图像数量")
    args = parser.parse_args()

    x_test_u8, y_test = load_split("test")
    x_test = to_float(x_test_u8)

    results = {
        "dataset": {
            "train_size": 50000, "val_size": 10000, "test_size": int(len(x_test)),
            "split_note": "MNIST 官方 60000 训练集按 5:1 划分 train/val，官方 10000 测试集仅用于最终评估",
        },
        "test_metrics": {},
        "robustness": {},
        "multidigit": {},
    }

    avail = [c["key"] for c in available_classifiers() if c["available"]]
    print(f"[评估] 可用分类器: {avail}")
    if not avail:
        print("[错误] 没有可用模型，请先运行训练脚本")
        return 1

    # 1) 测试集总体指标
    for key in avail:
        t0 = time.perf_counter()
        pred = predict_batch(key, x_test)
        elapsed = time.perf_counter() - t0
        acc = float(accuracy_score(y_test, pred))
        cm = confusion_matrix(y_test, pred, labels=list(range(10))).tolist()
        per_class = [round(float(cm[i][i] / max(1, sum(cm[i]))), 4) for i in range(10)]
        results["test_metrics"][key] = {
            "name": CLASSIFIERS[key]["name"],
            "accuracy": round(acc, 4),
            "per_class_accuracy": per_class,
            "confusion_matrix": cm,
            "ms_per_sample": round(elapsed / len(x_test) * 1000, 3),
        }
        write_confusion_csv(key, cm)
        print(f"[测试集] {CLASSIFIERS[key]['name']}: 准确率 {acc:.4f}，"
              f"{results['test_metrics'][key]['ms_per_sample']:.3f} ms/样本")

    # 2) 鲁棒性（固定子集，保证不同分类器可比）
    rng = np.random.default_rng(123)
    sub = rng.permutation(len(x_test))[: args.subset]
    x_sub, y_sub = x_test[sub], y_test[sub]
    for cond_name, fn in CONDITIONS.items():
        perturbed = fn(x_sub)
        row = {}
        for key in avail:
            pred = predict_batch(key, perturbed)
            row[key] = round(float(accuracy_score(y_sub, pred)), 4)
        results["robustness"][cond_name] = row
        print(f"[鲁棒性] {cond_name}: " + "，".join(f"{k}={v:.4f}" for k, v in row.items())
              + f"（子集 {len(x_sub)} 张）")

    # 3) 多字符整串
    results["multidigit"] = evaluate_multidigit(args.multi)

    out = RESULT_DIR / "evaluation.json"
    out.write_text(json.dumps(results, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"[完成] 评估结果写入 {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
