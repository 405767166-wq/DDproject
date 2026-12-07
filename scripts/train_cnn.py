"""训练轻量 CNN（Keras 3 + TensorFlow 后端）。

对应 B07 提高任务：轻量级 CNN 对比。

用法：
    python scripts/train_cnn.py                 # 默认 8 个 epoch
    python scripts/train_cnn.py --epochs 5

权重保存为 models/cnn_mnist.weights.h5，推理时由 app/core/cnn.py 重建结构后加载。
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from app.config import MODEL_DIR, RESULT_DIR  # noqa: E402
from app.core.mnist import load_split, load_train_val, to_float  # noqa: E402

WEIGHTS_PATH = MODEL_DIR / "cnn_mnist.weights.h5"


def main() -> int:
    parser = argparse.ArgumentParser(description="训练 Keras 轻量 CNN")
    parser.add_argument("--epochs", type=int, default=8)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--no-augment", action="store_true", help="关闭训练期数据增强")
    args = parser.parse_args()

    from tensorflow import keras  # 延迟导入，--help 时无需加载 TF

    from app.core.cnn import build_model

    print(f"[Keras] 版本 {keras.__version__}，后端 {keras.backend.backend()}", flush=True)
    (x_tr, y_tr), (x_val, y_val) = load_train_val()
    x_tr_f = to_float(x_tr)[..., None]
    x_val_f = to_float(x_val)[..., None]
    x_test, y_test = load_split("test")
    x_test_f = to_float(x_test)[..., None]
    print(f"[数据] 训练 {len(x_tr)} / 验证 {len(x_val)} / 测试 {len(x_test)}", flush=True)

    model = build_model(keras, augment=not args.no_augment)
    model.summary(line_length=84, print_fn=lambda s: print(s, flush=True))

    callbacks = [
        keras.callbacks.EarlyStopping(
            monitor="val_accuracy", patience=3, restore_best_weights=True, verbose=1),
        keras.callbacks.ReduceLROnPlateau(
            monitor="val_loss", factor=0.5, patience=1, min_lr=1e-5, verbose=1),
    ]

    t0 = time.perf_counter()
    history = model.fit(
        x_tr_f, y_tr,
        validation_data=(x_val_f, y_val),
        epochs=args.epochs,
        batch_size=args.batch_size,
        callbacks=callbacks,
        verbose=2,
    )
    train_s = time.perf_counter() - t0

    best_val = max(history.history.get("val_accuracy", [0.0]))
    model.save_weights(str(WEIGHTS_PATH))
    size_kb = WEIGHTS_PATH.stat().st_size / 1024
    print(f"[保存] 权重 → {WEIGHTS_PATH}（{size_kb:.0f} KB，最佳验证准确率 {best_val:.4f}）",
          flush=True)

    test_loss, test_acc = model.evaluate(x_test_f, y_test, verbose=0)
    t1 = time.perf_counter()
    pred = model.predict(x_test_f, verbose=0).argmax(axis=1)
    infer_s = time.perf_counter() - t1

    from sklearn.metrics import confusion_matrix

    cm = confusion_matrix(y_test, pred, labels=list(range(10))).tolist()
    metrics = {
        "test_accuracy": round(float(test_acc), 4),
        "test_loss": round(float(test_loss), 4),
        "best_val_accuracy": round(float(best_val), 4),
        "train_seconds": round(train_s, 1),
        "predict_seconds": round(infer_s, 2),
        "ms_per_sample": round(infer_s / len(x_test) * 1000, 3),
        "epochs_run": len(history.history.get("loss", [])),
        "batch_size": args.batch_size,
        "params": int(model.count_params()),
        "augment": not args.no_augment,
        "history": {k: [round(float(v), 4) for v in vals]
                    for k, vals in history.history.items()},
        "confusion_matrix": cm,
        "weights_file": WEIGHTS_PATH.name,
    }
    out = RESULT_DIR / "cnn_metrics.json"
    out.write_text(json.dumps(metrics, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"[完成] 测试集准确率 {metrics['test_accuracy']:.4f}，"
          f"参数 {metrics['params']}，训练 {train_s / 60:.1f} 分钟", flush=True)
    print(f"[完成] 指标 → {out}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
