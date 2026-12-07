"""一键复现流水线：下载数据 → 训练基线 → 训练 CNN → 完整评估。

用法：
    python scripts/prepare_all.py                # 全部执行
    python scripts/prepare_all.py --skip-cnn     # 跳过 CNN（只跑传统基线）
    python scripts/prepare_all.py --quick        # 少量 epoch / 小样本，快速验证环境

注意：每步都可以单独运行，脚本只是按顺序调用它们。
"""
from __future__ import annotations

import argparse
import subprocess
import sys
import time
from pathlib import Path

BASE = Path(__file__).resolve().parent.parent
PY = sys.executable


def run(cmd: list[str], title: str) -> None:
    print(f"\n{'=' * 70}\n[步骤] {title}\n{'=' * 70}", flush=True)
    print("$ " + " ".join(cmd), flush=True)
    t0 = time.time()
    result = subprocess.run(cmd, cwd=str(BASE))
    if result.returncode != 0:
        raise SystemExit(f"[失败] {title} 返回码 {result.returncode}")
    print(f"[完成] {title}，耗时 {time.time() - t0:.1f}s", flush=True)


def main() -> int:
    parser = argparse.ArgumentParser(description="一键复现训练与评估流程")
    parser.add_argument("--skip-cnn", action="store_true", help="跳过 CNN 训练")
    parser.add_argument("--skip-baselines", action="store_true", help="跳过传统基线训练")
    parser.add_argument("--quick", action="store_true", help="快速模式（少 epoch、少样本）")
    args = parser.parse_args()

    epochs = "2" if args.quick else "8"
    svm_size = "5000" if args.quick else "20000"
    subset = "500" if args.quick else "2000"
    multi = "10" if args.quick else "60"

    run([PY, "-c",
         "import sys; sys.path.insert(0, '.'); "
         "from app.core.mnist import load_split; "
         "load_split('train'); load_split('test'); print('[数据] MNIST 已就绪')"],
        "下载并缓存 MNIST")

    if not args.skip_baselines:
        run([PY, "scripts/train_baselines.py", "--svm-train-size", svm_size],
            "训练 HOG+KNN / HOG+SVM 基线")

    if not args.skip_cnn:
        run([PY, "scripts/train_cnn.py", "--epochs", epochs], "训练 Keras 轻量 CNN")

    run([PY, "scripts/make_samples.py", "--count", "8"], "生成演示示例图")

    run([PY, "scripts/evaluate.py", "--subset", subset, "--multi", multi],
        "完整评估（准确率 / 混淆矩阵 / 鲁棒性 / 多字符）")

    print("\n[全部完成] 运行 `python run.py --open` 启动 Web 系统", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
