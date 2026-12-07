"""生成少量“多字符整串”示例图，供界面「示例图像」与现场演示使用。

用法：
    python scripts/make_samples.py --count 8
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import numpy as np  # noqa: E402

from app.core.mnist import load_split  # noqa: E402
from app.core.synth import make_digit_strip  # noqa: E402
from evaluate import SAMPLE_DIR  # noqa: E402


def main() -> int:
    parser = argparse.ArgumentParser(description="生成多字符示例图")
    parser.add_argument("--count", type=int, default=8)
    parser.add_argument("--seed", type=int, default=2024)
    args = parser.parse_args()

    images, labels = load_split("test")
    rng = np.random.default_rng(args.seed)
    SAMPLE_DIR.mkdir(parents=True, exist_ok=True)

    names = []
    for i in range(args.count):
        png, truth = make_digit_strip(images, labels, rng)
        path = SAMPLE_DIR / f"demo_{i + 1:02d}_{truth}.png"
        path.write_bytes(png)
        names.append(path.name)
        print(f"  生成 {path.relative_to(SAMPLE_DIR.parent.parent)}  真值={truth}")
    print(f"[完成] 共 {len(names)} 张示例图 → {SAMPLE_DIR}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
