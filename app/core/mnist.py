"""MNIST 数据集加载（自带多镜像下载与本地缓存，避免依赖 keras 的下载源）。"""
from __future__ import annotations

import gzip
import struct
import urllib.request
from pathlib import Path

import numpy as np

from app.config import MNIST_DIR

# 多个公开镜像，按顺序尝试
MIRRORS = [
    "https://storage.googleapis.com/cvdf-datasets/mnist/",
    "https://ossci-datasets.s3.amazonaws.com/mnist/",
    "https://raw.githubusercontent.com/fgnt/mnist/master/",
]

FILES = {
    "train_images": "train-images-idx3-ubyte.gz",
    "train_labels": "train-labels-idx1-ubyte.gz",
    "test_images": "t10k-images-idx3-ubyte.gz",
    "test_labels": "t10k-labels-idx1-ubyte.gz",
}


def _download(name: str, url_name: str) -> Path:
    """下载单个文件到缓存目录，失败则尝试下一个镜像。"""
    MNIST_DIR.mkdir(parents=True, exist_ok=True)
    target = MNIST_DIR / url_name
    if target.exists() and target.stat().st_size > 0:
        return target
    last_err: Exception | None = None
    for mirror in MIRRORS:
        url = mirror + url_name
        try:
            req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
            data = urllib.request.urlopen(req, timeout=120).read()
            if len(data) < 1000:
                raise ValueError(f"文件过小（{len(data)} 字节）")
            target.write_bytes(data)
            print(f"  [下载] {url_name} ← {mirror} ({len(data) / 1024:.0f} KB)")
            return target
        except Exception as exc:  # noqa: BLE001
            last_err = exc
            print(f"  [跳过] {mirror}：{exc}")
    raise RuntimeError(f"MNIST 文件 {url_name} 下载失败：{last_err}")


def _parse_images(path: Path) -> np.ndarray:
    with gzip.open(path, "rb") as f:
        magic, n, rows, cols = struct.unpack(">IIII", f.read(16))
        if magic != 2051:
            raise ValueError(f"{path.name} 不是合法的 MNIST 图像文件（magic={magic}）")
        buf = f.read(n * rows * cols)
    return np.frombuffer(buf, dtype=np.uint8).reshape(n, rows, cols)


def _parse_labels(path: Path) -> np.ndarray:
    with gzip.open(path, "rb") as f:
        magic, n = struct.unpack(">II", f.read(8))
        if magic != 2049:
            raise ValueError(f"{path.name} 不是合法的 MNIST 标签文件（magic={magic}）")
        buf = f.read(n)
    return np.frombuffer(buf, dtype=np.uint8).copy()


def _load_cached(key: str) -> np.ndarray | None:
    cache = MNIST_DIR / f"{key}.npy"
    if cache.exists():
        return np.load(cache)
    return None


def _save_cache(key: str, arr: np.ndarray) -> None:
    np.save(MNIST_DIR / f"{key}.npy", arr)


def load_split(split: str = "train") -> tuple[np.ndarray, np.ndarray]:
    """加载 MNIST，返回 (images uint8 (N,28,28), labels uint8 (N,))。"""
    img_key, lbl_key = f"{split}_images", f"{split}_labels"
    images, labels = _load_cached(img_key), _load_cached(lbl_key)
    if images is not None and labels is not None:
        return images, labels

    print(f"[MNIST] 准备 {split} 数据…")
    images = _parse_images(_download(img_key, FILES[img_key]))
    labels = _parse_labels(_download(lbl_key, FILES[lbl_key]))
    _save_cache(img_key, images)
    _save_cache(lbl_key, labels)
    print(f"[MNIST] {split}: {images.shape[0]} 张，标签 {labels.min()}~{labels.max()}")
    return images, labels


def load_train_val(val_size: int = 10000, seed: int = 42) -> tuple[
    tuple[np.ndarray, np.ndarray], tuple[np.ndarray, np.ndarray]
]:
    """把官方训练集切成 train / val，用于训练期选型（测试集保持独立）。"""
    images, labels = load_split("train")
    rng = np.random.default_rng(seed)
    idx = rng.permutation(len(images))
    val_idx, train_idx = idx[:val_size], idx[val_size:]
    return (images[train_idx], labels[train_idx]), (images[val_idx], labels[val_idx])


def to_float(images: np.ndarray) -> np.ndarray:
    """uint8 → 0~1 浮点。"""
    return images.astype(np.float32) / 255.0
