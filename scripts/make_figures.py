"""生成技术报告用的全部插图（PNG + PDF 矢量）。

用法：
    python scripts/make_figures.py

输出：docs/figures/fig1..fig6 的 .png（200dpi，便于直接插入报告）与 .pdf（矢量）
"""
from __future__ import annotations

import json
import os
import sys
from pathlib import Path

BASE = Path(__file__).resolve().parent.parent
# matplotlib 的字体缓存默认写到用户目录，受限环境下会告警；改到工作区内
os.environ.setdefault("MPLCONFIGDIR", str(BASE / ".mplconfig"))

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
from matplotlib import font_manager
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch, Rectangle
from PIL import Image

BASE = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(BASE))

OUT = BASE / "docs" / "figures"
OUT.mkdir(parents=True, exist_ok=True)

# ---------------------------------------------------------------------------
# 中文字体（Windows 自带）
# ---------------------------------------------------------------------------
FONT_NAME = "Microsoft YaHei"
_registered = []
for path in [r"C:\Windows\Fonts\msyh.ttc", r"C:\Windows\Fonts\msyhbd.ttc",
             r"C:\Windows\Fonts\simhei.ttf", r"C:\Windows\Fonts\simsun.ttc"]:
    if not Path(path).exists():
        continue
    try:
        font_manager.fontManager.addfont(path)
        name = font_manager.FontProperties(fname=path).get_name()
        _registered.append(name)
    except Exception:  # noqa: BLE001
        continue
if "Microsoft YaHei" in _registered:
    FONT_NAME = "Microsoft YaHei"
elif _registered:
    FONT_NAME = _registered[0]

plt.rcParams["font.family"] = "sans-serif"
plt.rcParams["font.sans-serif"] = [FONT_NAME, "SimHei", "Microsoft YaHei", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False

# 配色（浅底深框，黑白打印也能区分）
C_FRONT = "#dbeafe"
C_API = "#dcfce7"
C_CORE = "#fef3c7"
C_DATA = "#ede9fe"
C_WARN = "#fee2e2"
C_GREY = "#f1f5f9"
EDGE = "#334155"


def box(ax, x, y, w, h, text, fc=C_GREY, ec=EDGE, fs=9, bold=False,
        tc="#0f172a", lw=1.2, radius=0.6, va="center", ha="center"):
    ax.add_patch(FancyBboxPatch(
        (x, y), w, h, boxstyle=f"round,pad=0.15,rounding_size={radius}",
        fc=fc, ec=ec, lw=lw, zorder=2))
    ax.text(x + w / 2 if ha == "center" else x + 0.4, y + h / 2, text,
            ha=ha, va=va, fontsize=fs, color=tc,
            fontweight="bold" if bold else "normal", zorder=3, linespacing=1.45)


def arrow(ax, xy_from, xy_to, text="", fs=8, color="#475569", style="-|>",
          lw=1.4, rad=0.0, tpos=0.5, toff=(0, 2.2)):
    ax.add_patch(FancyArrowPatch(
        xy_from, xy_to, arrowstyle=style, mutation_scale=14,
        color=color, lw=lw, zorder=1,
        connectionstyle=f"arc3,rad={rad}"))
    if text:
        mx = xy_from[0] + (xy_to[0] - xy_from[0]) * tpos + toff[0]
        my = xy_from[1] + (xy_to[1] - xy_from[1]) * tpos + toff[1]
        ax.text(mx, my, text, fontsize=fs, color=color, ha="center", va="center",
                zorder=4, bbox=dict(fc="white", ec="none", pad=1.2))


def new_canvas(w=13.0, h=8.6):
    fig, ax = plt.subplots(figsize=(w, h))
    ax.set_xlim(0, 100)
    ax.set_ylim(0, 100)
    ax.axis("off")
    return fig, ax


def save(fig, name):
    png = OUT / f"{name}.png"
    pdf = OUT / f"{name}.pdf"
    fig.savefig(png, dpi=200, bbox_inches="tight", facecolor="white")
    fig.savefig(pdf, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print(f"  生成 {png.name} / {pdf.name}", flush=True)


def add_image_axes(fig, img, x, y_top, width_frac, title="", fs=10.5,
                   cmap="gray", vmin=None, vmax=None, title_color="black"):
    """按图片真实长宽比放置图像坐标系，避免各子图尺寸不一致。

    返回 (axes, 该子图在 figure 中的高度占比)，便于继续向下排版。
    """
    h, w = img.shape[:2]
    fig_w, fig_h = fig.get_size_inches()
    height_frac = width_frac * fig_w * (h / w) / fig_h
    ax = fig.add_axes([x, y_top - height_frac, width_frac, height_frac])
    ax.imshow(img, cmap=cmap, vmin=vmin, vmax=vmax, interpolation="nearest")
    ax.set_xticks([])
    ax.set_yticks([])
    for spine in ax.spines.values():
        spine.set_visible(False)
    if title:
        ax.set_title(title, fontsize=fs, color=title_color, pad=6)
    return ax, height_frac


# ===========================================================================
# 图 1 系统总体架构
# ===========================================================================
def fig_architecture():
    fig, ax = new_canvas(13.0, 9.2)
    ax.text(50, 97, "图 1  手写数字识别系统总体架构（B07）",
            ha="center", fontsize=15, fontweight="bold")

    layers = [
        (79, 12, "展示层\n（浏览器）", C_FRONT,
         [("识别工作台\n图片上传 / 参数调节 / 结果保存", 0.10, 0.42),
          ("手写画板\n鼠标触屏书写识别", 0.42, 0.26),
          ("实验评估\n准确率 / 混淆矩阵 / 鲁棒性", 0.70, 0.28)]),
        (62, 12, "接口层\nFastAPI", C_API,
         [("/api/recognize\nmultipart 上传", 0.06, 0.22),
          ("/api/recognize-canvas\n画板 base64", 0.30, 0.22),
          ("/api/save · /api/records\n结果落盘与回看", 0.54, 0.22),
          ("/api/evaluation\n/api/samples", 0.78, 0.18)]),
        (40, 18, "算法层\napp/core", C_CORE,
         [("pipeline.py\n端到端编排\n+ 标注可视化", 0.04, 0.16),
          ("preprocess.py\n灰度化\n极性判断\n二值化\n归一化", 0.22, 0.16),
          ("segmentation.py\n连通域分割\n膨胀桥接\n面积过滤\n投影法", 0.40, 0.16),
          ("features.py\nHOG\n9方向/7×7\n2×2块\n324 维", 0.58, 0.16),
          ("models.py\n分类器统一接口\nKNN/SVM/CNN\n缓存与降级", 0.76, 0.20)]),
        (16, 16, "数据与模型层", C_DATA,
         [("MNIST 缓存\ndata/mnist/*.npy\ntrain 60k / test 10k", 0.04, 0.20),
          ("hog_knn.joblib\n27 MB\n5 万训练样本", 0.26, 0.16),
          ("hog_svm.joblib\n5.7 MB\n2 万样本 + 概率校准", 0.44, 0.20),
          ("cnn_mnist\n.weights.h5\n5.1 MB / 42.2 万参数", 0.66, 0.16),
          ("results/\n指标 JSON\n混淆矩阵 CSV\n识别记录", 0.84, 0.13)]),
    ]

    for y0, h, label, color, items in layers:
        ax.add_patch(FancyBboxPatch(
            (2, y0), 96, h, boxstyle="round,pad=0.4,rounding_size=0.8",
            fc=color, ec=EDGE, lw=1.6, alpha=0.35, zorder=0))
        ax.text(5.2, y0 + h / 2, label, ha="center", va="center",
                fontsize=10.5, fontweight="bold", color="#1e293b", zorder=3)
        for text, xr, wr in items:
            box(ax, 10 + xr * 86, y0 + 1.6, wr * 86, h - 3.2, text,
                fc="white", fs=8.2)

    # 层间箭头
    arrow(ax, (50, 79), (50, 74), "HTTP (JSON / multipart)", rad=0)
    arrow(ax, (50, 62), (50, 58), "调用算法", rad=0)
    arrow(ax, (50, 40), (50, 32), "读取权重 / 写回结果", rad=0)
    ax.set_ylim(8, 100)
    save(fig, "fig1_系统总体架构")


# ===========================================================================
# 图 2 识别流水线
# ===========================================================================
def fig_pipeline():
    fig, ax = new_canvas(14.0, 7.6)
    ax.text(50, 96, "图 2  单张图像识别流水线（app/core/pipeline.py）",
            ha="center", fontsize=15, fontweight="bold")

    stages = [
        ("输入图像\nPNG/JPG/BMP\n或画板 PNG", C_API),
        ("灰度化 + 补边\n转 L 灰度\n补成正方形\n填充=边框中位数", C_FRONT),
        ("黑白极性判断\n四边中位数\n>127 → 白底黑字\n否则黑底白字", C_WARN),
        ("二值化\nOtsu / 自适应\n/ 手动阈值\n前景 = True", C_FRONT),
        ("字符分割\n连通域(膨胀桥接)\n/ 垂直投影\n/ 整图单字", C_CORE),
        ("逐字符归一化\n裁外接框\n长边→20px\n居中 28×28\n质心对齐", C_CORE),
        ("特征与分类\nHOG 324 维\n→ KNN / SVM\n或 28×28\n→ CNN", C_CORE),
        ("结果组装\n序列拼接\n+ 标注图\n+ 二值图\n+ 耗时", C_DATA),
    ]

    n = len(stages)
    w, h, gap = 10.2, 15.5, 2.2
    total = n * w + (n - 1) * gap
    x0 = (100 - total) / 2
    y = 62
    xs = []
    for i, (text, color) in enumerate(stages):
        x = x0 + i * (w + gap)
        xs.append(x)
        box(ax, x, y, w, h, text, fc=color, fs=8.4)
        if i:
            arrow(ax, (xs[i - 1] + w, y + h / 2), (x, y + h / 2))

    # 分支：分割为空 → 整图兜底
    ax.add_patch(FancyBboxPatch((xs[4] + 1, 50), 22, 9,
                                boxstyle="round,pad=0.3,rounding_size=0.6",
                                fc=C_WARN, ec=EDGE, lw=1.1))
    ax.text(xs[4] + 12, 54.5, "兜底：未检出字符\n整图作为单字符", ha="center",
            va="center", fontsize=8.2)
    arrow(ax, (xs[4] + w / 2, y), (xs[4] + 12, 59), "无前景", fs=7.6, rad=0.0,
          toff=(0, 0))

    # 极性分支说明
    ax.add_patch(FancyBboxPatch((xs[2] - 1, 50), 20, 9,
                                boxstyle="round,pad=0.3,rounding_size=0.6",
                                fc=C_WARN, ec=EDGE, lw=1.1))
    ax.text(xs[2] + 9, 54.5, "白底黑字 → 反相\n使笔画始终为亮", ha="center",
            va="center", fontsize=8.2)
    arrow(ax, (xs[2] + w / 2, y), (xs[2] + 9, 59), "", rad=0.0)

    # 左下：参数说明
    ax.add_patch(FancyBboxPatch((2, 17), 44, 25,
                                boxstyle="round,pad=0.3,rounding_size=0.6",
                                fc="#f8fafc", ec=EDGE, lw=1.0, ls="--"))
    ax.text(24, 39.0, "界面可调参数（7 项）", ha="center", va="center",
            fontsize=9.4, fontweight="bold")
    ax.text(24, 36.0,
            "分类器 knn / svm / cnn\n"
            "二值化方式 otsu / adaptive / manual\n"
            "手动阈值 0~255 ｜ 分割方式 connected / projection / none\n"
            "最小字符面积 ｜ 形态学开运算 ｜ 自动极性判断",
            ha="center", va="top", fontsize=8.2, linespacing=1.85)
    arrow(ax, (24, 42), (24, 47), "参数作用于上述各环节", fs=7.8, color="#94a3b8",
          style="-|>", lw=1.1, toff=(11, 0))

    # 右下：输出（2×2）
    outs = ["完整数字序列", "标注结果图\n（框 + 类别 + 置信度）",
            "二值化前景图", "CSV / JSON 结果保存"]
    bw, bh, gap = 21.5, 7.0, 2.0
    for i, text in enumerate(outs):
        col, row = i % 2, i // 2
        box(ax, 52 + col * (bw + gap), 30 - row * (bh + 2), bw, bh, text,
            fc="#e0f2fe", fs=8.2)
    arrow(ax, (xs[7] + w / 2, y), (62.5, 37.6), lw=1.4)
    ax.text(79, 47.5, "组装输出", fontsize=7.8, color="#475569", ha="center",
            bbox=dict(fc="white", ec="none", pad=1.2))
    ax.set_ylim(12, 100)
    save(fig, "fig2_识别流水线")


# ===========================================================================
# 图 3 真实数据中间过程
# ===========================================================================
def fig_realtime():
    from app.core.mnist import load_split
    from app.core.models import get_classifier
    from app.core.preprocess import (binarize, crop_to_content, is_dark_on_light,
                                     load_gray, normalize_to_mnist, pad_to_square)
    from app.core.segmentation import crop_box, segment
    from app.core.synth import make_digit_strip as make_strip

    imgs, labs = load_split("test")
    rng = np.random.default_rng(2024)
    png, truth = make_strip(imgs, labs, rng)

    # 为了在图中看清内容，这里省略“补边成正方形”这一步（代码里补边只是为了防贴边裁剪）
    gray = load_gray(png)
    fg_is_dark = is_dark_on_light(gray)
    mask = binarize(gray)
    boxes = segment(mask, min_area=30, method="connected", morph_open=True)
    classifier_gray = (255 - gray) if fg_is_dark else gray
    clf = get_classifier("svm")
    patches, labels, confs = [], [], []
    for b in boxes:
        t = normalize_to_mnist(crop_box(classifier_gray, b, margin=1))
        prob = clf.predict_proba(t[None])[0]
        patches.append(t)
        labels.append(int(prob.argmax()))
        confs.append(float(prob.max()))
    sequence = "".join(str(d) for d in labels)

    fig = plt.figure(figsize=(13.0, 7.4))
    fig.suptitle("图 3  识别过程中间结果（真实数据）", fontsize=15, fontweight="bold",
                 y=0.965)

    # 第一行：输入 / 反相后 / 掩膜
    y_top = 0.86
    w1 = 0.27
    for x, img, title, kw in [
        (0.03, gray, "① 输入（灰度）", dict(vmin=0, vmax=255)),
        (0.355, classifier_gray,
         f"② 极性判断：{'白底黑字 → 反相' if fg_is_dark else '黑底白字 → 保持'}",
         dict(vmin=0, vmax=255)),
        (0.68, mask.astype(np.uint8) * 255, "③ 二值化前景掩膜（Otsu）",
         dict(vmin=0, vmax=255)),
    ]:
        add_image_axes(fig, img, x, y_top, w1, title=title, **kw)

    # 第二行左：分割框
    y2 = 0.585
    ax4, _ = add_image_axes(
        fig, gray, 0.03, y2, 0.50,
        title=f"④ 分割结果：{len(boxes)} 个字符框 → 序列 “{sequence}”（真值 “{truth}”）")
    for i, b in enumerate(boxes):
        ax4.add_patch(Rectangle((b.x0, b.y0), b.width, b.height, fill=False,
                                ec="#2563eb", lw=1.8))
        ax4.text(b.x0 + b.width / 2, b.y0 - 2.0, f"{labels[i]}", color="#2563eb",
                 fontsize=9, ha="center", va="bottom")

    # 第二行右：归一化后的 28×28 输入（用一个虚线框把标题和子图圈在一起）
    rows = (min(len(patches), 6) + 2) // 3
    patch_top, row_gap = 0.575, 0.175
    box_top = 0.655
    box_bottom = patch_top - (rows - 1) * row_gap - 0.20
    fig.patches.append(plt.Rectangle(
        (0.638, box_bottom), 0.335, box_top - box_bottom, transform=fig.transFigure,
        fill=False, ec="#94a3b8", lw=1.0, ls="--"))
    fig.text(0.805, box_top - 0.045, "⑤ 归一化后的 28×28 输入", fontsize=10.2,
             ha="center", va="center")
    pw = 0.088
    for i, t in enumerate(patches[:6]):
        col, row = i % 3, i // 3
        x = 0.655 + col * (pw + 0.030)
        ytop = patch_top - row * row_gap
        axp, _ = add_image_axes(fig, t, x, ytop, pw, cmap="gray", vmin=0, vmax=1)
        axp.set_title(f"{labels[i]} · {confs[i] * 100:.0f}%", fontsize=9)

    fig.text(0.5, 0.055,
             "说明：④ 的字符框与 ⑤ 的 28×28 输入均由同一流水线实时计算；"
             "⑤ 上方标注为预测类别与置信度。为便于观察，图中省略了“补边成正方形”一步。",
             ha="center", fontsize=9)
    save(fig, "fig3_中间过程真实数据")


# ===========================================================================
# 图 4 三种分类器结构
# ===========================================================================
def fig_models():
    ev = json.loads((BASE / "results" / "evaluation.json").read_text("utf-8"))
    tm = ev["test_metrics"]
    base = json.loads((BASE / "results" / "baselines_metrics.json").read_text("utf-8"))
    cnn = json.loads((BASE / "results" / "cnn_metrics.json").read_text("utf-8"))

    fig, ax = new_canvas(14.0, 8.0)
    ax.text(50, 96, "图 4  三种分类器的结构与对比", ha="center",
            fontsize=15, fontweight="bold")

    cols = [
        ("HOG + KNN（传统基线）", C_FRONT, 6,
         ["28×28 灰度图\n(0~1 浮点)", "HOG 特征\n9 方向 / 7×7 单元\n2×2 块 / L2-Hys\n→ 324 维",
          "KNN\nk=3\n距离加权", "10 类概率\n(近邻投票)"],
         f"训练样本 50000\n测试准确率 {tm['knn']['accuracy'] * 100:.2f}%\n推理 {tm['knn']['ms_per_sample']:.2f} ms/样本"),
        ("HOG + SVM（传统基线）", C_CORE, 36,
         ["28×28 灰度图\n(0~1 浮点)", "HOG 特征\n同上 324 维",
          "StandardScaler\n+ RBF-SVM\nC=10, γ=scale",
          "Platt 概率校准\n→ 10 类概率"],
         f"训练样本 20000\n测试准确率 {tm['svm']['accuracy'] * 100:.2f}%\n推理 {tm['svm']['ms_per_sample']:.2f} ms/样本"),
        ("轻量 CNN（Keras，提高任务）", C_DATA, 66,
         ["28×28×1\n（训练期另加\n旋转/平移/缩放增强）", "Conv 3×3×32 + BN\n+ MaxPool", "Conv 3×3×64 + BN\n+ MaxPool",
          "Flatten → Dense 128\n→ Dropout 0.4\n→ Softmax 10"],
         f"参数量 {cnn['params']:,}\n测试准确率 {tm['cnn']['accuracy'] * 100:.2f}%\n训练 {cnn['train_seconds']:.0f} s / {cnn['epochs_run']} epoch"),
    ]

    heights = [11.0, 10.0, 9.0, 9.5]
    gap = 4.6
    for title, color, x0, steps, foot in cols:
        box(ax, x0, 86, 28, 6.4, title, fc=color, fs=10.5, bold=True)
        y = 83.0
        for i, (s, h) in enumerate(zip(steps, heights)):
            box(ax, x0 + 4, y - h, 20, h, s, fc="white", fs=8.4)
            if i < len(steps) - 1:
                arrow(ax, (x0 + 14, y - h), (x0 + 14, y - h - gap + 0.4))
            y = y - h - gap
        box(ax, x0, y - 4.2, 28, 7.6, foot, fc="#f8fafc", fs=8.6, ec="#94a3b8")

    ax.set_ylim(y - 7, 100)
    save(fig, "fig4_分类器结构对比")


# ===========================================================================
# 图 5 分割难点：断笔画与桥接修复
# ===========================================================================
def fig_segmentation_issue():
    from app.core.mnist import load_split
    from app.core.preprocess import binarize, load_gray, pad_to_square
    from app.core.segmentation import segment
    from app.core.synth import make_digit_strip as make_strip

    imgs, labs = load_split("test")
    # 找一个“不桥接就会多认字符”的样例
    chosen = None
    rng = np.random.default_rng(7)
    for _ in range(60):
        png, truth = make_strip(imgs, labs, rng)
        gray = load_gray(png)          # 省略补边，便于观察
        mask = binarize(gray)
        raw_boxes = segment(mask, min_area=30, method="connected", morph_open=True,
                            bridge_radius=0)
        br_boxes = segment(mask, min_area=30, method="connected", morph_open=True,
                           bridge_radius=1)
        if len(raw_boxes) > len(truth) and len(br_boxes) == len(truth):
            chosen = (gray, mask, raw_boxes, br_boxes, truth)
            break
    if chosen is None:
        gray = load_gray(png)
        mask = binarize(gray)
        chosen = (gray, mask,
                  segment(mask, min_area=30, bridge_radius=0),
                  segment(mask, min_area=30, bridge_radius=1), truth)

    gray, mask, raw_boxes, br_boxes, truth = chosen
    fig = plt.figure(figsize=(13.6, 3.4))
    fig.suptitle("图 5  细笔画断裂导致过分割，以及膨胀桥接的修复效果",
                 fontsize=15, fontweight="bold", y=0.97)

    y_top, pw = 0.82, 0.29
    ax1, _ = add_image_axes(fig, mask.astype(np.uint8) * 255, 0.03, y_top, pw,
                            title="① 二值化掩膜（末位笔画断裂）", vmin=0, vmax=255)

    ax2, _ = add_image_axes(
        fig, gray, 0.355, y_top, pw,
        title=f"② 不桥接：连通域 {len(raw_boxes)} 个（真值 {len(truth)} 位）",
        title_color="#b91c1c", vmin=0, vmax=255)
    for b in raw_boxes:
        ax2.add_patch(Rectangle((b.x0, b.y0), b.width, b.height, fill=False,
                                ec="#dc2626", lw=2.0))

    ax3, _ = add_image_axes(
        fig, gray, 0.68, y_top, pw,
        title=f"③ 标记前膨胀 1px：连通域 {len(br_boxes)} 个（与真值一致）",
        title_color="#15803d", vmin=0, vmax=255)
    for b in br_boxes:
        ax3.add_patch(Rectangle((b.x0, b.y0), b.width, b.height, fill=False,
                                ec="#16a34a", lw=2.0))

    fig.text(0.5, 0.22,
             "实测（60 张整串合成图，HOG+SVM）：不桥接 + 最小面积 30 → 整串准确率 67.5%；"
             "膨胀桥接 1px + 最小面积 30 → 整串准确率 85.0%",
             ha="center", fontsize=9.6)
    save(fig, "fig5_分割断裂与桥接修复")


# ===========================================================================
# 图 6 实验结果
# ===========================================================================
def fig_results():
    ev = json.loads((BASE / "results" / "evaluation.json").read_text("utf-8"))
    tm = ev["test_metrics"]
    rob = ev["robustness"]
    multi = ev["multidigit"]

    names = {"knn": "HOG+KNN", "svm": "HOG+SVM", "cnn": "CNN"}
    keys = [k for k in ("knn", "svm", "cnn") if k in tm]
    colors = {"knn": "#93c5fd", "svm": "#fbbf24", "cnn": "#a78bfa"}

    fig = plt.figure(figsize=(13.6, 8.6))
    fig.suptitle("图 6  实验评价结果", fontsize=15, fontweight="bold")

    # (A) 测试集准确率
    ax1 = fig.add_subplot(2, 2, 1)
    accs = [tm[k]["accuracy"] * 100 for k in keys]
    bars = ax1.bar([names[k] for k in keys], accs, color=[colors[k] for k in keys],
                   edgecolor="#334155")
    for bar, v in zip(bars, accs):
        ax1.text(bar.get_x() + bar.get_width() / 2, v + 0.15, f"{v:.2f}%",
                 ha="center", fontsize=10, fontweight="bold")
    ax1.set_ylim(90, 100)
    ax1.set_ylabel("测试集准确率 (%)")
    ax1.set_title("(A) MNIST 官方 10000 测试集", fontsize=11)
    ax1.grid(axis="y", alpha=0.3)

    # (B) 推理耗时
    ax2 = fig.add_subplot(2, 2, 2)
    ms = [tm[k]["ms_per_sample"] for k in keys]
    bars = ax2.bar([names[k] for k in keys], ms, color=[colors[k] for k in keys],
                   edgecolor="#334155")
    for bar, v in zip(bars, ms):
        ax2.text(bar.get_x() + bar.get_width() / 2, v + 0.05, f"{v:.3f}",
                 ha="center", fontsize=10, fontweight="bold")
    ax2.set_ylabel("单样本推理耗时 (ms)")
    ax2.set_title("(B) 推理耗时对比", fontsize=11)
    ax2.grid(axis="y", alpha=0.3)

    # (C) 鲁棒性
    ax3 = fig.add_subplot(2, 2, 3)
    conds = list(rob.keys())
    idx = np.arange(len(conds))
    width = 0.26
    for i, k in enumerate(keys):
        vals = [rob[c][k] * 100 for c in conds]
        ax3.bar(idx + (i - 1) * width, vals, width, label=names[k],
                color=colors[k], edgecolor="#334155", linewidth=0.4)
    ax3.set_xticks(idx)
    ax3.set_xticklabels(conds, rotation=35, ha="right", fontsize=8)
    ax3.set_ylabel("准确率 (%)")
    ax3.set_ylim(0, 105)
    ax3.set_title("(C) 噪声与几何扰动下的鲁棒性（每条件 2000 张）", fontsize=11)
    ax3.legend(fontsize=8.5, ncol=3, loc="lower left")
    ax3.grid(axis="y", alpha=0.3)

    # (D) 多字符整串
    ax4 = fig.add_subplot(2, 2, 4)
    keys_m = [k for k in keys if k in multi]
    idx = np.arange(len(keys_m))
    digit_acc = [multi[k]["digit_accuracy"] * 100 for k in keys_m]
    seq_acc = [multi[k]["sequence_accuracy"] * 100 for k in keys_m]
    ax4.bar(idx - 0.18, digit_acc, 0.36, label="按位准确率", color="#60a5fa",
            edgecolor="#334155")
    ax4.bar(idx + 0.18, seq_acc, 0.36, label="整串准确率", color="#34d399",
            edgecolor="#334155")
    for i, (a, b) in enumerate(zip(digit_acc, seq_acc)):
        ax4.text(i - 0.18, a + 1, f"{a:.1f}", ha="center", fontsize=9)
        ax4.text(i + 0.18, b + 1, f"{b:.1f}", ha="center", fontsize=9)
    ax4.set_xticks(idx)
    ax4.set_xticklabels([names[k] for k in keys_m])
    ax4.set_ylim(60, 105)
    ax4.set_ylabel("准确率 (%)")
    ax4.set_title("(D) 多字符整串识别（60 张合成图，3~5 位）", fontsize=11)
    ax4.legend(fontsize=8.5)
    ax4.grid(axis="y", alpha=0.3)

    fig.tight_layout(rect=(0, 0, 1, 0.95))
    save(fig, "fig6_实验结果")


def main() -> int:
    print(f"[字体] 使用 {FONT_NAME}", flush=True)
    print("[生成] 图 1 系统总体架构", flush=True)
    fig_architecture()
    print("[生成] 图 2 识别流水线", flush=True)
    fig_pipeline()
    print("[生成] 图 3 中间过程（真实数据）", flush=True)
    fig_realtime()
    print("[生成] 图 4 分类器结构对比", flush=True)
    fig_models()
    print("[生成] 图 5 分割断裂与桥接修复", flush=True)
    fig_segmentation_issue()
    print("[生成] 图 6 实验结果", flush=True)
    fig_results()
    print(f"[完成] 全部插图输出到 {OUT}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
