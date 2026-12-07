# 手写数字识别系统（数字图像处理课程设计 · 选题 B07）

基于**传统手工特征（HOG）+ 机器学习分类器（KNN / SVM）**的手写数字识别系统，并以 **Keras 轻量 CNN** 作为对照实验。
系统提供 **FastAPI + Web 可视化界面**，支持上传图片、鼠标手写输入、多字符自动分割、参数交互、结果可视化与保存。

- 选题：**B07 基于传统特征与机器学习的手写数字识别系统**
- 数据：MNIST（60000 训练 / 10000 测试，官方划分，训练集再切 5:1 作 train/val）
- 界面形式：Web（浏览器访问，符合任务书"GUI 或 Web 可视化交互界面"要求）

---

## 一、任务书要求对照

| B07 要求 | 本项目实现 | 位置 |
| --- | --- | --- |
| 核心(1) 灰度化、二值化、归一化 | 灰度化、Otsu/自适应/手动二值化、按 MNIST 规范缩放 20px 并质心居中 | `app/core/preprocess.py` |
| 核心(2) 多数字图像字符区域提取/分割 | 连通域分割 + 分割前膨胀桥接碎片；另提供垂直投影法可切换 | `app/core/segmentation.py` |
| 核心(3) HOG 特征 + KNN/SVM 分类 | HOG（9 方向 / 7×7 单元 / 2×2 块，324 维）+ KNN(k=3) 与 RBF-SVM | `app/core/features.py`、`scripts/train_baselines.py` |
| 核心(4) 显示各数字及完整数字序列 | 界面展示识别序列、每一位的外接框、预测类别与置信度 Top-3 | `app/templates/index.html`、`app/static/app.js` |
| 核心(5) 软件界面 | 上传图片 / 手写画板两路输入，7 个可调参数，中间过程图，结果保存 | `app/main.py` |
| 实验评价：train/val/test 划分、准确率、混淆矩阵、噪声/风格变化 | 5:1 划分 train/val，官方测试集最终评估；混淆矩阵导出 CSV；10 种噪声/几何扰动鲁棒性实验 | `scripts/evaluate.py` |
| 提高任务：轻量级 CNN 对比 **或** 鼠标手写输入 | **两项都实现**：Keras CNN 对照 + 画板手写输入 | `app/core/cnn.py`、画板 |
| 实施边界：用 MNIST 单数字训练需另行验证多字符分割 | 合成多字符整串图（3~5 位），走完整"预处理→分割→识别"链路统计按位/整串准确率 | `scripts/evaluate.py` |

---

## 二、快速开始

### 1. 环境要求

- **Python 3.12**（务必 3.12；本机默认的 3.15 尚无 TensorFlow 轮子）
- 操作系统：Windows / Linux / macOS 均可（本项目在 Windows 11 + Python 3.12.10 上验证）

```powershell
cd C:\WorkPlace\数字图像处理
py -3.12 -m venv .venv
.venv\Scripts\python.exe -m pip install -r requirements.txt
```

### 2. 一键准备（下载数据 → 训练 → 评估）

```powershell
.venv\Scripts\python.exe scripts\prepare_all.py        # 完整流程（约 10~15 分钟）
.venv\Scripts\python.exe scripts\prepare_all.py --quick  # 快速冒烟（约 2 分钟，指标偏低）
```

也可以分步执行：

```powershell
# 1) 下载 MNIST（自动多镜像重试并缓存为 npy）
.venv\Scripts\python.exe -c "import sys;sys.path.insert(0,'.');from app.core.mnist import load_split;load_split('train');load_split('test')"

# 2) 训练传统基线（HOG+KNN、HOG+SVM）
.venv\Scripts\python.exe scripts\train_baselines.py

# 3) 训练 Keras CNN
.venv\Scripts\python.exe scripts\train_cnn.py --epochs 6

# 4) 完整评估（准确率/混淆矩阵/鲁棒性/多字符）
.venv\Scripts\python.exe scripts\evaluate.py
```

### 3. 启动系统

```powershell
.venv\Scripts\python.exe run.py --open      # 默认 http://127.0.0.1:8000 ，--open 自动开浏览器
.venv\Scripts\python.exe run.py --port 8080 --reload   # 换端口 / 开发热重载
```

四个页签：**识别工作台 / 手写画板 / 实验评估 / 已保存结果**。

### 4. 接口与前端自测

```powershell
.venv\Scripts\python.exe run.py --port 8010     # 另开一个终端
.venv\Scripts\python.exe tests\smoke_api.py     # 14 项接口自测（页面/配置/三分类器识别/画板/保存/异常处理）
.venv\Scripts\python.exe tests\check_dom_ids.py # 前端 JS 引用的 DOM id 与页面是否一致
```

---

## 三、目录结构

```
数字图像处理/
├── app/
│   ├── config.py               # 路径、默认参数、分类器注册表
│   ├── main.py                 # FastAPI 应用与全部接口
│   ├── core/
│   │   ├── preprocess.py       # 灰度化 / 极性判断 / 二值化 / MNIST 规范归一化
│   │   ├── segmentation.py     # 连通域 + 投影法分割、碎片桥接、面积过滤
│   │   ├── features.py         # HOG 特征
│   │   ├── models.py           # 分类器加载与统一预测接口（KNN/SVM/CNN）
│   │   ├── cnn.py              # 轻量 CNN 结构（训练与推理共用）
│   │   ├── synth.py            # 合成多字符整串图（评测用）
│   │   ├── mnist.py            # MNIST 下载/解析/缓存/划分
│   │   └── pipeline.py         # 端到端识别流水线 + 结果可视化
│   ├── templates/index.html    # 前端页面
│   └── static/{app.js,style.css}
├── docs/
│   ├── 架构与实现原理.md        # ★ 架构图 + 算法原理 + 结果（报告第 2/3/5 章素材）
│   └── figures/                # 图 1~图 6 的 PNG（200dpi）与 PDF（矢量）
├── scripts/
│   ├── prepare_all.py          # 一键流水线
│   ├── train_baselines.py      # HOG+KNN / HOG+SVM
│   ├── train_cnn.py            # Keras CNN（保存权重）
│   ├── evaluate.py             # 测试集/鲁棒性/多字符评估
│   ├── make_figures.py         # 生成报告插图（图 1~图 6）
│   └── make_samples.py         # 生成演示用多字符样例
├── tests/smoke_api.py          # 接口自测（14 项）
├── tests/check_dom_ids.py      # 前端 DOM id 一致性检查
├── models/                     # 训练产物（KNN/SVM 的 joblib、CNN 的权重 h5）
├── results/                    # 指标 JSON、混淆矩阵 CSV、样例图、保存的识别记录
├── data/                       # MNIST 缓存（自动生成）
├── requirements.txt
└── run.py                      # 启动入口
```

> **写报告需要图？** 见 [`docs/架构与实现原理.md`](docs/架构与实现原理.md)：
> 内含系统总体架构图、识别流水线图、真实中间过程图、三种分类器结构图、分割难点对比图、
> 实验结果图（共 6 张，PNG + PDF 双份），并给出各步骤公式与可选章节对应关系。

---

## 四、算法设计

### 4.1 预处理

1. **灰度化**：读入后统一转 `L` 灰度；带透明通道的图像按白底合成。
2. **补边成正方形**：填充值取原图边框灰度中位数——这样"黑底白字"补出的仍是黑边，不会破坏后续极性判断。
3. **黑白极性自动判断**：取四边像素中位数；亮背景判为"白底黑字"（手机拍照/扫描），暗背景判为"黑底白字"（MNIST）。判据直接决定二值化是否取反。
4. **二值化**：Otsu 全局阈值（默认）/ 局部自适应阈值 / 手动阈值三选一。
5. **归一化**：裁剪到前景外接框 → 按长边缩放到 20×20（双线性）→ 居中放入 28×28 → 按灰度质心平移居中，输出 0~1 浮点。与 MNIST 官方预处理保持一致。

> **关键设计**：分类器输入使用**灰度**切片（而非二值图）。训练用的是 MNIST 原始灰度图，若推理喂二值图，HOG/CNN 的输入分布与训练不一致，实测准确率会从 98% 掉到 70% 左右。

### 4.2 字符分割

- **连通域法（默认）**：先在掩膜上做**轻度膨胀再标记**，把同一数字断开的笔画碎片桥接起来，再用原始掩膜的连通面积做过滤。膨胀半径小图 1 像素、大图 2 像素。
- **投影法（可切换）**：按列投影找空白间隙切分，是教材经典方法，便于对比两种分割在粘连/断笔情况下的差异。
- **整图模式**：只画一个数字时直接整图作为单字符。

### 4.3 HOG 特征与分类器

- HOG 参数：`orientations=9`、`pixels_per_cell=(7,7)`、`cells_per_block=(2,2)`、`block_norm='L2-Hys'` → **324 维**特征。
- **KNN**：k=3，距离加权，全量 50000 训练样本。
- **SVM**：RBF 核，C=10，gamma=scale，特征先做 `StandardScaler`；为控制 CPU 训练时间取 20000 样本；启用 Platt 概率校准，使界面置信度为真实概率。

### 4.4 轻量 CNN（对照）

两个卷积块（32/64 通道，3×3 卷积 + BN + 2×2 池化）→ Flatten → 128 维全连接 → Dropout 0.4 → Softmax(10)。
参数量 **422,026**；训练期插入轻量数据增强（旋转 / 平移 / 缩放层，推理时自动关闭）；Adam(1e-3) + `ReduceLROnPlateau` + `EarlyStopping(restore_best_weights)`。

> 权重保存为 `models/cnn_mnist.weights.h5`，推理时由 `app/core/cnn.py` 重建结构后加载。这比保存整模型 `.keras`（zip 打包）更稳健，也保证训练/推理结构完全一致。

### 4.5 Web 架构

```
浏览器（原生 JS 单页）
   │  multipart 上传 / JSON base64（画板）
   ▼
FastAPI (app/main.py)
   ├─ /api/recognize        ← 上传图片识别（多字符自动分割）
   ├─ /api/recognize-canvas  ← 画板 PNG 识别
   ├─ /api/save, /api/records, /api/record/{name}   ← 结果保存与回看
   ├─ /api/evaluation        ← 实验评估数据
   └─ /api/samples           ← 演示样例
   ▼
app/core/pipeline.py: recognize()
   灰度化 → 极性判断 → 二值化 → 分割 → 逐字符归一化 → 分类器 → 标注图/序列
```

---

## 五、实验结果

> 硬件：Windows 11，CPU 运行（无 GPU）。数据划分：MNIST 官方 60000 训练集按 5:1 切分为 train/val，官方 10000 测试集仅在最终评估时使用。

### 5.1 测试集准确率

| 分类器 | 测试集准确率 | 推理耗时 | 训练耗时 | 参数量/训练样本 |
| --- | --- | --- | --- | --- |
| HOG + KNN | **96.60%** | 0.638 ms/样本 | 0.1 s（惰性） | 50000 样本 |
| HOG + SVM | **98.03%** | 3.535 ms/样本 | 93.6 s | 20000 样本 |
| 轻量 CNN (Keras) | **98.58%** | 1.283 ms/样本 | 222.6 s（6 epoch） | 422,026 参数 |

混淆矩阵已导出：`results/confusion_knn.csv`、`confusion_svm.csv`、`confusion_cnn.csv`，界面"实验评估"页以热力图展示。

### 5.2 鲁棒性实验（每条件 2000 张固定子集）

| 测试条件 | HOG+KNN | HOG+SVM | CNN |
| --- | --- | --- | --- |
| 干净测试集 | 97.60% | 98.10% | 98.30% |
| 高斯噪声 σ=0.1 | 95.40% | 74.55% | 94.55% |
| 高斯噪声 σ=0.2 | 78.50% | 37.05% | 74.65% |
| 高斯噪声 σ=0.3 | 57.00% | 21.05% | 41.55% |
| 椒盐噪声 5% | 92.75% | 79.00% | 55.45% |
| 椒盐噪声 10% | 80.55% | 50.25% | 40.70% |
| 旋转 +10° | 95.80% | 97.25% | **98.80%** |
| 旋转 −10° | 96.10% | 96.70% | **98.55%** |
| 平移 2 像素 | 79.95% | 85.10% | **98.20%** |
| 缩放 0.8 | 92.00% | 93.40% | **97.90%** |

结论：CNN 在**几何变化**（旋转/平移/缩放）上明显更稳（得益于训练期数据增强）；SVM 对**像素级噪声**最敏感（HOG 梯度方向被噪声扰动 + 标准化放大）；KNN 在噪声下反而退化较慢，但对平移非常敏感。

### 5.3 多字符整串识别（60 张合成整串图，3~5 位）

| 分类器 | 按位准确率 | 整串准确率（位数+每一位全对） |
| --- | --- | --- |
| HOG + KNN | 93.44% | 80.00% |
| HOG + SVM | 97.02% | 90.00% |
| 轻量 CNN | **97.56%** | **95.00%** |

该实验专门验证"MNIST 单数字训练 → 多字符分割"链路（任务书"实施边界"要求），合成图走的是完整的预处理+分割+识别流程，而非直接喂 28×28 单字图。

---

## 六、界面功能（对应任务书 4.1 六项通用软件功能）

| 通用功能 | 本项目实现 |
| --- | --- |
| 数据输入 | 点击/拖拽上传图片；"手写画板"鼠标或触屏书写；点击样例图直接载入 |
| 数据展示 | 同时显示输入灰度图、二值化前景图、标注结果图 |
| 核心算法 | 界面上选择分类器（KNN/SVM/CNN）并一键执行预处理→分割→识别 |
| 参数交互 | 7 个可调参数：分类器、二值化方式、手动阈值、分割方式、最小字符面积、形态学开运算、自动极性判断 |
| 结果展示 | 大字显示完整序列；每一位展示外接框坐标、预测类别、置信度及 Top-3 概率条；显示各阶段耗时 |
| 结果保存 | "保存结果"写入 `results/records/*.json` 并追加 `results/records.csv`；"下载结果 CSV"、"下载标注图 PNG" |

---

## 七、开发中定位并解决的典型问题（可作为报告"关键实现/异常处理"素材）

1. **28×28 小图不能做形态学开运算**：小图笔画仅 1~2 像素宽，开运算会切断笔画把一个数字拆成多块，实测单字符准确率从 96% 掉到 64%。改为按距离变换估计笔画半宽，太细时跳过开运算。
2. **纯黑白图 Otsu 阈值返回 0**：此时 `gray < 0` 恒为假，笔画全部漏检。二值化改用 `gray <= 阈值`，并对纯两级图像做兜底。
3. **训练/推理输入分布必须一致**：训练用 MNIST 灰度图，最初推理喂二值图，单字符准确率只有 70%；改为灰度切片（白底黑字时反相）后恢复到 98%。
4. **细笔画断裂导致"多认字"**：整串识别中笔画断裂被当成多个字符，整串准确率仅 67.5%。加入"标记前轻度膨胀桥接 + 原始掩膜面积过滤"后提升到 85%+。
5. **分类器可用性要如实上报**：模型文件存在但训练未完成时加载会失败，接口层统一转成 503 并在 `/api/config` 中标记不可用，避免前端拿到 500。
6. **`.keras` 整模型保存不可靠**：改用"代码内建结构 + 只保存 `.weights.h5`"，保存耗时 0.04s 且训练/推理结构天然一致。

---

## 八、局限与可改进方向

- 分割以连通域为主，**紧贴的连笔数字**仍会被判成一个字符；可引入垂直投影+宽度估计的二次切分。
- 训练只用了 MNIST，**真实拍照场景**（纸张纹理、光照不均、倾斜）覆盖不足；可加入透视校正、局部自适应阈值默认开启、以及自建手写数据集微调。
- CNN 未做噪声增强，椒盐噪声下反而不如 KNN；可在增强中加入高斯/椒盐噪声层。
- 未做模型量化/导出 ONNX，部署侧还有优化空间。

---

## 九、依赖版本

见 `requirements.txt`（关键：`tensorflow==2.22.0`、`keras==3.16.0`、`scikit-learn==1.9.1`、`scikit-image==0.26.0`、`fastapi==0.165.2`、`numpy==2.5.5`）。

> 若 `pip install` 报权限或临时目录错误，可设置 `TMP`/`TEMP` 指向有写权限的目录后重试；若 `python` 命令指向 3.13+，请显式使用 `py -3.12`。
