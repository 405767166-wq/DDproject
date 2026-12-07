"""轻量 CNN 的模型结构定义（训练与推理共用一份，保证结构一致）。

对应 B07 提高任务：轻量级 CNN 对比。

设计说明：
  * 两个卷积块（32 / 64 通道）+ 批归一化 + 最大池化，再接 128 维全连接，
    参数量约 42 万，CPU 上数百秒即可训练完成，适合课堂演示。
  * 训练期插入轻量数据增强层（旋转/平移/缩放），推理时自动关闭，
    用于提升对手写风格差异的鲁棒性。
  * 权重单独保存为 `.weights.h5`，推理时用本文件的 `build_model` 重建结构后加载，
    避免依赖 `.keras` 打包格式（在受限环境下写 zip 容易失败）。
"""
from __future__ import annotations

IMAGE_SHAPE = (28, 28, 1)
NUM_CLASSES = 10


def build_model(keras, augment: bool = True, dropout: float = 0.4):
    """构建并编译 CNN。keras 由调用方传入，便于延迟导入。"""
    layers = keras.layers
    inputs = keras.Input(shape=IMAGE_SHAPE, name="digit_image")
    x = inputs
    if augment:
        # 仅在训练模式下生效
        x = layers.RandomRotation(0.05, name="aug_rotate")(x)
        x = layers.RandomTranslation(0.08, 0.08, name="aug_shift")(x)
        x = layers.RandomZoom(0.08, name="aug_zoom")(x)

    x = layers.Conv2D(32, 3, padding="same", activation="relu", name="conv1")(x)
    x = layers.BatchNormalization(name="bn1")(x)
    x = layers.MaxPooling2D(2, name="pool1")(x)

    x = layers.Conv2D(64, 3, padding="same", activation="relu", name="conv2")(x)
    x = layers.BatchNormalization(name="bn2")(x)
    x = layers.MaxPooling2D(2, name="pool2")(x)

    x = layers.Flatten(name="flatten")(x)
    x = layers.Dense(128, activation="relu", name="fc1")(x)
    x = layers.Dropout(dropout, name="drop1")(x)
    outputs = layers.Dense(NUM_CLASSES, activation="softmax", name="probs")(x)

    model = keras.Model(inputs, outputs, name="digit_cnn")
    model.compile(
        optimizer=keras.optimizers.Adam(1e-3),
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy"],
    )
    return model


def set_inference_mode(model) -> None:
    """确保增强层在推理时处于非训练状态（Keras 的 training=False 会自动处理）。"""
    model.trainable = True
