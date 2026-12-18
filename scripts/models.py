from tensorflow.keras import layers, models
import tensorflow as tf


def build_baseline_cnn(
    input_shape: tuple[int, int, int] = (128, 128, 3), num_classes: int = 5
) -> models.Sequential:
    return build_dropout_cnn(
        input_shape=input_shape, num_classes=num_classes, dropout_rate=0.0
    )


def build_dropout_cnn(
    input_shape: tuple[int, int, int] = (128, 128, 3),
    num_classes: int = 5,
    dropout_rate: float = 0.0,
) -> models.Sequential:
    """Membangun arsitektur CNN dengan opsional Dropout setelah layer Dense(128).
    
    Arsitektur konsisten dengan Baseline (Exp 1):
    Input -> Conv2D(32) -> MaxPool -> Conv2D(64) -> MaxPool -> Flatten -> Dense(128) -> [Dropout] -> Dense(5)
    """
    layer_list = [
        layers.Input(shape=input_shape, name="input_image"),
        # padding='same' menjaga dimensi spasial konsisten (128->64->32) di seluruh Exp 1-5 termasuk BN
        layers.Conv2D(32, (3, 3), activation="relu", padding="same", name="conv1"),
        layers.MaxPooling2D((2, 2), name="pool1"),
        layers.Conv2D(64, (3, 3), activation="relu", padding="same", name="conv2"),
        layers.MaxPooling2D((2, 2), name="pool2"),
        layers.Flatten(name="flatten"),
        layers.Dense(128, activation="relu", name="dense1"),
    ]

    if dropout_rate > 0.0:
        layer_list.append(layers.Dropout(dropout_rate, name="dropout"))

    layer_list.append(
        layers.Dense(num_classes, activation="softmax", name="output")
    )

    model_name = (
        "baseline_cnn"
        if dropout_rate == 0.0
        else f"cnn_dropout_{str(dropout_rate).replace('.', '_')}"
    )
    return models.Sequential(layer_list, name=model_name)


def build_batchnorm_cnn(
    input_shape: tuple[int, int, int] = (128, 128, 3), num_classes: int = 5
) -> models.Sequential:
    """Membangun arsitektur CNN + Batch Normalization sesuai PDF Exp 4 hal. 5.

    Posisi BN: ditempatkan tepat setelah Conv2D/Dense (linear) dan sebelum ReLU.
    """
    return models.Sequential(
        [
            layers.Input(shape=input_shape, name="input_image"),
            layers.Conv2D(32, (3, 3), padding="same", name="conv1"),
            layers.BatchNormalization(name="bn1"),
            layers.ReLU(name="relu1"),
            layers.MaxPooling2D((2, 2), name="pool1"),
            layers.Conv2D(64, (3, 3), padding="same", name="conv2"),
            layers.BatchNormalization(name="bn2"),
            layers.ReLU(name="relu2"),
            layers.MaxPooling2D((2, 2), name="pool2"),
            layers.Flatten(name="flatten"),
            layers.Dense(128, name="dense1"),
            layers.BatchNormalization(name="bn3"),
            layers.ReLU(name="relu3"),
            layers.Dense(num_classes, activation="softmax", name="output"),
        ],
        name="cnn_batchnorm",
    )


def build_mobilenetv2_feature_extractor(
    input_shape: tuple[int, int, int] = (224, 224, 3),
    num_classes: int = 5,
    dropout_rate: float = 0.2,
) -> models.Model:
    """Membangun model Transfer Learning tahap 6A (Feature Extraction) berbasis MobileNetV2."""
    base_model = tf.keras.applications.MobileNetV2(
        input_shape=input_shape, include_top=False, weights="imagenet"
    )
    base_model.trainable = False  # bekukan seluruh bobot pretrained ImageNet

    inputs = layers.Input(shape=input_shape, name="input_image")
    # MobileNetV2 mengharapkan piksel [-1, 1] dari masukan [0, 255]
    x = layers.Rescaling(scale=1.0 / 127.5, offset=-1.0, name="mobilenetv2_rescale")(inputs)
    x = base_model(x, training=False)  # paksa statistik BN backbone tetap dalam mode inferensi
    x = layers.GlobalAveragePooling2D(name="gap")(x)
    x = layers.Dropout(dropout_rate, name="head_dropout")(x)
    outputs = layers.Dense(num_classes, activation="softmax", name="output")(x)
    return models.Model(inputs, outputs, name="exp6a_mobilenetv2_feature_extraction")


def prepare_mobilenetv2_finetuning(
    model: tf.keras.Model, unfreeze_last_n: int = 30
) -> models.Model:
    """Membuka sebagian lapisan akhir MobileNetV2 untuk tahap 6B sambil membekukan semua BatchNormalization."""
    base_model = next(l for l in model.layers if isinstance(l, tf.keras.Model))
    base_model.trainable = True
    fine_tune_at = max(0, len(base_model.layers) - unfreeze_last_n)

    for layer in base_model.layers[:fine_tune_at]:
        layer.trainable = False
    for layer in base_model.layers:
        if isinstance(layer, layers.BatchNormalization):
            layer.trainable = False  # cegah kerusakan moving_mean & variance ImageNet

    return model


