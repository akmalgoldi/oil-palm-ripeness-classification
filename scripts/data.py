from pathlib import Path
import pandas as pd
import tensorflow as tf
from tensorflow.keras import layers

ROOT = Path(__file__).resolve().parent.parent
RAW_DIR = ROOT / "data" / "raw"


def build_augmentation_layer(seed: int = 42) -> tf.keras.Sequential:
    """Membuat pipeline augmentasi Keras khusus karakteristik domain TBS kelapa sawit.
    
    Transformasi:
    1. RandomFlip(horizontal): Mengatasi orientasi hadap kiri/kanan tandan di TPH/ramp.
    2. RandomRotation(+-15 deg): Mengatasi variasi sudut kemiringan kamera saat pemotretan.
    3. RandomZoom(0.9 - 1.1): Mengatasi variasi jarak pemotretan mandor panen.
    4. RandomBrightness(+-20%): Mengatasi bayangan dedaunan pekat dan terik matahari outdoor.
    """
    return tf.keras.Sequential(
        [
            layers.RandomFlip(mode="horizontal", seed=seed, name="aug_hflip"),
            layers.RandomRotation(
                factor=15 / 360, fill_mode="reflect", seed=seed, name="aug_rotation"
            ),
            layers.RandomZoom(
                height_factor=(-0.1, 0.1),
                width_factor=None,  # zoom isotropis agar proporsi bentuk tandan tidak melar
                fill_mode="reflect",
                seed=seed,
                name="aug_zoom",
            ),
            layers.RandomBrightness(
                factor=0.2, value_range=(0.0, 1.0), seed=seed, name="aug_brightness"
            ),
        ],
        name="domain_augmentation",
    )


def _parse_image_and_label(
    path: tf.Tensor, label: tf.Tensor, img_size: tuple[int, int], rescale: bool = True
):
    img_bytes = tf.io.read_file(path)
    img = tf.io.decode_jpeg(img_bytes, channels=3)
    img = tf.image.resize(img, img_size)
    img = tf.cast(img, tf.float32)
    if rescale:
        img = img / 255.0  # normalize [0, 1]
    return img, label


def create_dataset(
    manifest_path: Path | str,
    img_size: tuple[int, int] = (128, 128),
    batch_size: int = 32,
    shuffle: bool = False,
    cache: bool = True,
    augment: bool = False,
    seed: int = 42,
    rescale: bool = True,
    shuffle_buffer: int | None = None,
) -> tf.data.Dataset:
    manifest = pd.read_csv(manifest_path)
    if manifest.empty:
        raise ValueError(f"Manifest kosong: {manifest_path}")
    file_paths = [str(RAW_DIR / rel) for rel in manifest["rel_path"]]
    labels = manifest["label"].astype(int).tolist()

    ds = tf.data.Dataset.from_tensor_slices((file_paths, labels))
    ds = ds.map(
        lambda p, l: _parse_image_and_label(p, l, img_size, rescale=rescale),
        num_parallel_calls=tf.data.AUTOTUNE,
    )
    if cache:
        ds = ds.cache()
    if shuffle:
        # Default penuh (len(file_paths)) karena train_cleaned.csv tersusun berblok per kelas
        if shuffle_buffer is not None and shuffle_buffer <= 0:
            raise ValueError(f"shuffle_buffer harus > 0, diterima: {shuffle_buffer}")
        buf_size = len(file_paths) if shuffle_buffer is None else min(len(file_paths), shuffle_buffer)
        ds = ds.shuffle(
            buffer_size=buf_size,
            seed=seed,
            reshuffle_each_iteration=True,
        )
    if augment:
        aug_layer = build_augmentation_layer(seed=seed)
        ds = ds.map(
            lambda x, y: (aug_layer(x, training=True), y),
            num_parallel_calls=tf.data.AUTOTUNE,
        )

    ds = ds.batch(batch_size)
    ds = ds.prefetch(buffer_size=tf.data.AUTOTUNE)
    return ds
