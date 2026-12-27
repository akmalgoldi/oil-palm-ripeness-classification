from pathlib import Path
import os
import random
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from PIL import Image
import tensorflow as tf

ROOT = Path(__file__).resolve().parent.parent
CLASSES = ["0Immature", "1PartiallyRipe", "2FullyRipe", "3OverRipe", "4Decayed"]


def set_seed(seed: int = 42) -> None:
    os.environ["PYTHONHASHSEED"] = str(seed)
    random.seed(seed)
    np.random.seed(seed)
    tf.random.set_seed(seed)


def plot_learning_curves(history, save_path: Path | str | None = None) -> plt.Figure:
    if hasattr(history, "history"):
        hist = history.history
    elif hasattr(history, "to_dict"):
        hist = history.to_dict(orient="list")
    else:
        hist = history

    epochs = range(1, len(hist["loss"]) + 1)
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13, 4.5))

    # Loss curve
    ax1.plot(epochs, hist["loss"], label="Training Loss", color="#1f77b4", lw=2)
    ax1.plot(epochs, hist["val_loss"], label="Validation Loss", color="#d62728", lw=2)
    ax1.set_title("Training vs Validation Loss", fontsize=12, fontweight="bold")
    ax1.set_xlabel("Epoch")
    ax1.set_ylabel("Cross-Entropy Loss")
    ax1.grid(True, linestyle="--", alpha=0.5)
    ax1.legend(loc="upper right")

    # Accuracy curve
    ax2.plot(epochs, hist["accuracy"], label="Training Accuracy", color="#1f77b4", lw=2)
    ax2.plot(epochs, hist["val_accuracy"], label="Validation Accuracy", color="#2ca02c", lw=2)
    ax2.set_title("Training vs Validation Accuracy", fontsize=12, fontweight="bold")
    ax2.set_xlabel("Epoch")
    ax2.set_ylabel("Accuracy")
    ax2.grid(True, linestyle="--", alpha=0.5)
    ax2.legend(loc="lower right")

    plt.tight_layout()
    if save_path:
        p = Path(save_path)
        p.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(p, dpi=200, bbox_inches="tight")
    return fig


def plot_confusion_matrix(
    cm: np.ndarray,
    class_names: list[str],
    save_path: Path | str | None = None,
    title: str = "Confusion Matrix",
) -> plt.Figure:
    fig, ax = plt.subplots(figsize=(6.5, 5.5))
    im = ax.imshow(cm, interpolation="nearest", cmap=plt.cm.Blues)
    ax.figure.colorbar(im, ax=ax, fraction=0.046, pad=0.04)

    ax.set(
        xticks=np.arange(cm.shape[1]),
        yticks=np.arange(cm.shape[0]),
        xticklabels=class_names,
        yticklabels=class_names,
        title=title,
        ylabel="True Label (Aktual)",
        xlabel="Predicted Label (Prediksi)",
    )
    plt.setp(ax.get_xticklabels(), rotation=30, ha="right", rotation_mode="anchor")

    thresh = cm.max() / 2.0
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            val = cm[i, j]
            ax.text(
                j,
                i,
                f"{val}",
                ha="center",
                va="center",
                color="white" if val > thresh else "black",
                fontweight="bold",
            )

    plt.tight_layout()
    if save_path:
        p = Path(save_path)
        p.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(p, dpi=200, bbox_inches="tight")
    return fig


def generate_error_analysis_plot(
    model: tf.keras.Model,
    test_csv: Path | str,
    raw_dir: Path | str,
    save_path: Path | str,
    img_size: tuple[int, int] | None = None,
    rescale: bool = True,
    title_suffix: str = "",
) -> None:
    """Visualisasikan 4 sampel prediksi benar dan 4 sampel salah dari test set."""
    raw_dir = Path(raw_dir)
    save_path = Path(save_path)
    if img_size is None:
        shape = model.input_shape
        img_size = (int(shape[1]), int(shape[2]))

    df = pd.read_csv(test_csv)
    tensors = []
    for rel in df["rel_path"]:
        with Image.open(raw_dir / rel) as im:
            arr = np.asarray(im.convert("RGB").resize(img_size, Image.Resampling.BILINEAR), dtype=np.float32)
        if rescale:
            arr = arr / 255.0
        tensors.append(arr)

    y_probs = model.predict(np.asarray(tensors), batch_size=32, verbose=0)
    df["pred"] = np.argmax(y_probs, axis=1)
    df["conf"] = np.max(y_probs, axis=1)
    df["correct"] = df["label"].to_numpy() == df["pred"].to_numpy()

    correct_pool = df[df["correct"]]
    correct_cases = []
    for lbl in [0, 1, 2, 4]:
        sub = correct_pool[correct_pool["label"] == lbl]
        if not sub.empty:
            correct_cases.append(sub.iloc[0])
        elif len(correct_pool) > len(correct_cases):
            correct_cases.append(correct_pool.iloc[len(correct_cases)])

    error_pool = df[~df["correct"]]
    error_cases = []
    for lbl in [2, 3, 1, 4]:
        sub = error_pool[error_pool["label"] == lbl]
        if not sub.empty:
            error_cases.append(sub.iloc[0])
        elif len(error_pool) > len(error_cases):
            error_cases.append(error_pool.iloc[len(error_cases)])

    fig, axes = plt.subplots(2, 4, figsize=(11.5, 7.2), dpi=180, gridspec_kw={"hspace": 0.28, "wspace": 0.12})
    for row_idx, (cases, border_col, txt_col) in enumerate(
        [(correct_cases, "#2e7d32", "#1b5e20"), (error_cases, "#c62828", "#b71c1c")]
    ):
        for col_idx in range(4):
            ax = axes[row_idx, col_idx]
            if col_idx >= len(cases):
                ax.axis("off")
                continue
            row = cases[col_idx]
            with Image.open(raw_dir / row["rel_path"]) as im:
                rgb = im.convert("RGB")
            ax.imshow(rgb)
            ax.set_xticks([])
            ax.set_yticks([])
            for spine in ax.spines.values():
                spine.set_color(border_col)
                spine.set_linewidth(2.0)
            c_name = CLASSES[int(row["label"])]
            p_name = CLASSES[int(row["pred"])]
            ax.set_title(
                f"Aktual: {c_name}\nPred: {p_name} ({row['conf'] * 100.0:.1f}%)",
                fontsize=9.2,
                fontweight="bold",
                color=txt_col,
                pad=5,
            )

    heading = "Error Analysis: Prediksi Benar (Atas) vs Salah (Bawah)"
    if title_suffix:
        heading = f"{heading} — {title_suffix}"
    fig.suptitle(heading, fontsize=11.5, fontweight="bold")
    fig.subplots_adjust(top=0.88)
    save_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(save_path, dpi=180, bbox_inches="tight")
    plt.close(fig)


