import sys
from pathlib import Path
import json

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import pandas as pd
import numpy as np
import tensorflow as tf
import matplotlib.pyplot as plt
from PIL import Image

from scripts.utils import generate_error_analysis_plot, set_seed, plot_confusion_matrix, CLASSES
from scripts.data import create_dataset
from scripts.models import build_batchnorm_cnn
from scripts.train import train_model, summarize_checkpoint
from scripts.evaluate import evaluate_model


def plot_comparative_curves(exp1_csv: Path, exp4_csv: Path, save_path: Path) -> None:
    """Plot perbandingan kurva Loss dan Accuracy antara Baseline (Exp 1) vs CNN + BN (Exp 4)."""
    df1 = pd.read_csv(exp1_csv)
    df4 = pd.read_csv(exp4_csv)
    epochs = range(1, len(df4) + 1)

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5.0), dpi=180)

    # 1. Loss comparison
    ax1.plot(epochs, df1["loss"], label="Exp 1: Baseline Train Loss", color="#1f77b4", linestyle="--", alpha=0.7)
    ax1.plot(epochs, df1["val_loss"], label="Exp 1: Baseline Val Loss", color="#d62728", linestyle="--", alpha=0.7)
    ax1.plot(epochs, df4["loss"], label="Exp 4: CNN + BN Train Loss", color="#1f77b4", lw=2.2)
    ax1.plot(epochs, df4["val_loss"], label="Exp 4: CNN + BN Val Loss", color="#d62728", lw=2.2)
    ax1.set_title("Perbandingan Loss: Baseline vs CNN + Batch Norm", fontsize=11, fontweight="bold")
    ax1.set_xlabel("Epoch")
    ax1.set_ylabel("Cross-Entropy Loss")
    ax1.grid(True, linestyle="--", alpha=0.5)
    ax1.legend(fontsize=9, loc="upper right")

    # 2. Accuracy comparison
    ax2.plot(epochs, df1["accuracy"] * 100, label="Exp 1: Baseline Train Acc", color="#1f77b4", linestyle="--", alpha=0.7)
    ax2.plot(epochs, df1["val_accuracy"] * 100, label="Exp 1: Baseline Val Acc", color="#2ca02c", linestyle="--", alpha=0.7)
    ax2.plot(epochs, df4["accuracy"] * 100, label="Exp 4: CNN + BN Train Acc", color="#1f77b4", lw=2.2)
    ax2.plot(epochs, df4["val_accuracy"] * 100, label="Exp 4: CNN + BN Val Acc", color="#2ca02c", lw=2.2)
    ax2.set_title("Perbandingan Akurasi & Kecepatan Convergence", fontsize=11, fontweight="bold")
    ax2.set_xlabel("Epoch")
    ax2.set_ylabel("Accuracy (%)")
    ax2.grid(True, linestyle="--", alpha=0.5)
    ax2.legend(fontsize=9, loc="lower right")

    plt.tight_layout()
    save_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(save_path, dpi=180, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved comparative learning curve to: {save_path}")


def first_epoch_reaching(df: pd.DataFrame, col: str, threshold: float) -> int | None:
    hits = df.index[df[col] >= threshold].tolist()
    return int(hits[0] + 1) if hits else None


def main() -> None:
    print("=" * 70)
    print("EKSEKUSI EXPERIMENT 4: CNN + BATCH NORMALIZATION")
    print("=" * 70)

    set_seed(42)
    manifest_dir = ROOT / "data" / "processed" / "manifests"
    fig_dir = ROOT / "reports" / "figures"
    rep_exp_dir = ROOT / "reports" / "experiments"
    fig_dir.mkdir(parents=True, exist_ok=True)
    rep_exp_dir.mkdir(parents=True, exist_ok=True)

    print("\n[1/5] Memuat dataset (konsisten dengan Baseline, tanpa augmentasi)...")
    train_ds = create_dataset(
        manifest_dir / "train_cleaned.csv",
        img_size=(128, 128),
        batch_size=32,
        shuffle=True,
        cache=True,
        augment=False,
        seed=42,
    )
    val_ds = create_dataset(
        manifest_dir / "val.csv",
        img_size=(128, 128),
        batch_size=32,
        shuffle=False,
        cache=True,
        augment=False,
    )
    test_ds = create_dataset(
        manifest_dir / "test.csv",
        img_size=(128, 128),
        batch_size=32,
        shuffle=False,
        cache=True,
        augment=False,
    )
    test_clean_ds = create_dataset(
        manifest_dir / "test_clean.csv",
        img_size=(128, 128),
        batch_size=32,
        shuffle=False,
        cache=True,
        augment=False,
    )

    print("\n[2/5] Membangun model CNN + Batch Normalization...")
    model = build_batchnorm_cnn(input_shape=(128, 128, 3), num_classes=5)
    model.summary()

    total_params = int(model.count_params())
    trainable_params = int(sum(w.shape.num_elements() for w in model.trainable_weights))
    non_trainable_params = int(sum(w.shape.num_elements() for w in model.non_trainable_weights))

    print("\n[3/5] Melatih model 30 epoch (Adam, lr=0.001, batch_size=32)...")
    _, duration = train_model(
        model=model,
        train_ds=train_ds,
        val_ds=val_ds,
        epochs=30,
        lr=0.001,
        exp_name="exp4_batchnorm",
        verbose=2,
    )
    print(f"Pelatihan selesai dalam {duration / 60:.2f} menit ({duration:.1f} detik).")

    print("\n[4/5] Menghasilkan grafik kurva pembelajaran komparatif...")
    exp1_csv = ROOT / "logs" / "exp1_baseline_history.csv"
    exp4_csv = ROOT / "logs" / "exp4_batchnorm_history.csv"
    plot_comparative_curves(exp1_csv, exp4_csv, fig_dir / "exp4_learning_curve.png")

    print("\n[5/5] Mengevaluasi checkpoint terbaik pada Test Set...")
    best_model = tf.keras.models.load_model(ROOT / "models" / "exp4_batchnorm.keras")
    res_official = evaluate_model(best_model, test_ds, CLASSES)
    res_clean = evaluate_model(best_model, test_clean_ds, CLASSES)

    print("\n--- HASIL TEST RESMI (718 CITRA) ---")
    print(f"Test Loss        : {res_official['test_loss']:.4f}")
    print(f"Test Accuracy    : {res_official['test_accuracy'] * 100:.2f}%")
    print(f"Macro Precision  : {res_official['macro_precision']:.4f}")
    print(f"Macro Recall     : {res_official['macro_recall']:.4f}")
    print(f"Macro F1-Score   : {res_official['macro_f1']:.4f}")
    print(f"Weighted F1-Score: {res_official['weighted_f1']:.4f}")

    plot_confusion_matrix(
        res_official["confusion_matrix"],
        CLASSES,
        save_path=fig_dir / "exp4_confusion_matrix.png",
        title="CNN + Batch Normalization Confusion Matrix (Test Resmi 718)",
    )
    generate_error_analysis_plot(
        best_model,
        manifest_dir / "test.csv",
        ROOT / "data" / "raw",
        fig_dir / "exp4_error_analysis.png",
    )

    df4 = pd.read_csv(exp4_csv)
    metrics_summary = {
        "duration_sec": round(duration, 1),
        "total_params": total_params,
        "trainable_params": trainable_params,
        "non_trainable_params": non_trainable_params,
        **summarize_checkpoint(df4),
        "best_val_loss": round(float(df4["val_loss"].min()), 4),
        "best_val_loss_epoch": int(df4["val_loss"].idxmin() + 1),
        "best_val_acc": round(float(df4["val_accuracy"].max()), 4),
        "best_val_acc_epoch": int(df4["val_accuracy"].idxmax() + 1),
        "final_train_loss": round(float(df4["loss"].iloc[-1]), 4),
        "final_val_loss": round(float(df4["val_loss"].iloc[-1]), 4),
        "final_train_acc": round(float(df4["accuracy"].iloc[-1]), 4),
        "final_val_acc": round(float(df4["val_accuracy"].iloc[-1]), 4),
        "generalization_gap": round(float(df4["accuracy"].iloc[-1] - df4["val_accuracy"].iloc[-1]), 4),
        "epoch_train_acc_80": first_epoch_reaching(df4, "accuracy", 0.80),
        "epoch_train_acc_90": first_epoch_reaching(df4, "accuracy", 0.90),
        "epoch_train_acc_95": first_epoch_reaching(df4, "accuracy", 0.95),
        "official": {
            "test_loss": round(res_official["test_loss"], 4),
            "test_accuracy": round(res_official["test_accuracy"], 4),
            "macro_precision": round(res_official["macro_precision"], 4),
            "macro_recall": round(res_official["macro_recall"], 4),
            "macro_f1": round(res_official["macro_f1"], 4),
            "weighted_precision": round(res_official["weighted_precision"], 4),
            "weighted_recall": round(res_official["weighted_recall"], 4),
            "weighted_f1": round(res_official["weighted_f1"], 4),
            "confusion_matrix": res_official["confusion_matrix"].tolist(),
            "report_dict": res_official["classification_report_dict"],
            "report_text": res_official["classification_report_text"],
        },
        "clean": {
            "test_loss": round(res_clean["test_loss"], 4),
            "test_accuracy": round(res_clean["test_accuracy"], 4),
            "macro_precision": round(res_clean["macro_precision"], 4),
            "macro_recall": round(res_clean["macro_recall"], 4),
            "macro_f1": round(res_clean["macro_f1"], 4),
            "weighted_f1": round(res_clean["weighted_f1"], 4),
            "confusion_matrix": res_clean["confusion_matrix"].tolist(),
        },
    }

    with open(rep_exp_dir / "exp4_metrics.json", "w", encoding="utf-8") as f:
        json.dump(metrics_summary, f, indent=2)
    print(f"Saved metrics to: {rep_exp_dir / 'exp4_metrics.json'}")
    print("\nSELESAI: Experiment 4 (CNN + Batch Normalization) berhasil dieksekusi!")


if __name__ == "__main__":
    main()
