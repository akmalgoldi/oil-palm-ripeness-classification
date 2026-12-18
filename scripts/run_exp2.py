import sys
import time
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

from scripts.utils import generate_error_analysis_plot, set_seed, plot_learning_curves, plot_confusion_matrix, CLASSES
from scripts.data import create_dataset
from scripts.models import build_baseline_cnn
from scripts.train import train_model, summarize_checkpoint
from scripts.evaluate import evaluate_model


def plot_comparative_curves(exp1_csv: Path, exp2_csv: Path, save_path: Path):
    df1 = pd.read_csv(exp1_csv)
    df2 = pd.read_csv(exp2_csv)
    epochs = range(1, len(df2) + 1)

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 4.8), dpi=180)

    # 1. Loss comparison
    ax1.plot(epochs, df1["loss"], label="Exp 1: Baseline Train Loss", color="#1f77b4", linestyle="--", alpha=0.7)
    ax1.plot(epochs, df1["val_loss"], label="Exp 1: Baseline Val Loss", color="#d62728", linestyle="--", alpha=0.7)
    ax1.plot(epochs, df2["loss"], label="Exp 2: Augmentation Train Loss", color="#1f77b4", lw=2)
    ax1.plot(epochs, df2["val_loss"], label="Exp 2: Augmentation Val Loss", color="#d62728", lw=2)
    ax1.set_title("Perbandingan Loss (Baseline vs Augmentasi)", fontsize=11, fontweight="bold")
    ax1.set_xlabel("Epoch")
    ax1.set_ylabel("Cross-Entropy Loss")
    ax1.grid(True, linestyle="--", alpha=0.5)
    ax1.legend(fontsize=9, loc="upper right")

    # 2. Accuracy comparison
    ax2.plot(epochs, df1["accuracy"], label="Exp 1: Baseline Train Acc", color="#1f77b4", linestyle="--", alpha=0.7)
    ax2.plot(epochs, df1["val_accuracy"], label="Exp 1: Baseline Val Acc", color="#2ca02c", linestyle="--", alpha=0.7)
    ax2.plot(epochs, df2["accuracy"], label="Exp 2: Augmentation Train Acc", color="#1f77b4", lw=2)
    ax2.plot(epochs, df2["val_accuracy"], label="Exp 2: Augmentation Val Acc", color="#2ca02c", lw=2)
    ax2.set_title("Perbandingan Akurasi & Generalization Gap", fontsize=11, fontweight="bold")
    ax2.set_xlabel("Epoch")
    ax2.set_ylabel("Accuracy")
    ax2.grid(True, linestyle="--", alpha=0.5)
    ax2.legend(fontsize=9, loc="lower right")

    plt.tight_layout()
    save_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(save_path, dpi=180, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved comparative learning curve to: {save_path}")


def main():
    print("=" * 60)
    print("EXPERIMENT 2 — CNN + DATA AUGMENTATION RUNNER")
    print("=" * 60)

    # 1. Set seed
    set_seed(42)
    print("[1/5] Random seed konsisten ditetapkan ke 42.")

    # 2. Load datasets
    manifest_dir = ROOT / "data" / "processed" / "manifests"
    print("[2/5] Memuat dataset tf.data dengan Data Augmentation pada Train...")
    train_ds = create_dataset(manifest_dir / "train_cleaned.csv", img_size=(128, 128), batch_size=32, shuffle=True, cache=True, augment=True, seed=42)
    val_ds = create_dataset(manifest_dir / "val.csv", img_size=(128, 128), batch_size=32, shuffle=False, cache=True, augment=False)
    test_ds = create_dataset(manifest_dir / "test.csv", img_size=(128, 128), batch_size=32, shuffle=False, cache=True, augment=False)
    test_clean_ds = create_dataset(manifest_dir / "test_clean.csv", img_size=(128, 128), batch_size=32, shuffle=False, cache=True, augment=False)

    # 3. Build identical baseline architecture
    print("[3/5] Membangun CNN (Arsitektur Identik: 8.408.773 parameter)...")
    model = build_baseline_cnn(input_shape=(128, 128, 3), num_classes=5)
    model.summary()

    # 4. Train model 30 epochs
    print("[4/5] Memulai pelatihan 30 epoch (Adam, lr=0.001, augment=True)...")
    history, duration = train_model(
        model=model,
        train_ds=train_ds,
        val_ds=val_ds,
        epochs=30,
        lr=0.001,
        exp_name="exp2_augmentation",
        verbose=2,
    )
    print(f"Pelatihan selesai dalam {duration / 60:.2f} menit ({duration:.1f} detik).")

    # 5. Plot curves
    fig_dir = ROOT / "reports" / "figures"
    fig_dir.mkdir(parents=True, exist_ok=True)
    exp1_csv = ROOT / "logs" / "exp1_baseline_history.csv"
    exp2_csv = ROOT / "logs" / "exp2_augmentation_history.csv"
    
    if exp1_csv.exists() and exp2_csv.exists():
        plot_comparative_curves(exp1_csv, exp2_csv, fig_dir / "exp2_learning_curve.png")
    else:
        plot_learning_curves(history, save_path=fig_dir / "exp2_learning_curve.png")

    # 6. Evaluate best model
    print("[5/5] Mengevaluasi model terbaik pada Test Set...")
    best_model = tf.keras.models.load_model(ROOT / "models" / "exp2_augmentation.keras")

    res_official = evaluate_model(best_model, test_ds, CLASSES)
    res_clean = evaluate_model(best_model, test_clean_ds, CLASSES)

    print("\n--- HASIL TEST RESMI (718 CITRA) ---")
    print(f"Test Loss        : {res_official['test_loss']:.4f}")
    print(f"Test Accuracy    : {res_official['test_accuracy'] * 100:.2f}%")
    print(f"Macro Precision  : {res_official['macro_precision']:.4f}")
    print(f"Macro Recall     : {res_official['macro_recall']:.4f}")
    print(f"Macro F1-Score   : {res_official['macro_f1']:.4f}")
    print(f"Weighted F1-Score: {res_official['weighted_f1']:.4f}")

    print("\n--- HASIL TEST BERSIH (705 CITRA) ---")
    print(f"Test Loss        : {res_clean['test_loss']:.4f}")
    print(f"Test Accuracy    : {res_clean['test_accuracy'] * 100:.2f}%")
    print(f"Macro F1-Score   : {res_clean['macro_f1']:.4f}")

    # Save confusion matrix
    plot_confusion_matrix(
        res_official["confusion_matrix"],
        CLASSES,
        save_path=fig_dir / "exp2_confusion_matrix.png",
        title="CNN + Augmentation Confusion Matrix (Test Resmi 718)",
    )

    # Save error analysis plot
    generate_error_analysis_plot(
        best_model,
        manifest_dir / "test.csv",
        ROOT / "data" / "raw",
        fig_dir / "exp2_error_analysis.png",
    )

    # Save metrics JSON for reporting
    df2 = pd.read_csv(exp2_csv)
    metrics_summary = {
        "duration_sec": round(duration, 1),
        **summarize_checkpoint(df2),
        "official": {
            "test_loss": round(res_official["test_loss"], 4),
            "test_accuracy": round(res_official["test_accuracy"], 4),
            "macro_precision": round(res_official["macro_precision"], 4),
            "macro_recall": round(res_official["macro_recall"], 4),
            "macro_f1": round(res_official["macro_f1"], 4),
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
            "report_dict": res_clean["classification_report_dict"],
        },
    }

    rep_exp_dir = ROOT / "reports" / "experiments"
    rep_exp_dir.mkdir(parents=True, exist_ok=True)
    with open(rep_exp_dir / "exp2_metrics.json", "w", encoding="utf-8") as f:
        json.dump(metrics_summary, f, indent=2)

    print("\nSeluruh evaluasi Experiment 2 selesai dan tersimpan!")


if __name__ == "__main__":
    main()

