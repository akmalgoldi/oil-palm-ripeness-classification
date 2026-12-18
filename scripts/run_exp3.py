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

from scripts.utils import generate_error_analysis_plot, set_seed, CLASSES
from scripts.data import create_dataset
from scripts.models import build_dropout_cnn
from scripts.train import train_model, summarize_checkpoint, checkpoint_selection_key
from scripts.evaluate import evaluate_model


def plot_all_learning_curves(histories: dict[float, pd.DataFrame], save_path: Path):
    """Plot perbandingan 4 kurva learning (0.0, 0.2, 0.3, 0.5) secara berdampingan."""
    fig, axes = plt.subplots(2, 2, figsize=(14, 10), dpi=180)
    
    colors = {
        0.0: "#1f77b4",  # Blue
        0.2: "#ff7f0e",  # Orange
        0.3: "#2ca02c",  # Green
        0.5: "#d62728",  # Red
    }

    # 1. Training Loss
    ax1 = axes[0, 0]
    for rate, df in histories.items():
        epochs = range(1, len(df) + 1)
        lbl = f"Baseline (0.0)" if rate == 0.0 else f"Dropout {rate}"
        ax1.plot(epochs, df["loss"], label=lbl, color=colors[rate], lw=2)
    ax1.set_title("Perbandingan Training Loss", fontsize=11, fontweight="bold")
    ax1.set_xlabel("Epoch")
    ax1.set_ylabel("Loss")
    ax1.grid(True, linestyle="--", alpha=0.5)
    ax1.legend(fontsize=9)

    # 2. Validation Loss
    ax2 = axes[0, 1]
    for rate, df in histories.items():
        epochs = range(1, len(df) + 1)
        lbl = f"Baseline (0.0)" if rate == 0.0 else f"Dropout {rate}"
        ax2.plot(epochs, df["val_loss"], label=lbl, color=colors[rate], lw=2)
    ax2.set_title("Perbandingan Validation Loss (Stabilitas)", fontsize=11, fontweight="bold")
    ax2.set_xlabel("Epoch")
    ax2.set_ylabel("Validation Loss")
    ax2.grid(True, linestyle="--", alpha=0.5)
    ax2.legend(fontsize=9)

    # 3. Training Accuracy
    ax3 = axes[1, 0]
    for rate, df in histories.items():
        epochs = range(1, len(df) + 1)
        lbl = f"Baseline (0.0)" if rate == 0.0 else f"Dropout {rate}"
        ax3.plot(epochs, df["accuracy"] * 100, label=lbl, color=colors[rate], lw=2)
    ax3.set_title("Perbandingan Training Accuracy", fontsize=11, fontweight="bold")
    ax3.set_xlabel("Epoch")
    ax3.set_ylabel("Accuracy (%)")
    ax3.grid(True, linestyle="--", alpha=0.5)
    ax3.legend(fontsize=9)

    # 4. Validation Accuracy
    ax4 = axes[1, 1]
    for rate, df in histories.items():
        epochs = range(1, len(df) + 1)
        lbl = f"Baseline (0.0)" if rate == 0.0 else f"Dropout {rate}"
        ax4.plot(epochs, df["val_accuracy"] * 100, label=lbl, color=colors[rate], lw=2)
    ax4.set_title("Perbandingan Validation Accuracy", fontsize=11, fontweight="bold")
    ax4.set_xlabel("Epoch")
    ax4.set_ylabel("Validation Accuracy (%)")
    ax4.grid(True, linestyle="--", alpha=0.5)
    ax4.legend(fontsize=9)

    plt.tight_layout(h_pad=2.2)
    save_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(save_path, dpi=180, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved all learning curves to: {save_path}")


def plot_gap_comparison(histories: dict[float, pd.DataFrame], save_path: Path):
    """Plot dinamika generalization gap (Train Acc - Val Acc) sepanjang epoch."""
    fig, ax = plt.subplots(figsize=(10, 5), dpi=180)
    colors = {0.0: "#1f77b4", 0.2: "#ff7f0e", 0.3: "#2ca02c", 0.5: "#d62728"}

    for rate, df in histories.items():
        epochs = range(1, len(df) + 1)
        gap = (df["accuracy"] - df["val_accuracy"]) * 100
        lbl = f"Baseline (0.0)" if rate == 0.0 else f"Dropout {rate}"
        ax.plot(epochs, gap, label=lbl, color=colors[rate], lw=2.2)

    ax.axhline(0, color="gray", linestyle=":", alpha=0.7)
    ax.set_title("Dinamika Generalization Gap (Train Acc - Val Acc)", fontsize=12, fontweight="bold")
    ax.set_xlabel("Epoch")
    ax.set_ylabel("Generalization Gap (Poin Persentase)")
    ax.grid(True, linestyle="--", alpha=0.5)
    ax.legend(fontsize=10, loc="upper left")

    plt.tight_layout(h_pad=2.2)
    save_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(save_path, dpi=180, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved gap comparison plot to: {save_path}")


def plot_comparative_confusion_matrices(cms: dict[float, np.ndarray], class_names: list[str], save_path: Path):
    """Plot 4 confusion matrix (0.0, 0.2, 0.3, 0.5) dalam satu grid 2x2."""
    fig, axes = plt.subplots(2, 2, figsize=(13, 11), dpi=180)
    rates = [0.0, 0.2, 0.3, 0.5]

    for idx, rate in enumerate(rates):
        ax = axes[idx // 2, idx % 2]
        cm = cms[rate]
        im = ax.imshow(cm, interpolation="nearest", cmap=plt.cm.Blues)
        fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)

        title = "Baseline CNN (Rate 0.0)" if rate == 0.0 else f"CNN + Dropout {rate}"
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

    plt.tight_layout(h_pad=2.2)
    save_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(save_path, dpi=180, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved comparative confusion matrices to: {save_path}")


def main():
    print("=" * 70)
    print("EKSEKUSI EXPERIMENT 3: CNN + DROPOUT REGULARIZATION")
    print("Variasi Dropout Rate: 0.0 (Baseline), 0.2, 0.3, 0.5")
    print("=" * 70)

    manifest_dir = ROOT / "data" / "processed" / "manifests"
    models_dir = ROOT / "models"
    logs_dir = ROOT / "logs"
    fig_dir = ROOT / "reports" / "figures"
    rep_exp_dir = ROOT / "reports" / "experiments"

    models_dir.mkdir(parents=True, exist_ok=True)
    logs_dir.mkdir(parents=True, exist_ok=True)
    fig_dir.mkdir(parents=True, exist_ok=True)
    rep_exp_dir.mkdir(parents=True, exist_ok=True)

    # 1. Dataset setup (Cleaned Train without augmentation to isolate Dropout)
    print("\n[1/5] Memuat dataset (Train Cleaned, Val, Test Resmi & Bersih)...")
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

    rates = [0.2, 0.3, 0.5]
    all_rates = [0.0, 0.2, 0.3, 0.5]
    durations = {}

    # 2. Train dropout models
    for rate in rates:
        tag = str(rate).replace(".", "_")
        exp_name = f"exp3_dropout_{tag}"
        model_file = models_dir / f"{exp_name}.keras"
        log_file = logs_dir / f"{exp_name}_history.csv"

        print(f"\n[2/5] Memulai pelatihan: {exp_name} (Dropout Rate = {rate})...")
        set_seed(42)  # Reset seed for exact identical weight initialization

        model = build_dropout_cnn(input_shape=(128, 128, 3), num_classes=5, dropout_rate=rate)
        if rate == 0.2:
            model.summary()

        history, duration = train_model(
            model=model,
            train_ds=train_ds,
            val_ds=val_ds,
            epochs=30,
            lr=0.001,
            exp_name=exp_name,
            verbose=2,
        )
        durations[rate] = duration
        print(f"Selesai {exp_name}: durasi {duration / 60:.2f} menit ({duration:.1f} detik).")

    # 3. Collect histories & metrics for all rates (including 0.0)
    print("\n[3/5] Membaca log history dan mengevaluasi seluruh varian model...")
    histories = {}
    cms = {}
    metrics_summary = {}

    # Load baseline history
    histories[0.0] = pd.read_csv(logs_dir / "exp1_baseline_history.csv")
    for rate in rates:
        tag = str(rate).replace(".", "_")
        histories[rate] = pd.read_csv(logs_dir / f"exp3_dropout_{tag}_history.csv")

    # Evaluate each model on test set
    models_to_eval = {
        0.0: models_dir / "exp1_baseline.keras",
        0.2: models_dir / "exp3_dropout_0_2.keras",
        0.3: models_dir / "exp3_dropout_0_3.keras",
        0.5: models_dir / "exp3_dropout_0_5.keras",
    }

    for rate, path in models_to_eval.items():
        print(f"\nEvaluasi Model Rate {rate} ({path.name})...")
        m = tf.keras.models.load_model(path)
        eval_official = evaluate_model(m, test_ds, CLASSES)
        eval_clean = evaluate_model(m, test_clean_ds, CLASSES)

        cms[rate] = eval_official["confusion_matrix"]
        df_hist = histories[rate]

        best_val_loss = float(df_hist["val_loss"].min())
        best_val_loss_epoch = int(df_hist["val_loss"].idxmin() + 1)
        best_val_acc = float(df_hist["val_accuracy"].max())
        best_val_acc_epoch = int(df_hist["val_accuracy"].idxmax() + 1)

        final_train_acc = float(df_hist["accuracy"].iloc[-1])
        final_val_acc = float(df_hist["val_accuracy"].iloc[-1])
        final_train_loss = float(df_hist["loss"].iloc[-1])
        final_val_loss = float(df_hist["val_loss"].iloc[-1])
        gen_gap = float(final_train_acc - final_val_acc)
        ckpt = summarize_checkpoint(df_hist)

        metrics_summary[str(rate)] = {
            "dropout_rate": rate,
            **ckpt,
            "best_val_loss": round(best_val_loss, 4),
            "best_val_loss_epoch": best_val_loss_epoch,
            "best_val_acc": round(best_val_acc, 4),
            "best_val_acc_epoch": best_val_acc_epoch,
            "final_train_loss": round(final_train_loss, 4),
            "final_val_loss": round(final_val_loss, 4),
            "final_train_acc": round(final_train_acc, 4),
            "final_val_acc": round(final_val_acc, 4),
            "generalization_gap": round(gen_gap, 4),
            "duration_sec": round(durations.get(rate, 0.0), 1),
            "official": {
                "test_loss": round(eval_official["test_loss"], 4),
                "test_accuracy": round(eval_official["test_accuracy"], 4),
                "macro_precision": round(eval_official["macro_precision"], 4),
                "macro_recall": round(eval_official["macro_recall"], 4),
                "macro_f1": round(eval_official["macro_f1"], 4),
                "weighted_f1": round(eval_official["weighted_f1"], 4),
                "confusion_matrix": eval_official["confusion_matrix"].tolist(),
                "report_dict": eval_official["classification_report_dict"],
            },
            "clean": {
                "test_loss": round(eval_clean["test_loss"], 4),
                "test_accuracy": round(eval_clean["test_accuracy"], 4),
                "macro_precision": round(eval_clean["macro_precision"], 4),
                "macro_recall": round(eval_clean["macro_recall"], 4),
                "macro_f1": round(eval_clean["macro_f1"], 4),
                "weighted_f1": round(eval_clean["weighted_f1"], 4),
                "confusion_matrix": eval_clean["confusion_matrix"].tolist(),
            },
        }

    # 4. Generate Comparative Visualizations
    print("\n[4/5] Menghasilkan grafik komparatif visual...")
    plot_all_learning_curves(histories, fig_dir / "exp3_learning_curves_all.png")
    plot_gap_comparison(histories, fig_dir / "exp3_gap_comparison.png")
    plot_comparative_confusion_matrices(cms, CLASSES, fig_dir / "exp3_confusion_matrices.png")

    # Determine best dropout model strictly from saved checkpoint metrics on Validation Set
    best_rate = max(
        [0.2, 0.3, 0.5],
        key=lambda r: (
            *checkpoint_selection_key(metrics_summary[str(r)]),
            -metrics_summary[str(r)]["checkpoint_gap"],
        ),
    )
    print(f"\nModel Dropout Terbaik berdasarkan Validation Set: Rate {best_rate}")

    best_model_path = models_to_eval[best_rate]
    best_model = tf.keras.models.load_model(best_model_path)
    
    # Save best confusion matrix
    fig_best, ax = plt.subplots(figsize=(6.5, 5.5), dpi=180)
    cm_best = cms[best_rate]
    im = ax.imshow(cm_best, interpolation="nearest", cmap=plt.cm.Blues)
    fig_best.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    ax.set(
        xticks=np.arange(cm_best.shape[1]),
        yticks=np.arange(cm_best.shape[0]),
        xticklabels=CLASSES,
        yticklabels=CLASSES,
        title=f"CNN + Dropout {best_rate} Confusion Matrix (Test Resmi 718)",
        ylabel="True Label (Aktual)",
        xlabel="Predicted Label (Prediksi)",
    )
    plt.setp(ax.get_xticklabels(), rotation=30, ha="right", rotation_mode="anchor")
    thresh = cm_best.max() / 2.0
    for i in range(cm_best.shape[0]):
        for j in range(cm_best.shape[1]):
            val = cm_best[i, j]
            ax.text(j, i, f"{val}", ha="center", va="center", color="white" if val > thresh else "black", fontweight="bold")
    plt.tight_layout(h_pad=2.2)
    fig_best.savefig(fig_dir / "exp3_best_confusion_matrix.png", dpi=180, bbox_inches="tight")
    plt.close(fig_best)

    # Save error analysis plot
    generate_error_analysis_plot(
        best_model,
        manifest_dir / "test.csv",
        ROOT / "data" / "raw",
        fig_dir / "exp3_error_analysis.png",
    )

    # Save metrics JSON
    with open(rep_exp_dir / "exp3_metrics.json", "w", encoding="utf-8") as f:
        json.dump(metrics_summary, f, indent=2)
    print(f"Saved metrics summary to: {rep_exp_dir / 'exp3_metrics.json'}")

    print("\n" + "=" * 70)
    print("EKSEKUSI EXPERIMENT 3 SELESAI DENGAN SUKSES!")
    print("=" * 70)


if __name__ == "__main__":
    main()
