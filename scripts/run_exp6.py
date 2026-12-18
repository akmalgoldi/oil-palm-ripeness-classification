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

from scripts.utils import generate_error_analysis_plot, set_seed, CLASSES
from scripts.data import create_dataset
from scripts.models import (
    build_mobilenetv2_feature_extractor,
    prepare_mobilenetv2_finetuning,
)
from scripts.train import train_model, summarize_checkpoint, checkpoint_selection_key
from scripts.evaluate import evaluate_model


def plot_continuous_learning_curves(csv_6a: Path, csv_6b: Path, save_path: Path) -> None:
    """Plot kurva pembelajaran kontinu dari Tahap 6A (Feature Extraction) -> Tahap 6B (Fine-Tuning)."""
    df6a = pd.read_csv(csv_6a)
    df6b = pd.read_csv(csv_6b)

    n6a = len(df6a)
    total_ep = n6a + len(df6b)
    epochs_all = list(range(1, total_ep + 1))

    tr_loss = pd.concat([df6a["loss"], df6b["loss"]], ignore_index=True)
    val_loss = pd.concat([df6a["val_loss"], df6b["val_loss"]], ignore_index=True)
    tr_acc = pd.concat([df6a["accuracy"], df6b["accuracy"]], ignore_index=True) * 100
    val_acc = pd.concat([df6a["val_accuracy"], df6b["val_accuracy"]], ignore_index=True) * 100

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5.0), dpi=180)

    ax1.plot(epochs_all, tr_loss, label="Training Loss", color="#1f77b4", lw=2.2)
    ax1.plot(epochs_all, val_loss, label="Validation Loss", color="#d62728", lw=2.2)
    ax1.axvline(n6a + 0.5, color="#2ca02c", linestyle="--", lw=1.8, label="Mulai Fine-Tuning (6B)")
    ax1.set_title("Loss: Feature Extraction (6A) -> Fine-Tuning (6B)", fontsize=11, fontweight="bold")
    ax1.set_xlabel("Total Epoch")
    ax1.set_ylabel("Cross-Entropy Loss")
    ax1.grid(True, linestyle="--", alpha=0.5)
    ax1.legend(fontsize=9, loc="upper right")

    ax2.plot(epochs_all, tr_acc, label="Training Accuracy", color="#1f77b4", lw=2.2)
    ax2.plot(epochs_all, val_acc, label="Validation Accuracy", color="#2ca02c", lw=2.2)
    ax2.axvline(n6a + 0.5, color="#d62728", linestyle="--", lw=1.8, label="Mulai Fine-Tuning (6B)")
    ax2.set_title("Accuracy: Feature Extraction (6A) -> Fine-Tuning (6B)", fontsize=11, fontweight="bold")
    ax2.set_xlabel("Total Epoch")
    ax2.set_ylabel("Accuracy (%)")
    ax2.grid(True, linestyle="--", alpha=0.5)
    ax2.legend(fontsize=9, loc="lower right")

    plt.tight_layout()
    save_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(save_path, dpi=180, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved continuous learning curve to: {save_path}")


def plot_cm_side_by_side(cm6a: np.ndarray, cm6b: np.ndarray, save_path: Path) -> None:
    """Plot Confusion Matrix 6A vs 6B secara berdampingan."""
    fig, axes = plt.subplots(1, 2, figsize=(13, 5.6), dpi=180)
    items = [
        (cm6a, "Exp 6A: Feature Extraction (Test Resmi 718)"),
        (cm6b, "Exp 6B: Fine-Tuning (Test Resmi 718)"),
    ]

    for idx, (cm, title) in enumerate(items):
        ax = axes[idx]
        im = ax.imshow(cm, interpolation="nearest", cmap=plt.cm.Blues)
        fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
        ax.set(
            xticks=np.arange(cm.shape[1]),
            yticks=np.arange(cm.shape[0]),
            xticklabels=CLASSES,
            yticklabels=CLASSES,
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
    save_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(save_path, dpi=180, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved 6A vs 6B confusion matrices to: {save_path}")


def plot_exp1_to_6_comparison(summary_rows: list[dict], save_path: Path) -> None:
    """Plot grafik batang perbandingan Test Accuracy dan Macro F1 dari Exp 1 hingga Exp 6B."""
    labels = [r["name"] for r in summary_rows]
    accs = [r["test_acc"] * 100 for r in summary_rows]
    f1s = [r["macro_f1"] * 100 for r in summary_rows]

    x = np.arange(len(labels))
    width = 0.36

    fig, ax = plt.subplots(figsize=(12.5, 5.5), dpi=180)
    rects1 = ax.bar(x - width / 2, accs, width, label="Test Accuracy (%)", color="#1f77b4")
    rects2 = ax.bar(x + width / 2, f1s, width, label="Macro F1 (%)", color="#2ca02c")

    ax.set_ylabel("Skor (%)")
    ax.set_title("Perbandingan Performa: CNN from Scratch (Exp 1–5) vs Transfer Learning (Exp 6)", fontsize=12, fontweight="bold")
    ax.set_xticks(x)
    ax.set_xticklabels(labels, rotation=18, ha="right")
    ax.set_ylim(0, max(max(accs), max(f1s)) + 14)
    ax.grid(True, axis="y", linestyle="--", alpha=0.5)
    ax.legend(loc="upper left")

    for rect in rects1:
        h = rect.get_height()
        ax.annotate(f"{h:.1f}%", xy=(rect.get_x() + rect.get_width() / 2, h), xytext=(0, 3), textcoords="offset points", ha="center", va="bottom", fontsize=8.5, fontweight="bold")
    for rect in rects2:
        h = rect.get_height()
        ax.annotate(f"{h:.1f}%", xy=(rect.get_x() + rect.get_width() / 2, h), xytext=(0, 3), textcoords="offset points", ha="center", va="bottom", fontsize=8.5)

    plt.tight_layout()
    save_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(save_path, dpi=180, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved Exp 1-6 comparison bar chart to: {save_path}")


def summarize_stage(df_hist: pd.DataFrame, duration: float, model: tf.keras.Model, eval_off: dict, eval_cln: dict) -> dict:
    tr_p = int(sum(w.shape.num_elements() for w in model.trainable_weights))
    ntr_p = int(sum(w.shape.num_elements() for w in model.non_trainable_weights))
    return {
        "epochs_run": int(len(df_hist)),
        "duration_sec": round(float(duration), 1),
        "total_params": int(model.count_params()),
        "trainable_params": tr_p,
        "non_trainable_params": ntr_p,
        **summarize_checkpoint(df_hist),
        "best_val_loss": round(float(df_hist["val_loss"].min()), 4),
        "best_val_loss_epoch": int(df_hist["val_loss"].idxmin() + 1),
        "best_val_acc": round(float(df_hist["val_accuracy"].max()), 4),
        "best_val_acc_epoch": int(df_hist["val_accuracy"].idxmax() + 1),
        "final_train_acc": round(float(df_hist["accuracy"].iloc[-1]), 4),
        "final_val_acc": round(float(df_hist["val_accuracy"].iloc[-1]), 4),
        "final_train_loss": round(float(df_hist["loss"].iloc[-1]), 4),
        "final_val_loss": round(float(df_hist["val_loss"].iloc[-1]), 4),
        "generalization_gap": round(float(df_hist["accuracy"].iloc[-1] - df_hist["val_accuracy"].iloc[-1]), 4),
        "official": {
            "test_loss": round(eval_off["test_loss"], 4),
            "test_accuracy": round(eval_off["test_accuracy"], 4),
            "macro_precision": round(eval_off["macro_precision"], 4),
            "macro_recall": round(eval_off["macro_recall"], 4),
            "macro_f1": round(eval_off["macro_f1"], 4),
            "weighted_precision": round(eval_off["weighted_precision"], 4),
            "weighted_recall": round(eval_off["weighted_recall"], 4),
            "weighted_f1": round(eval_off["weighted_f1"], 4),
            "confusion_matrix": eval_off["confusion_matrix"].tolist(),
            "report_dict": eval_off["classification_report_dict"],
        },
        "clean": {
            "test_loss": round(eval_cln["test_loss"], 4),
            "test_accuracy": round(eval_cln["test_accuracy"], 4),
            "macro_precision": round(eval_cln["macro_precision"], 4),
            "macro_recall": round(eval_cln["macro_recall"], 4),
            "macro_f1": round(eval_cln["macro_f1"], 4),
            "weighted_f1": round(eval_cln["weighted_f1"], 4),
            "confusion_matrix": eval_cln["confusion_matrix"].tolist(),
        },
    }


def main() -> None:
    print("=" * 72)
    print("EKSEKUSI EXPERIMENT 6: TRANSFER LEARNING (MOBILENETV2)")
    print("Tahap 6A: Feature Extraction | Tahap 6B: Partial Fine-Tuning")
    print("=" * 72)

    set_seed(42)
    manifest_dir = ROOT / "data" / "processed" / "manifests"
    models_dir = ROOT / "models"
    logs_dir = ROOT / "logs"
    fig_dir = ROOT / "reports" / "figures"
    rep_exp_dir = ROOT / "reports" / "experiments"

    fig_dir.mkdir(parents=True, exist_ok=True)
    rep_exp_dir.mkdir(parents=True, exist_ok=True)

    # 1. Load 224x224 datasets ([0, 255] with global shuffle_buffer=3286)
    print("\n[1/5] Memuat dataset 224x224 (rescale=False, global shuffle_buffer=3286)...")
    train_ds = create_dataset(
        manifest_dir / "train_cleaned.csv",
        img_size=(224, 224),
        batch_size=32,
        shuffle=True,
        cache=True,
        augment=False,
        seed=42,
        rescale=False,
        shuffle_buffer=3286,
    )
    val_ds = create_dataset(
        manifest_dir / "val.csv",
        img_size=(224, 224),
        batch_size=32,
        shuffle=False,
        cache=True,
        augment=False,
        rescale=False,
    )
    test_ds = create_dataset(
        manifest_dir / "test.csv",
        img_size=(224, 224),
        batch_size=32,
        shuffle=False,
        cache=True,
        augment=False,
        rescale=False,
    )
    test_clean_ds = create_dataset(
        manifest_dir / "test_clean.csv",
        img_size=(224, 224),
        batch_size=32,
        shuffle=False,
        cache=True,
        augment=False,
        rescale=False,
    )

    # 2. Stage 6A: Feature Extraction
    print("\n[2/5] Tahap 6A: Feature Extraction (MobileNetV2 beku, lr=1e-3, max 15 epoch)...")
    model_6a = build_mobilenetv2_feature_extractor(
        input_shape=(224, 224, 3), num_classes=5, dropout_rate=0.2
    )
    tr_6a = sum(w.shape.num_elements() for w in model_6a.trainable_weights)
    ntr_6a = sum(w.shape.num_elements() for w in model_6a.non_trainable_weights)
    print(f"Verifikasi Parameter 6A -> Trainable: {tr_6a:,} | Non-trainable: {ntr_6a:,}")
    assert tr_6a == 6405, f"Expected 6405 trainable params in 6A, got {tr_6a}"
    model_6a.summary()

    _, dur_6a = train_model(
        model=model_6a,
        train_ds=train_ds,
        val_ds=val_ds,
        epochs=15,
        lr=1e-3,
        exp_name="exp6a_feature_extraction",
        verbose=2,
        early_stopping=True,
        patience=3,
    )
    print(f"Selesai 6A dalam {dur_6a / 60:.2f} menit ({dur_6a:.1f} detik).")

    best_6a = tf.keras.models.load_model(models_dir / "exp6a_feature_extraction.keras")
    eval_6a_off = evaluate_model(best_6a, test_ds, CLASSES)
    eval_6a_cln = evaluate_model(best_6a, test_clean_ds, CLASSES)
    df_6a = pd.read_csv(logs_dir / "exp6a_feature_extraction_history.csv")
    metrics_6a = summarize_stage(df_6a, dur_6a, best_6a, eval_6a_off, eval_6a_cln)

    print(f"6A Test Resmi Acc: {eval_6a_off['test_accuracy']*100:.2f}% | Macro F1: {eval_6a_off['macro_f1']:.4f} | Test Loss: {eval_6a_off['test_loss']:.4f}")

    # 3. Stage 6B: Fine-Tuning (from trained 6A checkpoint!)
    print("\n[3/5] Tahap 6B: Fine-Tuning (buka 30 layer akhir backbone, BN tetap beku, lr=1e-5)...")
    set_seed(42)
    fine_model = tf.keras.models.load_model(models_dir / "exp6a_feature_extraction.keras")
    fine_model = prepare_mobilenetv2_finetuning(fine_model, unfreeze_last_n=30)

    base = next(l for l in fine_model.layers if isinstance(l, tf.keras.Model))
    bn_trainable = sum(
        1 for l in base.layers if isinstance(l, tf.keras.layers.BatchNormalization) and l.trainable
    )
    tr_6b = sum(w.shape.num_elements() for w in fine_model.trainable_weights)
    ntr_6b = sum(w.shape.num_elements() for w in fine_model.non_trainable_weights)
    print(f"Verifikasi Parameter 6B -> Trainable: {tr_6b:,} | Non-trainable: {ntr_6b:,} | BN Trainable: {bn_trainable}")
    assert bn_trainable == 0, "Ada layer BatchNormalization di backbone yang ikut terbuka!"

    _, dur_6b = train_model(
        model=fine_model,
        train_ds=train_ds,
        val_ds=val_ds,
        epochs=15,
        lr=1e-5,
        exp_name="exp6b_fine_tuning",
        verbose=2,
        early_stopping=True,
        patience=3,
    )
    print(f"Selesai 6B dalam {dur_6b / 60:.2f} menit ({dur_6b:.1f} detik).")

    best_6b = tf.keras.models.load_model(models_dir / "exp6b_fine_tuning.keras")
    eval_6b_off = evaluate_model(best_6b, test_ds, CLASSES)
    eval_6b_cln = evaluate_model(best_6b, test_clean_ds, CLASSES)
    df_6b = pd.read_csv(logs_dir / "exp6b_fine_tuning_history.csv")
    metrics_6b = summarize_stage(df_6b, dur_6b, best_6b, eval_6b_off, eval_6b_cln)

    print(f"6B Test Resmi Acc: {eval_6b_off['test_accuracy']*100:.2f}% | Macro F1: {eval_6b_off['macro_f1']:.4f} | Test Loss: {eval_6b_off['test_loss']:.4f}")

    # 4. Select best TL model strictly from saved checkpoint metrics on Validation Set
    best_stage = (
        "6B"
        if checkpoint_selection_key(metrics_6b) > checkpoint_selection_key(metrics_6a)
        else "6A"
    )
    print(f"\n[4/5] Model Transfer Learning Terpilih berdasarkan Validasi: Tahap {best_stage}")

    # 5. Comparison with Exp 1-5 & Visualizations
    print("\n[5/5] Menghasilkan grafik komparatif Exp 1-6 dan menyimpan metrics JSON...")
    e1 = json.load(open(rep_exp_dir / "exp1_metrics.json", encoding="utf-8"))["official"]
    e2 = json.load(open(rep_exp_dir / "exp2_metrics.json", encoding="utf-8"))["official"]
    e3 = json.load(open(rep_exp_dir / "exp3_metrics.json", encoding="utf-8"))["0.5"]["official"]
    e4 = json.load(open(rep_exp_dir / "exp4_metrics.json", encoding="utf-8"))["official"]
    e5 = json.load(open(rep_exp_dir / "exp5_metrics.json", encoding="utf-8"))["variants"]["0.0001"]["official"]

    comparison_rows = [
        {"name": "Exp 1: Baseline", "test_acc": e1["test_accuracy"], "macro_f1": e1["macro_f1"], "test_loss": e1["test_loss"]},
        {"name": "Exp 2: Augmentasi", "test_acc": e2["test_accuracy"], "macro_f1": e2["macro_f1"], "test_loss": e2["test_loss"]},
        {"name": "Exp 3: Dropout 0.5", "test_acc": e3["test_accuracy"], "macro_f1": e3["macro_f1"], "test_loss": e3["test_loss"]},
        {"name": "Exp 4: Batch Norm", "test_acc": e4["test_accuracy"], "macro_f1": e4["macro_f1"], "test_loss": e4["test_loss"]},
        {"name": "Exp 5: LR 1e-4", "test_acc": e5["test_accuracy"], "macro_f1": e5["macro_f1"], "test_loss": e5["test_loss"]},
        {"name": "Exp 6A: MobileNetV2 FE", "test_acc": metrics_6a["official"]["test_accuracy"], "macro_f1": metrics_6a["official"]["macro_f1"], "test_loss": metrics_6a["official"]["test_loss"]},
        {"name": "Exp 6B: MobileNetV2 FT", "test_acc": metrics_6b["official"]["test_accuracy"], "macro_f1": metrics_6b["official"]["macro_f1"], "test_loss": metrics_6b["official"]["test_loss"]},
    ]

    plot_continuous_learning_curves(
        logs_dir / "exp6a_feature_extraction_history.csv",
        logs_dir / "exp6b_fine_tuning_history.csv",
        fig_dir / "exp6_learning_curves.png",
    )
    plot_cm_side_by_side(
        eval_6a_off["confusion_matrix"],
        eval_6b_off["confusion_matrix"],
        fig_dir / "exp6_confusion_matrices.png",
    )
    plot_exp1_to_6_comparison(comparison_rows, fig_dir / "exp6_vs_scratch_comparison.png")

    selected_model = best_6b if best_stage == "6B" else best_6a
    generate_error_analysis_plot(
        selected_model,
        manifest_dir / "test.csv",
        ROOT / "data" / "raw",
        fig_dir / "exp6_error_analysis.png",
        rescale=False,
    )

    payload = {
        "backbone": "MobileNetV2 (ImageNet)",
        "input_shape": [224, 224, 3],
        "selected_best_stage_by_val": best_stage,
        "exp6a": metrics_6a,
        "exp6b": metrics_6b,
        "comparison_exp1_to_6": comparison_rows,
    }
    with open(rep_exp_dir / "exp6_metrics.json", "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2)
    print(f"Saved metrics to: {rep_exp_dir / 'exp6_metrics.json'}")
    print("\nSELESAI: Experiment 6 (Transfer Learning 6A & 6B) berhasil dieksekusi!")


if __name__ == "__main__":
    main()
