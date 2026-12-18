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

from scripts.utils import set_seed, plot_learning_curves, plot_confusion_matrix, CLASSES
from scripts.data import create_dataset
from scripts.models import build_baseline_cnn
from scripts.train import train_model, summarize_checkpoint
from scripts.evaluate import evaluate_model


def main():
    print("=" * 60)
    print("EXPERIMENT 1 — BASELINE CNN RUNNER")
    print("=" * 60)

    # 1. Set seed
    set_seed(42)
    print("[1/5] Random seed konsisten ditetapkan ke 42.")

    # 2. Load datasets
    manifest_dir = ROOT / "data" / "processed" / "manifests"
    print("[2/5] Memuat dataset tf.data...")
    train_ds = create_dataset(manifest_dir / "train_cleaned.csv", img_size=(128, 128), batch_size=32, shuffle=True, cache=True)
    val_ds = create_dataset(manifest_dir / "val.csv", img_size=(128, 128), batch_size=32, shuffle=False, cache=True)
    test_ds = create_dataset(manifest_dir / "test.csv", img_size=(128, 128), batch_size=32, shuffle=False, cache=True)
    test_clean_ds = create_dataset(manifest_dir / "test_clean.csv", img_size=(128, 128), batch_size=32, shuffle=False, cache=True)

    # 3. Build model
    print("[3/5] Membangun Baseline CNN (2 Conv Block + Dense 128)...")
    model = build_baseline_cnn(input_shape=(128, 128, 3), num_classes=5)
    model.summary()

    # 4. Train model 30 epochs
    print("[4/5] Memulai pelatihan 30 epoch (Adam, lr=0.001)...")
    history, duration = train_model(
        model=model,
        train_ds=train_ds,
        val_ds=val_ds,
        epochs=30,
        lr=0.001,
        exp_name="exp1_baseline",
        verbose=2,  # 1 line per epoch, clean and fast
    )
    print(f"Pelatihan selesai dalam {duration / 60:.2f} menit ({duration:.1f} detik).")

    # 5. Save learning curves
    fig_dir = ROOT / "reports" / "figures"
    fig_dir.mkdir(parents=True, exist_ok=True)
    print("Menyimpan kurva belajar...")
    plot_learning_curves(history, save_path=fig_dir / "exp1_learning_curve.png")

    # 6. Evaluate model
    print("[5/5] Mengevaluasi model terbaik pada Test Set...")
    best_model = tf.keras.models.load_model(ROOT / "models" / "exp1_baseline.keras")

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
        save_path=fig_dir / "exp1_confusion_matrix.png",
        title="Baseline CNN Confusion Matrix (Test Resmi 718)",
    )

    # Save metrics JSON for reporting
    df1 = pd.read_csv(ROOT / "logs" / "exp1_baseline_history.csv")
    metrics_summary = {
        "duration_sec": round(duration, 1),
        **summarize_checkpoint(df1),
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
    with open(rep_exp_dir / "exp1_metrics.json", "w", encoding="utf-8") as f:
        json.dump(metrics_summary, f, indent=2)

    print("\nSeluruh evaluasi Experiment 1 selesai dan tersimpan!")


if __name__ == "__main__":
    main()

