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
from scripts.models import build_baseline_cnn
from scripts.train import train_model, summarize_checkpoint, checkpoint_selection_key
from scripts.evaluate import evaluate_model


LR_CONFIGS = [
    {"lr": 0.00001, "label": "LR 0.00001 (1e-5)", "exp_name": "exp5_lr_0_00001"},
    {"lr": 0.0001, "label": "LR 0.0001 (1e-4)", "exp_name": "exp5_lr_0_0001"},
    {"lr": 0.001, "label": "LR 0.001 (Baseline)", "exp_name": "exp1_baseline"},
    {"lr": 0.01, "label": "LR 0.01 (1e-2)", "exp_name": "exp5_lr_0_01"},
]

COLORS = {
    0.00001: "#9467bd",  # Purple
    0.0001: "#2ca02c",   # Green
    0.001: "#1f77b4",    # Blue (Baseline)
    0.01: "#d62728",     # Red
}


def plot_all_learning_curves(histories: dict[float, pd.DataFrame], save_path: Path) -> None:
    """Plot perbandingan kurva Loss dan Accuracy keempat learning rate selama 30 epoch."""
    fig, axes = plt.subplots(2, 2, figsize=(14, 10), dpi=180)

    for cfg in LR_CONFIGS:
        lr = cfg["lr"]
        df = histories[lr]
        epochs = range(1, len(df) + 1)
        lbl = cfg["label"]
        c = COLORS[lr]

        # Clip extreme exploding loss slightly only if > 10 so curves remain readable, while annotating
        tr_loss = np.clip(df["loss"].values, 0, 10)
        val_loss = np.clip(df["val_loss"].values, 0, 10)

        axes[0, 0].plot(epochs, tr_loss, label=lbl, color=c, lw=2.0)
        axes[0, 1].plot(epochs, val_loss, label=lbl, color=c, lw=2.0)
        axes[1, 0].plot(epochs, df["accuracy"] * 100, label=lbl, color=c, lw=2.0)
        axes[1, 1].plot(epochs, df["val_accuracy"] * 100, label=lbl, color=c, lw=2.0)

    axes[0, 0].set_title("Perbandingan Training Loss", fontsize=11, fontweight="bold")
    axes[0, 0].set_xlabel("Epoch")
    axes[0, 0].set_ylabel("Loss (clipped at 10)")
    axes[0, 0].grid(True, linestyle="--", alpha=0.5)
    axes[0, 0].legend(fontsize=9)

    axes[0, 1].set_title("Perbandingan Validation Loss (Stabilitas)", fontsize=11, fontweight="bold")
    axes[0, 1].set_xlabel("Epoch")
    axes[0, 1].set_ylabel("Validation Loss (clipped at 10)")
    axes[0, 1].grid(True, linestyle="--", alpha=0.5)
    axes[0, 1].legend(fontsize=9)

    axes[1, 0].set_title("Perbandingan Training Accuracy", fontsize=11, fontweight="bold")
    axes[1, 0].set_xlabel("Epoch")
    axes[1, 0].set_ylabel("Accuracy (%)")
    axes[1, 0].grid(True, linestyle="--", alpha=0.5)
    axes[1, 0].legend(fontsize=9)

    axes[1, 1].set_title("Perbandingan Validation Accuracy", fontsize=11, fontweight="bold")
    axes[1, 1].set_xlabel("Epoch")
    axes[1, 1].set_ylabel("Validation Accuracy (%)")
    axes[1, 1].grid(True, linestyle="--", alpha=0.5)
    axes[1, 1].legend(fontsize=9)

    plt.tight_layout()
    save_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(save_path, dpi=180, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved comparative learning curves to: {save_path}")


def plot_comparative_confusion_matrices(cms: dict[float, np.ndarray], save_path: Path) -> None:
    """Plot grid 2x2 Confusion Matrix untuk 4 variasi Learning Rate."""
    fig, axes = plt.subplots(2, 2, figsize=(13, 11), dpi=180)

    for idx, cfg in enumerate(LR_CONFIGS):
        lr = cfg["lr"]
        ax = axes[idx // 2, idx % 2]
        cm = cms[lr]
        im = ax.imshow(cm, interpolation="nearest", cmap=plt.cm.Blues)
        fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)

        ax.set(
            xticks=np.arange(cm.shape[1]),
            yticks=np.arange(cm.shape[0]),
            xticklabels=CLASSES,
            yticklabels=CLASSES,
            title=cfg["label"],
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
    print(f"Saved comparative confusion matrices to: {save_path}")


def plot_single_cm(cm: np.ndarray, title: str, save_path: Path) -> None:
    fig, ax = plt.subplots(figsize=(6.5, 5.5), dpi=180)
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
    print(f"Saved best confusion matrix to: {save_path}")


def main() -> None:
    print("=" * 70)
    print("EKSEKUSI EXPERIMENT 5: CNN + LEARNING-RATE TUNING")
    print("Variasi Learning Rate (Adam): 0.00001, 0.0001, 0.001 (Baseline), 0.01")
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

    durations: dict[float, float] = {}
    diverged_flags: dict[float, bool] = {}

    # 1. Load Baseline (0.001) duration from exp1_metrics.json
    e1_data = json.load(open(rep_exp_dir / "exp1_metrics.json", encoding="utf-8"))
    durations[0.001] = float(e1_data["duration_sec"])
    diverged_flags[0.001] = False

    # 2. Train new LR variants (0.00001, 0.0001, 0.01)
    for cfg in LR_CONFIGS:
        lr = cfg["lr"]
        exp_name = cfg["exp_name"]
        if lr == 0.001:
            print(f"\n[Skip Train] LR {lr} menggunakan model kontrol Exp 1 ({exp_name}.keras).")
            continue

        print(f"\n[Train] Memulai pelatihan {exp_name} (Adam lr={lr}, 30 epoch)...")
        tf.keras.backend.clear_session()
        set_seed(42)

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

        model = build_baseline_cnn(input_shape=(128, 128, 3), num_classes=5)
        _, duration = train_model(
            model=model,
            train_ds=train_ds,
            val_ds=val_ds,
            epochs=30,
            lr=lr,
            exp_name=exp_name,
            verbose=2,
        )
        durations[lr] = float(duration)

        model_path = models_dir / f"{exp_name}.keras"
        if not model_path.exists():
            print(f"WARNING: Checkpoint tidak tersimpan otomatis (kemungkinan NaN val_loss pada lr={lr}). Menyimpan bobot akhir sebagai fallback.")
            model.save(model_path)
            diverged_flags[lr] = True
        else:
            diverged_flags[lr] = False

        print(f"Selesai {exp_name}: durasi {duration / 60:.2f} menit ({duration:.1f} detik).")

    # 3. Evaluate all 4 LR variants on Official & Clean Test Sets
    print("\n[Evaluasi] Memuat history dan mengevaluasi seluruh 4 varian LR...")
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

    histories: dict[float, pd.DataFrame] = {}
    cms: dict[float, np.ndarray] = {}
    metrics_summary: dict[str, dict] = {}

    for cfg in LR_CONFIGS:
        lr = cfg["lr"]
        exp_name = cfg["exp_name"]
        df_hist = pd.read_csv(logs_dir / f"{exp_name}_history.csv")
        histories[lr] = df_hist

        model_path = models_dir / f"{exp_name}.keras"
        m = tf.keras.models.load_model(model_path)
        eval_off = evaluate_model(m, test_ds, CLASSES)
        eval_cln = evaluate_model(m, test_clean_ds, CLASSES)
        cms[lr] = eval_off["confusion_matrix"]

        finite_vloss = df_hist["val_loss"].replace([np.inf, -np.inf], np.nan).dropna()
        best_vloss = float(finite_vloss.min()) if not finite_vloss.empty else float("nan")
        best_vloss_ep = int(finite_vloss.idxmin() + 1) if not finite_vloss.empty else None
        val_loss_std = float(finite_vloss.std()) if len(finite_vloss) > 1 else float("nan")

        best_vacc = float(df_hist["val_accuracy"].max())
        best_vacc_ep = int(df_hist["val_accuracy"].idxmax() + 1)
        best_tr_acc = float(df_hist["accuracy"].max())
        best_tr_acc_ep = int(df_hist["accuracy"].idxmax() + 1)

        final_tr_acc = float(df_hist["accuracy"].iloc[-1])
        final_val_acc = float(df_hist["val_accuracy"].iloc[-1])
        final_tr_loss = float(df_hist["loss"].iloc[-1])
        final_val_loss = float(df_hist["val_loss"].iloc[-1])

        slope_1_10 = float((df_hist["loss"].iloc[9] - df_hist["loss"].iloc[0]) / 9.0)
        slope_1_30 = float((df_hist["loss"].iloc[-1] - df_hist["loss"].iloc[0]) / 29.0)
        nan_epochs = [int(i + 1) for i in df_hist.index[df_hist["loss"].isna() | df_hist["val_loss"].isna()].tolist()]
        ckpt = summarize_checkpoint(df_hist)

        metrics_summary[str(lr)] = {
            "lr": lr,
            "label": cfg["label"],
            "exp_name": exp_name,
            **ckpt,
            "diverged_fallback": diverged_flags[lr],
            "nan_epochs": nan_epochs,
            "duration_sec": round(durations[lr], 1),
            "best_train_acc": round(best_tr_acc, 4),
            "best_train_acc_epoch": best_tr_acc_ep,
            "best_val_acc": round(best_vacc, 4),
            "best_val_acc_epoch": best_vacc_ep,
            "best_val_loss": round(best_vloss, 4) if not np.isnan(best_vloss) else None,
            "best_val_loss_epoch": best_vloss_ep,
            "val_loss_std": round(val_loss_std, 4) if not np.isnan(val_loss_std) else None,
            "final_train_acc": round(final_tr_acc, 4),
            "final_val_acc": round(final_val_acc, 4),
            "final_train_loss": round(final_tr_loss, 4) if not np.isnan(final_tr_loss) else None,
            "final_val_loss": round(final_val_loss, 4) if not np.isnan(final_val_loss) else None,
            "generalization_gap_final": round(final_tr_acc - final_val_acc, 4),
            "loss_slope_1_to_10": round(slope_1_10, 4) if not np.isnan(slope_1_10) else None,
            "loss_slope_1_to_30": round(slope_1_30, 4) if not np.isnan(slope_1_30) else None,
            "official": {
                "test_loss": round(eval_off["test_loss"], 4) if not np.isnan(eval_off["test_loss"]) else None,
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
                "test_loss": round(eval_cln["test_loss"], 4) if not np.isnan(eval_cln["test_loss"]) else None,
                "test_accuracy": round(eval_cln["test_accuracy"], 4),
                "macro_precision": round(eval_cln["macro_precision"], 4),
                "macro_recall": round(eval_cln["macro_recall"], 4),
                "macro_f1": round(eval_cln["macro_f1"], 4),
                "weighted_f1": round(eval_cln["weighted_f1"], 4),
                "confusion_matrix": eval_cln["confusion_matrix"].tolist(),
            },
        }

    # 4. Select best LR strictly from saved checkpoint metrics on Validation Set
    valid_lrs = [cfg["lr"] for cfg in LR_CONFIGS if metrics_summary[str(cfg["lr"])]["checkpoint_val_loss"] is not None]
    best_lr = max(valid_lrs, key=lambda r: checkpoint_selection_key(metrics_summary[str(r)]))
    best_cfg = next(c for c in LR_CONFIGS if c["lr"] == best_lr)
    print(f"\nLR Terbaik berdasarkan Validation Set: {best_cfg['label']}")

    # 5. Generate Visualizations
    plot_all_learning_curves(histories, fig_dir / "exp5_learning_curves_all.png")
    plot_comparative_confusion_matrices(cms, fig_dir / "exp5_confusion_matrices.png")
    plot_single_cm(
        cms[best_lr],
        f"Best LR ({best_lr}) Confusion Matrix (Test Resmi 718)",
        fig_dir / "exp5_best_confusion_matrix.png",
    )

    best_model = tf.keras.models.load_model(models_dir / f"{best_cfg['exp_name']}.keras")
    generate_error_analysis_plot(
        best_model,
        manifest_dir / "test.csv",
        ROOT / "data" / "raw",
        fig_dir / "exp5_error_analysis.png",
    )

    payload = {
        "selected_best_lr_by_val": best_lr,
        "variants": metrics_summary,
    }
    with open(rep_exp_dir / "exp5_metrics.json", "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2)
    print(f"Saved Exp 5 metrics to: {rep_exp_dir / 'exp5_metrics.json'}")
    print("\nSELESAI: Experiment 5 (CNN + Learning-Rate Tuning) berhasil dieksekusi!")


if __name__ == "__main__":
    main()
