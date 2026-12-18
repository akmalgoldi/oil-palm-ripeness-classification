import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from PIL import Image
import torch
from torch import nn
from transformers import ViTForImageClassification, ViTImageProcessor, get_cosine_schedule_with_warmup

from scripts.vit_utils import (
    CLASSES,
    MODEL_ID,
    RAW_DIR,
    build_vit_model,
    build_vit_transform,
    evaluate_vit,
    make_vit_loader,
    set_torch_seed,
    summarize_checkpoint,
)


def plot_vit_curves(df: pd.DataFrame, save_path: Path) -> None:
    epochs = range(1, len(df) + 1)
    best_ep = int(df["val_loss"].idxmin()) + 1
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.5, 4.8), dpi=180)

    ax1.plot(epochs, df["loss"], label="Training Loss", color="#1f77b4", lw=2.2)
    ax1.plot(epochs, df["val_loss"], label="Validation Loss", color="#d62728", lw=2.2)
    ax1.axvline(best_ep, color="#2ca02c", linestyle="--", lw=1.5, label=f"Best Ckpt (Ep {best_ep})")
    ax1.set_title("ViT-Base: Training vs Validation Loss", fontsize=11, fontweight="bold")
    ax1.set_xlabel("Epoch")
    ax1.set_ylabel("Cross-Entropy Loss")
    ax1.grid(True, linestyle="--", alpha=0.5)
    ax1.legend(fontsize=9)

    ax2.plot(epochs, df["accuracy"] * 100, label="Training Accuracy", color="#1f77b4", lw=2.2)
    ax2.plot(epochs, df["val_accuracy"] * 100, label="Validation Accuracy", color="#2ca02c", lw=2.2)
    ax2.axvline(best_ep, color="#d62728", linestyle="--", lw=1.5, label=f"Best Ckpt (Ep {best_ep})")
    ax2.set_title("ViT-Base: Training vs Validation Accuracy", fontsize=11, fontweight="bold")
    ax2.set_xlabel("Epoch")
    ax2.set_ylabel("Accuracy (%)")
    ax2.grid(True, linestyle="--", alpha=0.5)
    ax2.legend(fontsize=9)

    plt.tight_layout()
    save_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(save_path, dpi=180, bbox_inches="tight")
    plt.close(fig)


def plot_vit_cm(cm: np.ndarray, save_path: Path) -> None:
    fig, ax = plt.subplots(figsize=(6.8, 5.6), dpi=180)
    im = ax.imshow(cm, interpolation="nearest", cmap=plt.cm.Blues)
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    ax.set(
        xticks=np.arange(len(CLASSES)),
        yticks=np.arange(len(CLASSES)),
        xticklabels=CLASSES,
        yticklabels=CLASSES,
        title="Exp 7: ViT (google/vit-base-patch16-224) — Test Resmi (718)",
        ylabel="True Label (Aktual)",
        xlabel="Predicted Label (Prediksi)",
    )
    plt.setp(ax.get_xticklabels(), rotation=30, ha="right", rotation_mode="anchor")
    thresh = cm.max() / 2.0
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            v = cm[i, j]
            ax.text(j, i, f"{v}", ha="center", va="center", color="white" if v > thresh else "black", fontweight="bold")
    plt.tight_layout()
    fig.savefig(save_path, dpi=180, bbox_inches="tight")
    plt.close(fig)


def plot_exp1_to_7_comparison(rows: list[dict], save_path: Path) -> None:
    labels = [r["name"] for r in rows]
    accs = [r["test_acc"] * 100 for r in rows]
    f1s = [r["macro_f1"] * 100 for r in rows]
    x = np.arange(len(labels))
    w = 0.36

    fig, ax = plt.subplots(figsize=(13.5, 5.6), dpi=180)
    r1 = ax.bar(x - w / 2, accs, w, label="Test Accuracy (%)", color="#1f77b4")
    r2 = ax.bar(x + w / 2, f1s, w, label="Macro F1 (%)", color="#2ca02c")
    ax.set_ylabel("Skor (%)")
    ax.set_title("Perbandingan Lengkap: CNN Scratch (Exp 1–5) vs MobileNetV2 (Exp 6) vs ViT-Base (Exp 7)", fontsize=11.5, fontweight="bold")
    ax.set_xticks(x)
    ax.set_xticklabels(labels, rotation=20, ha="right")
    ax.set_ylim(0, min(105, max(max(accs), max(f1s)) + 14))
    ax.grid(True, axis="y", linestyle="--", alpha=0.5)
    ax.legend(loc="upper left")
    for rect in r1:
        h = rect.get_height()
        ax.annotate(f"{h:.1f}%", (rect.get_x() + rect.get_width() / 2, h), xytext=(0, 3), textcoords="offset points", ha="center", fontsize=8.5, fontweight="bold")
    for rect in r2:
        h = rect.get_height()
        ax.annotate(f"{h:.1f}%", (rect.get_x() + rect.get_width() / 2, h), xytext=(0, 3), textcoords="offset points", ha="center", fontsize=8.5)
    plt.tight_layout()
    fig.savefig(save_path, dpi=180, bbox_inches="tight")
    plt.close(fig)


def plot_vit_error_analysis(test_csv: Path, eval_res: dict, save_path: Path) -> None:
    df = pd.read_csv(test_csv).copy()
    df["pred"] = eval_res["y_pred"]
    df["conf"] = np.max(eval_res["y_probs"], axis=1)
    df["correct"] = df["label"] == df["pred"]

    correct_cases = []
    for lbl in [0, 1, 2, 4]:
        sub = df[(df["label"] == lbl) & df["correct"]]
        correct_cases.append(sub.iloc[0] if not sub.empty else df[df["correct"]].iloc[len(correct_cases)])

    errs = df[~df["correct"]]
    error_cases = []
    for lbl in [2, 1, 3, 4]:
        sub = errs[errs["label"] == lbl]
        if not sub.empty:
            error_cases.append(sub.iloc[0])
        elif len(errs) > len(error_cases):
            error_cases.append(errs.iloc[len(error_cases)])

    fig, axes = plt.subplots(2, 4, figsize=(12.2, 7.8), dpi=180, gridspec_kw={"hspace": 0.28, "wspace": 0.12})
    for row_idx, (cases, border_c, title_c) in enumerate(
        [(correct_cases, "#2e7d32", "#1b5e20"), (error_cases, "#c62828", "#b71c1c")]
    ):
        for col_idx, row in enumerate(cases[:4]):
            ax = axes[row_idx, col_idx]
            ax.imshow(Image.open(RAW_DIR / row["rel_path"]).convert("RGB"))
            ax.set_xticks([])
            ax.set_yticks([])
            for sp in ax.spines.values():
                sp.set_color(border_c)
                sp.set_linewidth(2.0)
            ax.set_title(
                f"Aktual: {CLASSES[int(row['label'])]}\nPred: {CLASSES[int(row['pred'])]} ({row['conf']*100:.1f}%)",
                fontsize=9.2,
                fontweight="bold",
                color=title_c,
                pad=6,
            )

    fig.suptitle(
        "Analisis Kesalahan Visual — Exp 7 ViT (google/vit-base-patch16-224)\nAtas (Hijau): Prediksi Benar | Bawah (Merah): Prediksi Salah",
        fontsize=11.5,
        fontweight="bold",
        y=0.98,
    )
    fig.subplots_adjust(top=0.86, bottom=0.03, left=0.03, right=0.97)
    fig.savefig(save_path, dpi=180, bbox_inches="tight")
    plt.close(fig)


def train_vit(
    model: ViTForImageClassification,
    train_loader,
    val_loader,
    device: torch.device,
    save_dir: Path,
    log_path: Path,
    max_epochs: int = 12,
    lr: float = 3e-5,
    weight_decay: float = 0.01,
    grad_accum: int = 2,
    patience: int = 3,
    processor: ViTImageProcessor | None = None,
) -> tuple[pd.DataFrame, float]:
    model.to(device)
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    steps_per_epoch = max(1, (len(train_loader) + grad_accum - 1) // grad_accum)
    total_steps = steps_per_epoch * max_epochs
    scheduler = get_cosine_schedule_with_warmup(
        optimizer, num_warmup_steps=max(1, int(0.1 * total_steps)), num_training_steps=total_steps
    )
    use_amp = device.type == "cuda"
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)

    save_dir.mkdir(parents=True, exist_ok=True)
    log_path.parent.mkdir(parents=True, exist_ok=True)
    best_val_loss = float("inf")
    no_improve = 0
    rows = []
    t0 = time.time()

    for ep in range(max_epochs):
        ep_t0 = time.time()
        model.train()
        optimizer.zero_grad(set_to_none=True)
        tr_loss_sum, tr_correct, tr_total = 0.0, 0, 0

        for step, (x, y) in enumerate(train_loader, start=1):
            x = x.to(device, non_blocking=True)
            y = y.to(device, non_blocking=True)
            with torch.amp.autocast(device_type=device.type, enabled=use_amp):
                logits = model(pixel_values=x).logits
                loss = criterion(logits, y) / grad_accum
            scaler.scale(loss).backward()

            tr_loss_sum += float(loss.item() * grad_accum) * len(y)
            tr_correct += int((logits.argmax(dim=1) == y).sum().item())
            tr_total += len(y)

            if step % grad_accum == 0 or step == len(train_loader):
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                scale_before = scaler.get_scale()
                scaler.step(optimizer)
                scaler.update()
                optimizer.zero_grad(set_to_none=True)
                if not use_amp or scaler.get_scale() >= scale_before:
                    scheduler.step()

        tr_loss = tr_loss_sum / tr_total
        tr_acc = tr_correct / tr_total
        val_res = evaluate_vit(model, val_loader, device, CLASSES)
        v_loss, v_acc = val_res["test_loss"], val_res["test_accuracy"]

        rows.append(
            {
                "epoch": ep,
                "accuracy": round(tr_acc, 6),
                "loss": round(tr_loss, 6),
                "val_accuracy": round(v_acc, 6),
                "val_loss": round(v_loss, 6),
            }
        )
        print(
            f"Epoch {ep+1:02d}/{max_epochs} ({time.time()-ep_t0:.1f}s) | "
            f"loss={tr_loss:.4f} acc={tr_acc*100:.2f}% | val_loss={v_loss:.4f} val_acc={v_acc*100:.2f}%",
            flush=True,
        )

        if v_loss < best_val_loss:
            best_val_loss = v_loss
            no_improve = 0
            model.save_pretrained(save_dir)
            if processor is not None:
                processor.save_pretrained(save_dir)
        else:
            no_improve += 1
            if no_improve >= patience:
                print(f"EarlyStopping triggered at epoch {ep+1} (best val_loss={best_val_loss:.4f}).", flush=True)
                break

    df = pd.DataFrame(rows)
    df.to_csv(log_path, index=False)
    return df, time.time() - t0


def main() -> None:
    print("=" * 72)
    print(f"EKSEKUSI EXPERIMENT 7: VISION TRANSFORMER ({MODEL_ID})")
    print("=" * 72)
    set_torch_seed(42)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    gpu_name = torch.cuda.get_device_name(0) if device.type == "cuda" else "CPU"
    print(f"Device: {device} ({gpu_name})")

    manifest_dir = ROOT / "data" / "processed" / "manifests"
    save_dir = ROOT / "models" / "exp7_vit"
    log_path = ROOT / "logs" / "exp7_vit_history.csv"
    fig_dir = ROOT / "reports" / "figures"
    rep_dir = ROOT / "reports" / "experiments"

    processor = ViTImageProcessor.from_pretrained(MODEL_ID)

    # Self-check: pastikan fast torchvision transform setara ViTImageProcessor resmi
    sample_img = Image.open(RAW_DIR / pd.read_csv(manifest_dir / "val.csv")["rel_path"].iloc[0]).convert("RGB")
    t_fast = build_vit_transform(processor)(sample_img)
    t_hf = processor(images=sample_img, return_tensors="pt")["pixel_values"].squeeze(0)
    max_diff = float((t_fast - t_hf).abs().max().item())
    assert max_diff < 1e-4, f"Transform mismatch vs ViTImageProcessor: {max_diff}"
    print(f"Self-check preprocessing OK (max_abs_diff vs ViTImageProcessor = {max_diff:.2e})")

    train_loader = make_vit_loader(manifest_dir / "train_cleaned.csv", processor, batch_size=16, shuffle=True, seed=42)
    val_loader = make_vit_loader(manifest_dir / "val.csv", processor, batch_size=16, shuffle=False)
    test_loader = make_vit_loader(manifest_dir / "test.csv", processor, batch_size=16, shuffle=False)
    test_clean_loader = make_vit_loader(manifest_dir / "test_clean.csv", processor, batch_size=16, shuffle=False)

    model = build_vit_model(MODEL_ID, num_classes=len(CLASSES))
    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"Parameters -> Total: {total_params:,} | Trainable: {trainable_params:,}")

    df_hist, dur_sec = train_vit(
        model=model,
        train_loader=train_loader,
        val_loader=val_loader,
        device=device,
        save_dir=save_dir,
        log_path=log_path,
        max_epochs=12,
        lr=3e-5,
        weight_decay=0.01,
        grad_accum=2,
        patience=3,
        processor=processor,
    )
    print(f"Training selesai dalam {dur_sec / 60:.2f} menit ({dur_sec:.1f} detik).")

    # Muat kembali checkpoint terbaik (min val_loss) untuk evaluasi akhir
    best_model = ViTForImageClassification.from_pretrained(save_dir).to(device)
    eval_off = evaluate_vit(best_model, test_loader, device, CLASSES)
    eval_cln = evaluate_vit(best_model, test_clean_loader, device, CLASSES)
    ckpt = summarize_checkpoint(df_hist)

    print(
        f"\n[HASIL TEST RESMI 718] Acc={eval_off['test_accuracy']*100:.2f}% | "
        f"Macro F1={eval_off['macro_f1']:.4f} | Test Loss={eval_off['test_loss']:.4f}"
    )
    print(
        f"[HASIL TEST BERSIH 705] Acc={eval_cln['test_accuracy']*100:.2f}% | "
        f"Macro F1={eval_cln['macro_f1']:.4f} | Test Loss={eval_cln['test_loss']:.4f}"
    )
    print("\n=== CLASSIFICATION REPORT (TEST RESMI 718) ===")
    print(eval_off["classification_report_text"])

    # Gabung perbandingan Exp 1..6 + Exp 7 ViT
    e6 = json.loads((rep_dir / "exp6_metrics.json").read_text(encoding="utf-8"))
    comp_rows = list(e6["comparison_exp1_to_6"]) + [
        {
            "name": "Exp 7: ViT-Base\n(Fine-Tuning)",
            "test_acc": round(eval_off["test_accuracy"], 4),
            "macro_f1": round(eval_off["macro_f1"], 4),
            "test_loss": round(eval_off["test_loss"], 4),
        }
    ]

    plot_vit_curves(df_hist, fig_dir / "exp7_vit_learning_curve.png")
    plot_vit_cm(eval_off["confusion_matrix"], fig_dir / "exp7_vit_confusion_matrix.png")
    plot_exp1_to_7_comparison(comp_rows, fig_dir / "exp7_vit_vs_all_comparison.png")
    plot_vit_error_analysis(manifest_dir / "test.csv", eval_off, fig_dir / "exp7_vit_error_analysis.png")

    payload = {
        "model_id": MODEL_ID,
        "framework": f"PyTorch {torch.__version__}",
        "device": gpu_name,
        "input_shape": [224, 224, 3],
        "batch_size_physical": 16,
        "gradient_accumulation_steps": 2,
        "effective_batch_size": 32,
        "optimizer": "AdamW",
        "learning_rate": 3e-5,
        "weight_decay": 0.01,
        "scheduler": "cosine_with_warmup_10pct",
        "epochs_run": int(len(df_hist)),
        "duration_sec": round(dur_sec, 1),
        "total_params": int(total_params),
        "trainable_params": int(trainable_params),
        "non_trainable_params": int(total_params - trainable_params),
        **ckpt,
        "final_train_loss": round(float(df_hist["loss"].iloc[-1]), 4),
        "final_val_loss": round(float(df_hist["val_loss"].iloc[-1]), 4),
        "final_train_acc": round(float(df_hist["accuracy"].iloc[-1]), 4),
        "final_val_acc": round(float(df_hist["val_accuracy"].iloc[-1]), 4),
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
        "comparison_exp1_to_7": comp_rows,
    }
    (rep_dir / "exp7_vit_metrics.json").write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(f"\nSaved metrics JSON to: {rep_dir / 'exp7_vit_metrics.json'}")


if __name__ == "__main__":
    main()
