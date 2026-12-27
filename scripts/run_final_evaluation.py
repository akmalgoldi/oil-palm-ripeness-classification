import argparse
import io
import json
import math
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from PIL import Image, ImageEnhance, ImageFilter
from sklearn.metrics import accuracy_score, confusion_matrix, precision_recall_fscore_support

RAW_DIR = ROOT / "data" / "raw"
MANIFEST_DIR = ROOT / "data" / "processed" / "manifests"
EVAL_DIR = ROOT / "reports" / "evaluation"
FIG_DIR = ROOT / "reports" / "figures"
CLASSES = ["0Immature", "1PartiallyRipe", "2FullyRipe", "3OverRipe", "4Decayed"]

PERTURBATIONS = [
    ("clean", "Asli (Clean)"),
    ("dark_065", "Gelap (0,65x)"),
    ("bright_135", "Terang (1,35x)"),
    ("low_contrast_070", "Kontras Rendah (0,70x)"),
    ("blur_r15", "Blur Ringan (r=1,5)"),
    ("blur_r25", "Blur Sedang (r=2,5)"),
    ("rotate_15", "Rotasi (+-15 deg)"),
    ("jpeg_q30", "Kompresi JPEG (Q=30)"),
]


def apply_perturbation(img: Image.Image, mode: str, idx: int) -> Image.Image:
    if mode == "clean":
        return img
    if mode == "dark_065":
        return ImageEnhance.Brightness(img).enhance(0.65)
    if mode == "bright_135":
        return ImageEnhance.Brightness(img).enhance(1.35)
    if mode == "low_contrast_070":
        return ImageEnhance.Contrast(img).enhance(0.70)
    if mode == "blur_r15":
        return img.filter(ImageFilter.GaussianBlur(radius=1.5))
    if mode == "blur_r25":
        return img.filter(ImageFilter.GaussianBlur(radius=2.5))
    if mode == "rotate_15":
        angle = 15 if idx % 2 == 0 else -15
        return img.rotate(angle, resample=Image.BILINEAR)
    if mode == "jpeg_q30":
        buf = io.BytesIO()
        img.save(buf, format="JPEG", quality=30)
        buf.seek(0)
        with Image.open(buf) as reloaded:
            return reloaded.convert("RGB")
    raise ValueError(f"Unknown perturbation mode: {mode}")


def load_test_images(test_csv: Path) -> tuple[pd.DataFrame, list[Image.Image]]:
    df = pd.read_csv(test_csv)
    imgs = []
    for rel in df["rel_path"]:
        with Image.open(RAW_DIR / rel) as im:
            imgs.append(im.convert("RGB"))
    return df, imgs


def summarize_preds(y_true: np.ndarray, probs: np.ndarray) -> dict:
    y_pred = np.argmax(probs, axis=1)
    pm, rm, f1m, _ = precision_recall_fscore_support(y_true, y_pred, average="macro", zero_division=0)
    return {
        "accuracy": round(float(accuracy_score(y_true, y_pred)), 4),
        "macro_precision": round(float(pm), 4),
        "macro_recall": round(float(rm), 4),
        "macro_f1": round(float(f1m), 4),
        "mean_conf_all": round(float(np.max(probs, axis=1).mean()), 4),
        "mean_conf_correct": round(float(np.max(probs[y_pred == y_true], axis=1).mean()), 4),
        "mean_conf_error": round(float(np.max(probs[y_pred != y_true], axis=1).mean()), 4)
        if np.any(y_pred != y_true)
        else 0.0,
    }


def run_mobilenet_eval() -> None:
    import tensorflow as tf

    df = pd.read_csv(MANIFEST_DIR / "test.csv")
    y_true = df["label"].astype(int).to_numpy()
    # Decode via tf.io.decode_jpeg agar identik 100% dengan pipeline Exp 6B (create_dataset)
    imgs = [
        Image.fromarray(tf.io.decode_jpeg(tf.io.read_file(str(RAW_DIR / rel)), channels=3).numpy())
        for rel in df["rel_path"]
    ]
    model_path = ROOT / "models" / "exp6b_fine_tuning.keras"
    model = tf.keras.models.load_model(model_path)

    def predict_pil_list(pil_list: list[Image.Image], bs: int = 32) -> np.ndarray:
        probs_out = []
        for start in range(0, len(pil_list), bs):
            chunk = pil_list[start : start + bs]
            arr = np.stack([np.asarray(im, dtype=np.float32) for im in chunk], axis=0)
            resized = tf.image.resize(arr, (224, 224))
            probs_out.append(model(resized, training=False).numpy())
        return np.concatenate(probs_out, axis=0)

    robustness = {}
    clean_probs = None
    for key, label in PERTURBATIONS:
        t0 = time.time()
        pert_imgs = [apply_perturbation(im, key, i) for i, im in enumerate(imgs)]
        probs = predict_pil_list(pert_imgs, bs=32)
        if key == "clean":
            clean_probs = probs
        metrics = summarize_preds(y_true, probs)
        robustness[key] = {"label": label, **metrics, "eval_sec": round(time.time() - t0, 2)}
        print(f"[MobileNetV2 6B] {key:18s}: acc={metrics['accuracy']*100:.2f}% | f1={metrics['macro_f1']:.4f} ({robustness[key]['eval_sec']}s)", flush=True)

    # Self-check clean matches Exp 6B official 85.38%
    assert abs(robustness["clean"]["accuracy"] - 0.8538) < 1e-3, f"Unexpected MobileNetV2 clean acc: {robustness['clean']['accuracy']}"

    # Latency benchmark on CPU (single image, 30 runs after 5 warmup runs)
    sample_arr = np.asarray(imgs[0], dtype=np.float32)[None, ...]
    for _ in range(5):
        _ = model(tf.image.resize(sample_arr, (224, 224)), training=False)
    times_ms = []
    for i in range(30):
        x = np.asarray(imgs[i], dtype=np.float32)[None, ...]
        t0 = time.perf_counter()
        _ = model(tf.image.resize(x, (224, 224)), training=False)
        times_ms.append((time.perf_counter() - t0) * 1000.0)

    EVAL_DIR.mkdir(parents=True, exist_ok=True)
    np.save(EVAL_DIR / "mobilenet6b_clean_probs.npy", clean_probs)
    out = {
        "model": "Exp 6B: MobileNetV2 (Partial Fine-Tuning)",
        "size_mib": round(model_path.stat().st_size / (1024 * 1024), 2),
        "total_params": int(model.count_params()),
        "latency_cpu_ms_mean": round(float(np.mean(times_ms)), 2),
        "latency_cpu_ms_p95": round(float(np.percentile(times_ms, 95)), 2),
        "robustness": robustness,
    }
    (EVAL_DIR / "part_mobilenet6b.json").write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"[MobileNetV2 6B] CPU latency mean={out['latency_cpu_ms_mean']} ms | p95={out['latency_cpu_ms_p95']} ms", flush=True)


def run_vit_eval() -> None:
    import torch
    from transformers import ViTForImageClassification, ViTImageProcessor
    from scripts.vit_utils import build_vit_transform

    df_val, imgs_val = load_test_images(MANIFEST_DIR / "val.csv")
    val_probs = predict_pil_list(imgs_val, device, bs=32)

    df, imgs = load_test_images(MANIFEST_DIR / "test.csv")
    y_true = df["label"].astype(int).to_numpy()
    model_dir = ROOT / "models" / "exp7_vit"
    processor = ViTImageProcessor.from_pretrained(model_dir)
    tf_fast = build_vit_transform(processor)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = ViTForImageClassification.from_pretrained(model_dir).to(device).eval()

    @torch.no_grad()
    def predict_pil_list(pil_list: list[Image.Image], dev: torch.device, bs: int = 32) -> np.ndarray:
        probs_out = []
        use_amp = dev.type == "cuda"
        for start in range(0, len(pil_list), bs):
            chunk = pil_list[start : start + bs]
            batch = torch.stack([tf_fast(im) for im in chunk], dim=0).to(dev, non_blocking=True)
            with torch.amp.autocast(device_type=dev.type, enabled=use_amp):
                logits = model(pixel_values=batch).logits
            probs_out.append(torch.softmax(logits.float(), dim=1).cpu().numpy())
        return np.concatenate(probs_out, axis=0)

    robustness = {}
    clean_probs = None
    for key, label in PERTURBATIONS:
        t0 = time.time()
        pert_imgs = [apply_perturbation(im, key, i) for i, im in enumerate(imgs)]
        probs = predict_pil_list(pert_imgs, device, bs=32)
        if key == "clean":
            clean_probs = probs
        metrics = summarize_preds(y_true, probs)
        robustness[key] = {"label": label, **metrics, "eval_sec": round(time.time() - t0, 2)}
        print(f"[ViT-Base Exp 7] {key:18s}: acc={metrics['accuracy']*100:.2f}% | f1={metrics['macro_f1']:.4f} ({robustness[key]['eval_sec']}s)", flush=True)

    assert abs(robustness["clean"]["accuracy"] - 0.9234) < 1e-3, f"Unexpected ViT clean acc: {robustness['clean']['accuracy']}"

    # 1. GPU latency (RTX 3050, single image, 30 runs after 5 warmup)
    gpu_ms = None
    gpu_p95 = None
    if device.type == "cuda":
        with torch.no_grad():
            for _ in range(5):
                _ = model(pixel_values=tf_fast(imgs[0]).unsqueeze(0).to(device))
            torch.cuda.synchronize()
            times_gpu = []
            for i in range(30):
                t0 = time.perf_counter()
                x = tf_fast(imgs[i]).unsqueeze(0).to(device)
                with torch.amp.autocast(device_type="cuda", enabled=True):
                    _ = model(pixel_values=x)
                torch.cuda.synchronize()
                times_gpu.append((time.perf_counter() - t0) * 1000.0)
        gpu_ms = round(float(np.mean(times_gpu)), 2)
        gpu_p95 = round(float(np.percentile(times_gpu, 95)), 2)

    # 2. CPU latency (single image, 15 runs after 3 warmup — fair apples-to-apples vs MobileNetV2 CPU)
    model_cpu = model.to(torch.device("cpu")).eval()
    with torch.no_grad():
        for _ in range(3):
            _ = model_cpu(pixel_values=tf_fast(imgs[0]).unsqueeze(0))
        times_cpu = []
        for i in range(15):
            t0 = time.perf_counter()
            x = tf_fast(imgs[i]).unsqueeze(0)
            _ = model_cpu(pixel_values=x)
            times_cpu.append((time.perf_counter() - t0) * 1000.0)

    size_mib = sum(f.stat().st_size for f in model_dir.rglob("*") if f.is_file()) / (1024 * 1024)
    EVAL_DIR.mkdir(parents=True, exist_ok=True)
    np.save(EVAL_DIR / "vit_val_probs.npy", val_probs)
    np.save(EVAL_DIR / "vit_clean_probs.npy", clean_probs)
    out = {
        "model": "Exp 7: ViT-Base (google/vit-base-patch16-224)",
        "size_mib": round(size_mib, 2),
        "total_params": int(sum(p.numel() for p in model_cpu.parameters())),
        "latency_gpu_ms_mean": gpu_ms,
        "latency_gpu_ms_p95": gpu_p95,
        "latency_cpu_ms_mean": round(float(np.mean(times_cpu)), 2),
        "latency_cpu_ms_p95": round(float(np.percentile(times_cpu, 95)), 2),
        "robustness": robustness,
    }
    (EVAL_DIR / "part_vit.json").write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"[ViT-Base Exp 7] GPU latency mean={gpu_ms} ms | CPU latency mean={out['latency_cpu_ms_mean']} ms", flush=True)


def mcnemar_exact_p(n01: int, n10: int) -> tuple[float, float]:
    """Hitung statistik McNemar (continuity-corrected chi2) dan p-value binomial dua sisi eksak."""
    n = n01 + n10
    if n == 0:
        return 0.0, 1.0
    chi2 = ((abs(n01 - n10) - 1) ** 2) / n if abs(n01 - n10) >= 1 else 0.0
    k = min(n01, n10)
    tail = sum(math.comb(n, i) for i in range(k + 1)) * (0.5**n)
    p_exact = min(1.0, 2.0 * tail)
    return round(chi2, 4), float(p_exact)


def run_aggregate() -> None:
    df = pd.read_csv(MANIFEST_DIR / "test.csv")
    y_true = df["label"].astype(int).to_numpy()
    p_mob = np.load(EVAL_DIR / "mobilenet6b_clean_probs.npy")
    p_vit = np.load(EVAL_DIR / "vit_clean_probs.npy")
    pred_mob = np.argmax(p_mob, axis=1)
    pred_vit = np.argmax(p_vit, axis=1)

    m_mob = json.loads((EVAL_DIR / "part_mobilenet6b.json").read_text(encoding="utf-8"))
    m_vit = json.loads((EVAL_DIR / "part_vit.json").read_text(encoding="utf-8"))

    # Paired agreement & McNemar test
    both_ok = int(np.sum((pred_mob == y_true) & (pred_vit == y_true)))
    vit_only = int(np.sum((pred_mob != y_true) & (pred_vit == y_true)))
    mob_only = int(np.sum((pred_mob == y_true) & (pred_vit != y_true)))
    both_err = int(np.sum((pred_mob != y_true) & (pred_vit != y_true)))
    chi2, p_exact = mcnemar_exact_p(vit_only, mob_only)

    # Ordinal error distance |true - pred|
    def ordinal_dist(y_pred: np.ndarray) -> dict:
        errs = np.abs(y_true - y_pred)
        wrong = errs[errs > 0]
        return {
            "total_errors": int(len(wrong)),
            "off_by_1": int(np.sum(wrong == 1)),
            "off_by_2": int(np.sum(wrong == 2)),
            "off_by_3_plus": int(np.sum(wrong >= 3)),
            "mae_all": round(float(errs.mean()), 4),
            "within_1_class_acc": round(float(np.mean(errs <= 1)), 4),
        }

    ord_mob = ordinal_dist(pred_mob)
    ord_vit = ordinal_dist(pred_vit)

    # Robustness summary (average drop across 7 perturbations excluding clean)
    pert_keys = [k for k, _ in PERTURBATIONS if k != "clean"]
    mob_clean_acc = m_mob["robustness"]["clean"]["accuracy"]
    vit_clean_acc = m_vit["robustness"]["clean"]["accuracy"]
    mob_pert_accs = [m_mob["robustness"][k]["accuracy"] for k in pert_keys]
    vit_pert_accs = [m_vit["robustness"][k]["accuracy"] for k in pert_keys]
    mob_avg_pert = round(float(np.mean(mob_pert_accs)), 4)
    vit_avg_pert = round(float(np.mean(vit_pert_accs)), 4)

    # Confidence threshold calibration strictly on val.csv (704), verified on test.csv (718)
    def calc_conf_thresholds(probs: np.ndarray, labels: np.ndarray) -> dict:
        confs = np.max(probs, axis=1)
        ok = np.argmax(probs, axis=1) == labels
        out = {}
        for thr in [0.70, 0.80, 0.90]:
            auto = confs >= thr
            out[f"{thr:.2f}"] = {
                "auto_coverage": round(float(auto.mean()), 4),
                "auto_count": int(auto.sum()),
                "auto_accuracy": round(float(ok[auto].mean()), 4) if auto.any() else 0.0,
                "flagged_count": int((~auto).sum()),
                "flagged_error_rate": round(float((~ok[~auto]).mean()), 4) if (~auto).any() else 0.0,
            }
        return out

    df_val = pd.read_csv(MANIFEST_DIR / "val.csv")
    y_val = df_val["label"].astype(int).to_numpy()
    p_vit_val = np.load(EVAL_DIR / "vit_val_probs.npy")
    conf_thresholds_val = calc_conf_thresholds(p_vit_val, y_val)
    conf_thresholds = calc_conf_thresholds(p_vit, y_true)
    vit_conf = np.max(p_vit, axis=1)
    vit_ok = pred_vit == y_true

    # --- Load all Exp 1..7 metrics for Master Table ---
    exp_dir = ROOT / "reports" / "experiments"
    e1 = json.loads((exp_dir / "exp1_metrics.json").read_text(encoding="utf-8"))
    e2 = json.loads((exp_dir / "exp2_metrics.json").read_text(encoding="utf-8"))
    e3 = json.loads((exp_dir / "exp3_metrics.json").read_text(encoding="utf-8"))
    e4 = json.loads((exp_dir / "exp4_metrics.json").read_text(encoding="utf-8"))
    e5 = json.loads((exp_dir / "exp5_metrics.json").read_text(encoding="utf-8"))
    e6 = json.loads((exp_dir / "exp6_metrics.json").read_text(encoding="utf-8"))
    e7 = json.loads((exp_dir / "exp7_vit_metrics.json").read_text(encoding="utf-8"))

    master_rows = [
        {"exp": "Exp 1: Baseline CNN", "family": "CNN Scratch", "res": "128x128", "params_m": 8.41, "ckpt_val_acc": e1["checkpoint_val_acc"], "ckpt_gap": e1["checkpoint_gap"], "test_acc": e1["official"]["test_accuracy"], "macro_f1": e1["official"]["macro_f1"], "test_loss": e1["official"]["test_loss"], "size_mib": 96.27},
        {"exp": "Exp 2: CNN + Augmentasi", "family": "CNN Scratch", "res": "128x128", "params_m": 8.41, "ckpt_val_acc": e2["checkpoint_val_acc"], "ckpt_gap": e2["checkpoint_gap"], "test_acc": e2["official"]["test_accuracy"], "macro_f1": e2["official"]["macro_f1"], "test_loss": e2["official"]["test_loss"], "size_mib": 96.27},
        {"exp": "Exp 3: CNN + Dropout 0.5", "family": "CNN Scratch", "res": "128x128", "params_m": 8.41, "ckpt_val_acc": e3["0.5"]["checkpoint_val_acc"], "ckpt_gap": e3["0.5"]["checkpoint_gap"], "test_acc": e3["0.5"]["official"]["test_accuracy"], "macro_f1": e3["0.5"]["official"]["macro_f1"], "test_loss": e3["0.5"]["official"]["test_loss"], "size_mib": 96.27},
        {"exp": "Exp 4: CNN + Batch Norm", "family": "CNN Scratch", "res": "128x128", "params_m": 8.41, "ckpt_val_acc": e4["checkpoint_val_acc"], "ckpt_gap": e4["checkpoint_gap"], "test_acc": e4["official"]["test_accuracy"], "macro_f1": e4["official"]["macro_f1"], "test_loss": e4["official"]["test_loss"], "size_mib": 96.30},
        {"exp": "Exp 5: CNN + LR 0.0001*", "family": "CNN Scratch", "res": "128x128", "params_m": 8.41, "ckpt_val_acc": e5["variants"]["0.0001"]["checkpoint_val_acc"], "ckpt_gap": e5["variants"]["0.0001"]["checkpoint_gap"], "test_acc": e5["variants"]["0.0001"]["official"]["test_accuracy"], "macro_f1": e5["variants"]["0.0001"]["official"]["macro_f1"], "test_loss": e5["variants"]["0.0001"]["official"]["test_loss"], "size_mib": 96.27},
        {"exp": "Exp 6A: MobileNetV2 FE", "family": "Pretrained CNN", "res": "224x224", "params_m": 2.26, "ckpt_val_acc": e6["exp6a"]["checkpoint_val_acc"], "ckpt_gap": e6["exp6a"]["checkpoint_gap"], "test_acc": e6["exp6a"]["official"]["test_accuracy"], "macro_f1": e6["exp6a"]["official"]["macro_f1"], "test_loss": e6["exp6a"]["official"]["test_loss"], "size_mib": 9.25},
        {"exp": "Exp 6B: MobileNetV2 FT", "family": "Pretrained CNN", "res": "224x224", "params_m": 2.26, "ckpt_val_acc": e6["exp6b"]["checkpoint_val_acc"], "ckpt_gap": e6["exp6b"]["checkpoint_gap"], "test_acc": e6["exp6b"]["official"]["test_accuracy"], "macro_f1": e6["exp6b"]["official"]["macro_f1"], "test_loss": e6["exp6b"]["official"]["test_loss"], "size_mib": m_mob["size_mib"]},
        {"exp": "Exp 7: ViT-Base FT", "family": "Vision Transformer", "res": "224x224", "params_m": 85.80, "ckpt_val_acc": e7["checkpoint_val_acc"], "ckpt_gap": e7["checkpoint_gap"], "test_acc": e7["official"]["test_accuracy"], "macro_f1": e7["official"]["macro_f1"], "test_loss": e7["official"]["test_loss"], "size_mib": m_vit["size_mib"]},
    ]

    # --- Plot 1: Top-2 Side-by-Side Confusion Matrices + Per-Class F1 ---
    cm_mob = confusion_matrix(y_true, pred_mob, labels=list(range(5)))
    cm_vit = confusion_matrix(y_true, pred_vit, labels=list(range(5)))
    fig, axes = plt.subplots(1, 3, figsize=(18.5, 5.4), dpi=180)
    for ax, cm, ttl in [
        (axes[0], cm_mob, "Exp 6B: MobileNetV2 FT\n(Acc 85,38% | 105 salah)"),
        (axes[1], cm_vit, "Exp 7: ViT-Base FT\n(Acc 92,34% | 55 salah)"),
    ]:
        im = ax.imshow(cm, interpolation="nearest", cmap=plt.cm.Blues)
        fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
        ax.set(xticks=np.arange(5), yticks=np.arange(5), xticklabels=CLASSES, yticklabels=CLASSES, title=ttl, ylabel="Aktual", xlabel="Prediksi")
        plt.setp(ax.get_xticklabels(), rotation=28, ha="right")
        th = cm.max() / 2.0
        for i in range(5):
            for j in range(5):
                ax.text(j, i, str(cm[i, j]), ha="center", va="center", color="white" if cm[i, j] > th else "black", fontweight="bold")

    f1_mob = [e6["exp6b"]["official"]["report_dict"][c]["f1-score"] * 100 for c in CLASSES]
    f1_vit = [e7["official"]["report_dict"][c]["f1-score"] * 100 for c in CLASSES]
    x = np.arange(5)
    w = 0.36
    b1 = axes[2].bar(x - w / 2, f1_mob, w, label="MobileNetV2 6B", color="#ff7f0e")
    b2 = axes[2].bar(x + w / 2, f1_vit, w, label="ViT-Base Exp 7", color="#1f77b4")
    axes[2].set_title("Perbandingan F1-Score per Kelas (%)", fontweight="bold")
    axes[2].set_xticks(x)
    axes[2].set_xticklabels(CLASSES, rotation=25, ha="right")
    axes[2].set_ylim(65, 104)
    axes[2].set_ylabel("F1-Score (%)")
    axes[2].grid(True, axis="y", linestyle="--", alpha=0.5)
    axes[2].legend(loc="lower right")
    for bars in (b1, b2):
        for rect in bars:
            h = rect.get_height()
            axes[2].annotate(f"{h:.1f}", (rect.get_x() + rect.get_width() / 2, h), xytext=(0, 3), textcoords="offset points", ha="center", fontsize=8.2, fontweight="bold")
    plt.tight_layout()
    fig.savefig(FIG_DIR / "final_top2_confusion_and_f1.png", dpi=180, bbox_inches="tight")
    plt.close(fig)

    # --- Plot 2: Robustness Stress Test (8 Real-World Conditions) ---
    labels_r = [lbl for _, lbl in PERTURBATIONS]
    acc_m = [m_mob["robustness"][k]["accuracy"] * 100 for k, _ in PERTURBATIONS]
    acc_v = [m_vit["robustness"][k]["accuracy"] * 100 for k, _ in PERTURBATIONS]
    f1_m_r = [m_mob["robustness"][k]["macro_f1"] * 100 for k, _ in PERTURBATIONS]
    f1_v_r = [m_vit["robustness"][k]["macro_f1"] * 100 for k, _ in PERTURBATIONS]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(16.5, 5.6), dpi=180)
    xr = np.arange(len(labels_r))
    for ax, ym, yv, title, ylabel in [
        (ax1, acc_m, acc_v, "Robustness Stress Test — Test Accuracy (%)", "Accuracy (%)"),
        (ax2, f1_m_r, f1_v_r, "Robustness Stress Test — Macro F1-Score (%)", "Macro F1 (%)"),
    ]:
        r1 = ax.bar(xr - 0.19, ym, 0.38, label="MobileNetV2 6B", color="#ff7f0e")
        r2 = ax.bar(xr + 0.19, yv, 0.38, label="ViT-Base Exp 7", color="#1f77b4")
        ax.set_title(title, fontsize=11.5, fontweight="bold")
        ax.set_xticks(xr)
        ax.set_xticklabels(labels_r, rotation=24, ha="right")
        ax.set_ylim(0, 106)
        ax.set_ylabel(ylabel)
        ax.grid(True, axis="y", linestyle="--", alpha=0.5)
        ax.legend(loc="lower left")
        for bars in (r1, r2):
            for rect in bars:
                h = rect.get_height()
                ax.annotate(f"{h:.1f}", (rect.get_x() + rect.get_width() / 2, h), xytext=(0, 2), textcoords="offset points", ha="center", fontsize=7.8)
    plt.tight_layout()
    fig.savefig(FIG_DIR / "final_robustness_comparison.png", dpi=180, bbox_inches="tight")
    plt.close(fig)

    # --- Plot 3: Deep Error Analysis (Ordinal Distance + Confidence + Visual Cases) ---
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14.0, 4.8), dpi=180)
    cats = ["Off-by-1\n(Tetangga)", "Off-by-2\n(Sedang)", "Off-by-3+\n(Ekstrem)"]
    om = [ord_mob["off_by_1"], ord_mob["off_by_2"], ord_mob["off_by_3_plus"]]
    ov = [ord_vit["off_by_1"], ord_vit["off_by_2"], ord_vit["off_by_3_plus"]]
    xo = np.arange(3)
    bm = ax1.bar(xo - 0.18, om, 0.36, label=f"MobileNetV2 6B (total {ord_mob['total_errors']})", color="#ff7f0e")
    bv = ax1.bar(xo + 0.18, ov, 0.36, label=f"ViT-Base Exp 7 (total {ord_vit['total_errors']})", color="#1f77b4")
    ax1.set_title("Distribusi Jarak Kesalahan Ordinal |Aktual - Prediksi|", fontweight="bold")
    ax1.set_xticks(xo)
    ax1.set_xticklabels(cats)
    ax1.set_ylabel("Jumlah Citra Salah (dari 718)")
    ax1.set_ylim(0, max(om) + 18)
    ax1.grid(True, axis="y", linestyle="--", alpha=0.5)
    ax1.legend()
    for bars in (bm, bv):
        for rect in bars:
            h = int(rect.get_height())
            ax1.annotate(str(h), (rect.get_x() + rect.get_width() / 2, h), xytext=(0, 3), textcoords="offset points", ha="center", fontsize=9, fontweight="bold")

    ax2.hist(vit_conf[vit_ok] * 100, bins=20, range=(30, 100), alpha=0.7, label=f"Benar (n={int(vit_ok.sum())}, rata-rata {vit_conf[vit_ok].mean()*100:.1f}%)", color="#2ca02c")
    ax2.hist(vit_conf[~vit_ok] * 100, bins=20, range=(30, 100), alpha=0.8, label=f"Salah (n={int((~vit_ok).sum())}, rata-rata {vit_conf[~vit_ok].mean()*100:.1f}%)", color="#d62728")
    ax2.axvline(80, color="#333333", linestyle="--", lw=1.4, label="Ambang Review Manual (80%)")
    ax2.set_title("Distribusi Confidence ViT-Base: Prediksi Benar vs Salah", fontweight="bold")
    ax2.set_xlabel("Confidence Score (%)")
    ax2.set_ylabel("Jumlah Citra")
    ax2.grid(True, linestyle="--", alpha=0.4)
    ax2.legend(fontsize=8.5, loc="upper left")
    plt.tight_layout()
    fig.savefig(FIG_DIR / "final_error_deep_dive.png", dpi=180, bbox_inches="tight")
    plt.close(fig)

    # --- Plot 4: Visual Disagreement & Shared Hard Cases (2x4) ---
    vit_wins_idx = np.where((pred_mob != y_true) & (pred_vit == y_true))[0]
    shared_err_idx = np.where((pred_mob != y_true) & (pred_vit != y_true))[0]
    # Pick diverse classes for both rows
    def pick_diverse(indices: np.ndarray, k: int = 4) -> list[int]:
        picked = []
        used_cls = set()
        for idx in indices:
            c = int(y_true[idx])
            if c not in used_cls:
                picked.append(int(idx))
                used_cls.add(c)
            if len(picked) == k:
                return picked
        for idx in indices:
            if int(idx) not in picked:
                picked.append(int(idx))
            if len(picked) == k:
                break
        return picked

    row_top = pick_diverse(vit_wins_idx, 4)
    row_bot = pick_diverse(shared_err_idx, 4)

    fig, axes = plt.subplots(2, 4, figsize=(12.6, 8.2), dpi=180, gridspec_kw={"hspace": 0.34, "wspace": 0.12})
    for col, idx in enumerate(row_top):
        ax = axes[0, col]
        with Image.open(RAW_DIR / df["rel_path"].iloc[idx]) as im:
            ax.imshow(im.convert("RGB"))
        ax.set_xticks([])
        ax.set_yticks([])
        for sp in ax.spines.values():
            sp.set_color("#2e7d32")
            sp.set_linewidth(2.0)
        ax.set_title(
            f"Aktual: {CLASSES[y_true[idx]]}\nViT: {CLASSES[pred_vit[idx]]} ({p_vit[idx].max()*100:.1f}%)\n6B: {CLASSES[pred_mob[idx]]} ({p_mob[idx].max()*100:.1f}%)",
            fontsize=8.3, fontweight="bold", color="#1b5e20", pad=5,
        )
    for col, idx in enumerate(row_bot):
        ax = axes[1, col]
        with Image.open(RAW_DIR / df["rel_path"].iloc[idx]) as im:
            ax.imshow(im.convert("RGB"))
        ax.set_xticks([])
        ax.set_yticks([])
        for sp in ax.spines.values():
            sp.set_color("#c62828")
            sp.set_linewidth(2.0)
        ax.set_title(
            f"Aktual: {CLASSES[y_true[idx]]}\nViT: {CLASSES[pred_vit[idx]]} ({p_vit[idx].max()*100:.1f}%)\n6B: {CLASSES[pred_mob[idx]]} ({p_mob[idx].max()*100:.1f}%)",
            fontsize=8.3, fontweight="bold", color="#b71c1c", pad=5,
        )
    fig.suptitle(
        "Analisis Kasus Kunci — Atas (Hijau): ViT Memperbaiki Kesalahan MobileNetV2 6B\nBawah (Merah): Kasus Tersulit (Kedua Model Sama-Sama Salah)",
        fontsize=11.5, fontweight="bold", y=0.98,
    )
    fig.subplots_adjust(top=0.84, bottom=0.03, left=0.03, right=0.97)
    fig.savefig(FIG_DIR / "final_disagreement_cases.png", dpi=180, bbox_inches="tight")
    plt.close(fig)

    summary = {
        "evaluation_protocol": {
            "official_test_count": int(len(df)),
            "clean_test_count": int(len(pd.read_csv(MANIFEST_DIR / "test_clean.csv"))),
            "perturbations_count": len(PERTURBATIONS),
        },
        "master_comparison_exp1_to_7": master_rows,
        "top2_paired_analysis": {
            "both_correct": both_ok,
            "vit_correct_mob_wrong": vit_only,
            "mob_correct_vit_wrong": mob_only,
            "both_wrong": both_err,
            "mcnemar_chi2": chi2,
            "mcnemar_exact_p": p_exact,
        },
        "ordinal_error_analysis": {"mobilenet6b": ord_mob, "vit_base": ord_vit},
        "confidence_review_calibration_split": "val.csv (704)",
        "confidence_review_thresholds_vit_val": conf_thresholds_val,
        "confidence_review_thresholds_vit": conf_thresholds,
        "robustness_summary": {
            "mobilenet6b_clean_acc": mob_clean_acc,
            "mobilenet6b_avg_perturbed_acc": mob_avg_pert,
            "mobilenet6b_avg_drop": round(mob_clean_acc - mob_avg_pert, 4),
            "vit_clean_acc": vit_clean_acc,
            "vit_avg_perturbed_acc": vit_avg_pert,
            "vit_avg_drop": round(vit_clean_acc - vit_avg_pert, 4),
        },
        "mobilenet6b": m_mob,
        "vit_base": m_vit,
        "selected_final_model": {
            "primary_model": "Exp 7: ViT-Base (google/vit-base-patch16-224)",
            "lightweight_fallback": "Exp 6B: MobileNetV2 (Partial Fine-Tuning)",
        },
    }
    (EVAL_DIR / "final_evaluation_metrics.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print("\n=== AGGREGATE SUMMARY ===")
    print(f"McNemar: both_ok={both_ok}, vit_only={vit_only}, mob_only={mob_only}, both_err={both_err} | chi2={chi2}, p={p_exact:.3e}")
    print(f"Ordinal Errors -> 6B: {ord_mob} | ViT: {ord_vit}")
    print(f"Robustness avg (7 perturbations) -> 6B: {mob_avg_pert*100:.2f}% (drop {(mob_clean_acc-mob_avg_pert)*100:.2f}%) | ViT: {vit_avg_pert*100:.2f}% (drop {(vit_clean_acc-vit_avg_pert)*100:.2f}%)")
    print("Saved reports/evaluation/final_evaluation_metrics.json and 4 figures.")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--part", choices=["mobilenet", "vit", "aggregate"], required=True)
    args = ap.parse_args()
    if args.part == "mobilenet":
        run_mobilenet_eval()
    elif args.part == "vit":
        run_vit_eval()
    else:
        run_aggregate()


if __name__ == "__main__":
    main()
