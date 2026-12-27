"""Export Exp 7 ViT-Base to ONNX (FP32 + Dynamic INT8) and benchmark on all 718 test images."""
from __future__ import annotations

import json
from pathlib import Path
import time

import numpy as np
import onnxruntime as ort
from onnxruntime.quantization import QuantType, quantize_dynamic
import pandas as pd
from PIL import Image
from sklearn.metrics import f1_score
import torch
from transformers import ViTForImageClassification, ViTImageProcessor

ROOT = Path(__file__).resolve().parent.parent
SRC_MODEL_DIR = ROOT / "models" / "exp7_vit"
OUT_DIR = ROOT / "models" / "exp7_vit_onnx"
RAW_DIR = ROOT / "data" / "raw"
VAL_MANIFEST = ROOT / "data" / "processed" / "manifests" / "val.csv"
TEST_MANIFEST = ROOT / "data" / "processed" / "manifests" / "test.csv"
BENCH_JSON = ROOT / "reports" / "evaluation" / "onnx_deployment_benchmark.json"


def preprocess_pil(img: Image.Image, size: tuple[int, int], mean: list[float], std: list[float]) -> np.ndarray:
    resized = img.resize(size, Image.Resampling.BILINEAR)
    arr = np.asarray(resized, dtype=np.float32) / 255.0
    arr = (arr - np.array(mean, dtype=np.float32)) / np.array(std, dtype=np.float32)
    return np.transpose(arr, (2, 0, 1))[None, ...]  # (1, 3, H, W)


def benchmark_onnx(model_path: Path, df: pd.DataFrame, meta: dict) -> dict:
    size = (int(meta["width"]), int(meta["height"]))
    mean, std = meta["image_mean"], meta["image_std"]

    opts = ort.SessionOptions()
    opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL

    t_load0 = time.perf_counter()
    sess = ort.InferenceSession(str(model_path), sess_options=opts, providers=["CPUExecutionProvider"])
    load_sec = time.perf_counter() - t_load0

    in_name = sess.get_inputs()[0].name
    # Warm-up 1 pass
    dummy = np.zeros((1, 3, size[1], size[0]), dtype=np.float32)
    _ = sess.run(None, {in_name: dummy})

    y_true = df["label"].astype(int).to_numpy()
    preds = []
    latencies = []

    for rel in df["rel_path"]:
        with Image.open(RAW_DIR / rel) as im:
            rgb = im.convert("RGB")
        x = preprocess_pil(rgb, size, mean, std)
        t0 = time.perf_counter()
        logits = sess.run(None, {in_name: x})[0]
        latencies.append((time.perf_counter() - t0) * 1000.0)
        preds.append(int(np.argmax(logits, axis=1)[0]))

    y_pred = np.array(preds, dtype=int)
    acc = float(np.mean(y_pred == y_true))
    macro_f1 = float(f1_score(y_true, y_pred, average="macro", zero_division=0))
    size_mib = model_path.stat().st_size / (1024 * 1024)

    return {
        "file": model_path.name,
        "size_mib": round(size_mib, 2),
        "load_sec": round(load_sec, 3),
        "test_accuracy": round(acc, 4),
        "test_correct": int(np.sum(y_pred == y_true)),
        "test_total": int(len(y_true)),
        "macro_f1": round(macro_f1, 4),
        "latency_mean_ms": round(float(np.mean(latencies)), 2),
        "latency_p95_ms": round(float(np.percentile(latencies, 95)), 2),
    }


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    fp32_path = OUT_DIR / "vit_fp32.onnx"
    int8_path = OUT_DIR / "vit_int8.onnx"

    print(f"Loading PyTorch model from {SRC_MODEL_DIR}...")
    processor = ViTImageProcessor.from_pretrained(SRC_MODEL_DIR, local_files_only=True)
    model = ViTForImageClassification.from_pretrained(SRC_MODEL_DIR, local_files_only=True).cpu().eval()

    classes = [model.config.id2label[i] for i in range(model.config.num_labels)]
    meta = {
        "classes": classes,
        "width": int(processor.size["width"]),
        "height": int(processor.size["height"]),
        "image_mean": [float(v) for v in processor.image_mean],
        "image_std": [float(v) for v in processor.image_std],
        "source_model": "models/exp7_vit",
    }

    print(f"Exporting FP32 ONNX -> {fp32_path} ...")
    dummy = torch.randn(1, 3, meta["height"], meta["width"], dtype=torch.float32)
    with torch.no_grad():
        torch.onnx.export(
            model,
            (dummy,),
            str(fp32_path),
            export_params=True,
            opset_version=17,
            do_constant_folding=True,
            input_names=["pixel_values"],
            output_names=["logits"],
            dynamic_axes={"pixel_values": {0: "batch_size"}, "logits": {0: "batch_size"}},
        )
    del model  # free PyTorch RAM before quantization & evaluation

    print(f"Quantizing Dynamic INT8 -> {int8_path} ...")
    quantize_dynamic(
        model_input=str(fp32_path),
        model_output=str(int8_path),
        weight_type=QuantType.QUInt8,
    )

    df_val = pd.read_csv(VAL_MANIFEST)
    print(f"Benchmarking ONNX FP32 on {len(df_val)} validation images...")
    fp32_val = benchmark_onnx(fp32_path, df_val, meta)
    print("FP32 (val):", fp32_val)

    print(f"Benchmarking ONNX INT8 on {len(df_val)} validation images...")
    int8_val = benchmark_onnx(int8_path, df_val, meta)
    print("INT8 (val):", int8_val)

    # Select INT8 strictly on validation set (avoid test-set peeking)
    val_acc_drop = fp32_val["test_accuracy"] - int8_val["test_accuracy"]
    selected_variant = "int8" if val_acc_drop <= 0.005 else "fp32"
    selected_file = int8_path.name if selected_variant == "int8" else fp32_path.name

    df_test = pd.read_csv(TEST_MANIFEST)
    print(f"Final verification of ONNX FP32 on {len(df_test)} test images...")
    fp32_res = benchmark_onnx(fp32_path, df_test, meta)
    print("FP32 (test):", fp32_res)

    print(f"Final verification of ONNX INT8 on {len(df_test)} test images...")
    int8_res = benchmark_onnx(int8_path, df_test, meta)
    print("INT8 (test):", int8_res)

    acc_drop = fp32_res["test_accuracy"] - int8_res["test_accuracy"]

    meta["selected_variant"] = selected_variant
    meta["selected_file"] = selected_file
    (OUT_DIR / "metadata.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")

    report = {
        "selection_split": "val.csv (704)",
        "pytorch_ref": {"test_accuracy": 0.9234, "macro_f1": 0.9298, "size_mib": 327.33},
        "onnx_fp32_val": fp32_val,
        "onnx_int8_val": int8_val,
        "accuracy_drop_val_fp32_to_int8": round(val_acc_drop, 4),
        "onnx_fp32": fp32_res,
        "onnx_int8": int8_res,
        "accuracy_drop_fp32_to_int8": round(acc_drop, 4),
        "selected_variant": selected_variant,
        "selected_file": selected_file,
    }
    BENCH_JSON.parent.mkdir(parents=True, exist_ok=True)
    BENCH_JSON.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"\nSelected deployment model (from val.csv): {selected_file} (val acc drop: {val_acc_drop*100:.2f} pp)")
    print(f"Saved benchmark -> {BENCH_JSON}")


if __name__ == "__main__":
    main()
