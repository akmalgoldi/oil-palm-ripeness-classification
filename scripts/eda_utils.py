"""Reusable EDA helpers for the oil palm TBS dataset."""

from __future__ import annotations

import hashlib
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
from PIL import Image
from scipy.fft import dct
from tqdm import tqdm

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "raw"
IMAGES_DIR = RAW / "Images"
SPLIT_DIR = RAW / "Train_val_test_split"

CLASSES = ["0Immature", "1PartiallyRipe", "2FullyRipe", "3OverRipe", "4Decayed"]
LABEL = {name: i for i, name in enumerate(CLASSES)}
SPLIT_NAMES = ["Training", "Validation", "Testing"]
SPLIT_SHORT = {"Training": "train", "Validation": "val", "Testing": "test"}
PREFIX_TO_CLASS = {
    "Immature": "0Immature",
    "PartiallyRipe": "1PartiallyRipe",
    "FullyRipe": "2FullyRipe",
    "OverRipe": "3OverRipe",
    "Decayed": "4Decayed",
}


def read_split(split: str) -> list[str]:
    path = SPLIT_DIR / f"{split}.txt"
    return [line.strip() for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def class_from_filename(filename: str) -> str:
    for prefix, class_name in PREFIX_TO_CLASS.items():
        if filename.startswith(prefix):
            return class_name
    raise ValueError(f"Label tidak dikenal: {filename}")


def build_manifest() -> pd.DataFrame:
    rows = []
    for split in SPLIT_NAMES:
        for filename in read_split(split):
            class_name = class_from_filename(filename)
            rows.append(
                {
                    "filename": filename,
                    "class_name": class_name,
                    "label": LABEL[class_name],
                    "split": split,
                    "rel_path": f"Images/{class_name}/{filename}",
                }
            )
    manifest = pd.DataFrame(rows)
    manifest["exists"] = [
        (IMAGES_DIR / row.class_name / row.filename).is_file()
        for row in manifest.itertuples(index=False)
    ]
    return manifest


def image_stats(path: Path) -> dict:
    result = {"ok": False, "error": None}
    try:
        with Image.open(path) as image:
            image.load()
            result.update(
                width=image.width,
                height=image.height,
                mode=image.mode,
                format=image.format,
                exif_orientation=image.getexif().get(274, 1),
            )
            arr = np.asarray(image.convert("RGB"), dtype=np.uint8)
        gray = cv2.cvtColor(arr, cv2.COLOR_RGB2GRAY)
        hsv = cv2.cvtColor(arr, cv2.COLOR_RGB2HSV)
        smooth = cv2.medianBlur(gray, 3)
        sobel_x = cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=3)
        sobel_y = cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=3)
        energy_x = float(np.abs(sobel_x).mean())
        energy_y = float(np.abs(sobel_y).mean())
        energy_total = energy_x + energy_y
        result.update(
            brightness=float(gray.mean()),
            contrast=float(gray.std()),
            lap_var=float(cv2.Laplacian(gray, cv2.CV_64F).var()),
            sat_mean=float(hsv[..., 1].mean()),
            dark_ratio=float((gray < 30).mean()),
            bright_ratio=float((gray > 225).mean()),
            noise_sigma=float((gray.astype(np.float32) - smooth).std()),
            # 0,5 berarti tidak ada arah tepi dominan; jauh dari 0,5 berarti struktur horizontal/vertikal
            edge_h_ratio=energy_x / energy_total if energy_total > 0 else 0.5,
            ok=True,
        )
    except Exception as exc:  # file rusak harus tercatat, bukan menghentikan scan
        result["error"] = f"{type(exc).__name__}: {exc}"
    return result


def scan_images(manifest: pd.DataFrame, verbose: bool = True) -> pd.DataFrame:
    rows = []
    for row in tqdm(
        manifest.to_dict("records"), total=len(manifest), desc="Scan gambar", disable=not verbose
    ):
        path = IMAGES_DIR / row["class_name"] / row["filename"]
        stats = image_stats(path)
        stats["file_size"] = path.stat().st_size if path.exists() else 0
        rows.append({**row, **stats})
    return pd.DataFrame(rows)


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def dhash(path: Path, hash_size: int = 8) -> int:
    with Image.open(path) as image:
        gray = image.convert("L").resize(
            (hash_size + 1, hash_size), Image.Resampling.LANCZOS
        )
    pixels = np.asarray(gray, dtype=np.int16)
    bits = (pixels[:, 1:] > pixels[:, :-1]).flatten()
    return int.from_bytes(np.packbits(bits).tobytes(), "big")


def phash(path: Path, hash_size: int = 8, highfreq_factor: int = 4) -> int:
    size = hash_size * highfreq_factor
    with Image.open(path) as image:
        gray = image.convert("L").resize((size, size), Image.Resampling.LANCZOS)
    pixels = np.asarray(gray, dtype=np.float32)
    coefficients = dct(dct(pixels, axis=0), axis=1)
    low = coefficients[:hash_size, :hash_size]
    median = np.median(low[1:, 1:])
    bits = (low > median).flatten()
    return int.from_bytes(np.packbits(bits).tobytes(), "big")


def hash_images(manifest: pd.DataFrame, verbose: bool = True) -> pd.DataFrame:
    rows = []
    for row in tqdm(
        manifest.to_dict("records"), total=len(manifest), desc="Hash gambar", disable=not verbose
    ):
        path = IMAGES_DIR / row["class_name"] / row["filename"]
        rows.append(
            {
                "filename": row["filename"],
                "sha256": sha256_file(path),
                "dhash": dhash(path),
                "phash": phash(path),
            }
        )
    return pd.DataFrame(rows)


_POPCOUNT = np.array([value.bit_count() for value in range(256)], dtype=np.uint8)


def near_pairs(hashes, threshold: int = 8) -> list[tuple[int, int, int]]:
    arr = np.asarray(hashes, dtype=np.uint64)
    pairs = []
    for i in range(len(arr) - 1):
        xor = arr[i + 1 :] ^ arr[i]
        counts = _POPCOUNT[xor.view(np.uint8).reshape(-1, 8)].sum(axis=1, dtype=np.uint16)
        for offset in np.flatnonzero(counts <= threshold):
            pairs.append((i, i + 1 + int(offset), int(counts[offset])))
    return pairs


def pairs_to_frame(
    pairs: list[tuple[int, int, int]], manifest: pd.DataFrame, distance_col: str
) -> pd.DataFrame:
    columns = [
        "file_a", "file_b", "class_a", "class_b", "split_a", "split_b",
        "path_a", "path_b", "same_split", "same_class", "split_pair", distance_col,
    ]
    if not pairs:
        return pd.DataFrame(columns=columns)
    left = manifest.iloc[[pair[0] for pair in pairs]].reset_index(drop=True)
    right = manifest.iloc[[pair[1] for pair in pairs]].reset_index(drop=True)
    frame = pd.DataFrame(
        {
            "file_a": left["filename"],
            "file_b": right["filename"],
            "class_a": left["class_name"],
            "class_b": right["class_name"],
            "split_a": left["split"],
            "split_b": right["split"],
            "path_a": left["rel_path"],
            "path_b": right["rel_path"],
            "same_split": left["split"].to_numpy() == right["split"].to_numpy(),
            "same_class": left["class_name"].to_numpy() == right["class_name"].to_numpy(),
            distance_col: [pair[2] for pair in pairs],
        }
    )
    frame["split_pair"] = [
        "-".join(sorted(pair)) for pair in zip(frame["split_a"], frame["split_b"])
    ]
    return frame


def merge_near_pairs(
    dhash_frame: pd.DataFrame, phash_frame: pd.DataFrame, threshold: int
) -> pd.DataFrame:
    left = dhash_frame[dhash_frame["dhash_dist"] <= threshold].copy()
    right = phash_frame[phash_frame["phash_dist"] <= threshold].copy()
    left["method"] = "dhash"
    left["dist"] = left["dhash_dist"]
    right["method"] = "phash"
    right["dist"] = right["phash_dist"]
    columns = [
        "file_a", "file_b", "class_a", "class_b", "split_a", "split_b",
        "dist", "method",
    ]
    combined = pd.concat([left[columns], right[columns]], ignore_index=True)
    combined["key"] = [
        tuple(sorted(pair)) for pair in zip(combined["file_a"], combined["file_b"])
    ]
    best = combined.loc[combined.groupby("key")["dist"].idxmin()].reset_index(drop=True)
    best["same_class"] = best["class_a"] == best["class_b"]
    best["split_pair"] = [
        "-".join(sorted([first, second]))
        for first, second in zip(best["split_a"], best["split_b"])
    ]
    return best.sort_values("dist").reset_index(drop=True)


def files_in_split(pairs: pd.DataFrame, split: str) -> set[str]:
    return set(pairs.loc[pairs["split_a"] == split, "file_a"]) | set(
        pairs.loc[pairs["split_b"] == split, "file_b"]
    )


def split_class_table(manifest: pd.DataFrame) -> pd.DataFrame:
    table = pd.crosstab(manifest["class_name"], manifest["split"])
    table = table.reindex(index=CLASSES, columns=SPLIT_NAMES, fill_value=0)
    table["Total"] = table.sum(axis=1)
    return table


def split_class_percent(manifest: pd.DataFrame) -> pd.DataFrame:
    table = pd.crosstab(manifest["split"], manifest["class_name"], normalize="index") * 100
    return table.reindex(index=SPLIT_NAMES, columns=CLASSES)


def sample_by_brightness(manifest_stats: pd.DataFrame, n: int = 4) -> pd.DataFrame:
    quantiles = np.linspace(0.05, 0.95, n)
    picks = []
    for class_name in CLASSES:
        group = manifest_stats[manifest_stats["class_name"] == class_name].sort_values("brightness")
        positions = [int(round(q * (len(group) - 1))) for q in quantiles]
        picks.append(group.iloc[positions])
    return pd.concat(picks)


def save_grid(items, out_path: Path, cols: int = 5) -> None:
    import matplotlib.pyplot as plt

    rows = max(1, (len(items) + cols - 1) // cols)
    fig, axes = plt.subplots(rows, cols, figsize=(cols * 3.2, rows * 3.4))
    axes = np.atleast_1d(axes).ravel()
    for axis, (path, caption) in zip(axes, items):
        with Image.open(path) as image:
            axis.imshow(image.convert("RGB"))
        axis.set_title(caption, fontsize=7)
        axis.axis("off")
    for axis in axes[len(items) :]:
        axis.axis("off")
    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=160, bbox_inches="tight")
    plt.close(fig)
