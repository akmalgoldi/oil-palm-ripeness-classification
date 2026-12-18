"""Plot helpers for the EDA notebook."""

from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from PIL import Image

from .eda_utils import CLASSES, IMAGES_DIR, save_grid

COLORS = ["#4C72B0", "#DD8452", "#55A868", "#C44E52", "#8172B3"]


def plot_class_distribution(manifest: pd.DataFrame, out_path: Path) -> None:
    counts = manifest["class_name"].value_counts().reindex(CLASSES)
    pct = counts / counts.sum() * 100
    split_pct = (
        pd.crosstab(manifest["split"], manifest["class_name"], normalize="index")
        .reindex(["Training", "Validation", "Testing"])[CLASSES]
        * 100
    )
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.8))
    bars = axes[0].bar(range(len(CLASSES)), counts.values, color=COLORS)
    axes[0].set_xticks(
        range(len(CLASSES)), [name[1:] for name in CLASSES], rotation=20, ha="right"
    )
    axes[0].set_ylabel("Jumlah citra")
    axes[0].set_title("Distribusi kelas (total 4.728 citra)")
    for bar, count, percent in zip(bars, counts.values, pct.values):
        axes[0].text(
            bar.get_x() + bar.get_width() / 2,
            count + 25,
            f"{count}\n({percent:.1f}%)",
            ha="center",
            va="bottom",
            fontsize=8,
        )
    axes[0].set_ylim(0, counts.max() * 1.18)

    bottom = np.zeros(3)
    for index, class_name in enumerate(CLASSES):
        values = split_pct[class_name].values
        axes[1].barh(
            ["Training", "Validation", "Testing"],
            values,
            left=bottom,
            color=COLORS[index],
            label=class_name[1:],
        )
        bottom += values
    axes[1].set_xlim(0, 100)
    axes[1].set_xlabel("Persentase (%)")
    axes[1].set_title("Proporsi kelas per split")
    axes[1].legend(
        loc="upper center", bbox_to_anchor=(0.5, -0.18), ncol=5, fontsize=8, frameon=False
    )
    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=160, bbox_inches="tight")
    plt.close(fig)


def plot_quality_distributions(stats: pd.DataFrame, out_path: Path) -> None:
    fig, axes = plt.subplots(2, 2, figsize=(12, 8))
    axes[0, 0].hist(stats["brightness"], bins=40, color=COLORS[0], edgecolor="white")
    axes[0, 0].set_title("Brightness (mean grayscale)")
    axes[0, 0].set_xlabel("nilai 0-255")
    axes[0, 0].set_ylabel("jumlah citra")

    axes[0, 1].hist(stats["contrast"], bins=40, color=COLORS[1], edgecolor="white")
    axes[0, 1].set_title("Contrast (std grayscale)")
    axes[0, 1].set_xlabel("standar deviasi")

    axes[1, 0].hist(stats["lap_var"], bins=50, color=COLORS[2], edgecolor="white")
    axes[1, 0].set_yscale("log")
    axes[1, 0].set_title("Ketajaman (Variance of Laplacian, skala log)")
    axes[1, 0].set_xlabel("Laplacian variance")
    axes[1, 0].set_ylabel("jumlah citra (log)")

    data = [stats.loc[stats["class_name"] == name, "lap_var"].values for name in CLASSES]
    axes[1, 1].boxplot(data, tick_labels=[name[1:] for name in CLASSES], showfliers=False)
    axes[1, 1].set_title("Laplacian variance per kelas")
    axes[1, 1].tick_params(axis="x", rotation=20)
    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=160, bbox_inches="tight")
    plt.close(fig)


def plot_quality_extremes(stats: pd.DataFrame, out_path: Path) -> None:
    groups = [
        ("Tergelap", stats.nsmallest(5, "brightness")),
        ("Tercemerlang", stats.nlargest(5, "brightness")),
        ("Paling blur (Laplacian rendah)", stats.nsmallest(5, "lap_var")),
        ("Kontras terendah", stats.nsmallest(5, "contrast")),
    ]
    items = []
    for title, frame in groups:
        for row in frame.itertuples(index=False):
            path = IMAGES_DIR / row.class_name / row.filename
            items.append(
                (
                    path,
                    f"{title}\n{row.filename}\n"
                    f"b={row.brightness:.0f} c={row.contrast:.0f} L={row.lap_var:.0f}",
                )
            )
    save_grid(items, out_path, cols=5)


def plot_near_duplicate_pairs(pairs: pd.DataFrame, out_path: Path, n: int = 8) -> None:
    cross = pairs[pairs["split_a"] != pairs["split_b"]].sort_values("dist").head(n)
    rows = max(1, (len(cross) + 1) // 2)
    fig, axes = plt.subplots(rows, 4, figsize=(13, 3.2 * rows))
    axes = np.atleast_2d(axes)
    for index, row in enumerate(cross.itertuples(index=False)):
        row_index, column_index = divmod(index, 2)
        for offset, (filename, split, class_name) in enumerate(
            [
                (row.file_a, row.split_a, row.class_a),
                (row.file_b, row.split_b, row.class_b),
            ]
        ):
            axis = axes[row_index, column_index * 2 + offset]
            with Image.open(IMAGES_DIR / class_name / filename) as image:
                axis.imshow(image.convert("RGB"))
            axis.set_title(f"{filename}\n{split} | {class_name} | d={row.dist}", fontsize=7)
            axis.axis("off")
    for axis in axes.ravel()[len(cross) * 2 :]:
        axis.axis("off")
    fig.suptitle("Pasangan near-duplicate lintas split (jarak hash minimum)", fontsize=12)
    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=160, bbox_inches="tight")
    plt.close(fig)
