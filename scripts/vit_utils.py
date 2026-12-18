from pathlib import Path
import random
import numpy as np
import pandas as pd
from PIL import Image
from sklearn.metrics import classification_report, confusion_matrix, precision_recall_fscore_support
import torch
from torch import nn
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms
from transformers import ViTForImageClassification, ViTImageProcessor

ROOT = Path(__file__).resolve().parent.parent
RAW_DIR = ROOT / "data" / "raw"
MODEL_ID = "google/vit-base-patch16-224"
CLASSES = ["0Immature", "1PartiallyRipe", "2FullyRipe", "3OverRipe", "4Decayed"]


def set_torch_seed(seed: int = 42) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def build_vit_transform(processor: ViTImageProcessor) -> transforms.Compose:
    """Transform cepat setara ViTImageProcessor (bilinear resize 224x224 + normalize [-1, 1])."""
    h = processor.size["height"]
    w = processor.size["width"]
    return transforms.Compose(
        [
            transforms.Resize((h, w), interpolation=transforms.InterpolationMode.BILINEAR),
            transforms.ToTensor(),
            transforms.Normalize(mean=processor.image_mean, std=processor.image_std),
        ]
    )


class PalmManifestDataset(Dataset):
    def __init__(self, manifest_path: Path | str, transform: transforms.Compose):
        df = pd.read_csv(manifest_path)
        if df.empty:
            raise ValueError(f"Manifest kosong: {manifest_path}")
        self.paths = [RAW_DIR / rel for rel in df["rel_path"]]
        self.labels = df["label"].astype(int).tolist()
        self.transform = transform

    def __len__(self) -> int:
        return len(self.paths)

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, int]:
        with Image.open(self.paths[idx]) as im:
            img = im.convert("RGB")
        return self.transform(img), self.labels[idx]


def make_vit_loader(
    manifest_path: Path | str,
    processor: ViTImageProcessor,
    batch_size: int = 16,
    shuffle: bool = False,
    seed: int = 42,
) -> DataLoader:
    ds = PalmManifestDataset(manifest_path, build_vit_transform(processor))
    gen = torch.Generator().manual_seed(seed) if shuffle else None
    return DataLoader(
        ds,
        batch_size=batch_size,
        shuffle=shuffle,
        num_workers=0,  # aman untuk RAM 8 GB di Windows
        pin_memory=torch.cuda.is_available(),
        generator=gen,
    )


def build_vit_model(
    model_name: str = MODEL_ID, num_classes: int = 5
) -> ViTForImageClassification:
    id2label = {i: c for i, c in enumerate(CLASSES[:num_classes])}
    label2id = {c: i for i, c in id2label.items()}
    return ViTForImageClassification.from_pretrained(
        model_name,
        num_labels=num_classes,
        id2label=id2label,
        label2id=label2id,
        ignore_mismatched_sizes=True,
    )


def summarize_checkpoint(df_hist: pd.DataFrame, monitor: str = "val_loss") -> dict:
    """Ambil metrik tepat pada epoch checkpoint terbaik (val_loss terendah)."""
    if df_hist.empty:
        raise ValueError("History DataFrame kosong.")
    finite = df_hist[monitor].replace([np.inf, -np.inf], np.nan).dropna()
    row_idx = int(finite.idxmin()) if not finite.empty else int(len(df_hist) - 1)
    row = df_hist.loc[row_idx]
    tr_acc, val_acc = float(row["accuracy"]), float(row["val_accuracy"])
    return {
        "checkpoint_epoch": row_idx + 1,
        "checkpoint_val_loss": round(float(row["val_loss"]), 4) if not finite.empty else None,
        "checkpoint_val_acc": round(val_acc, 4),
        "checkpoint_train_loss": round(float(row["loss"]), 4),
        "checkpoint_train_acc": round(tr_acc, 4),
        "checkpoint_gap": round(tr_acc - val_acc, 4),
    }


@torch.no_grad()
def evaluate_vit(
    model: nn.Module,
    loader: DataLoader,
    device: torch.device,
    class_names: list[str] = CLASSES,
) -> dict:
    model.eval()
    criterion = nn.CrossEntropyLoss(reduction="sum")
    total_loss, total_n = 0.0, 0
    all_true, all_probs = [], []

    use_amp = device.type == "cuda"
    for x, y in loader:
        x = x.to(device, non_blocking=True)
        y = y.to(device, non_blocking=True)
        with torch.amp.autocast(device_type=device.type, enabled=use_amp):
            logits = model(pixel_values=x).logits
            total_loss += float(criterion(logits, y).item())
        probs = torch.softmax(logits.float(), dim=1).cpu().numpy()
        all_probs.append(probs)
        all_true.append(y.cpu().numpy())
        total_n += len(y)

    y_true = np.concatenate(all_true, axis=0)
    y_probs = np.concatenate(all_probs, axis=0)
    y_pred = np.argmax(y_probs, axis=1)
    labels_list = list(range(len(class_names)))

    p_m, r_m, f1_m, _ = precision_recall_fscore_support(y_true, y_pred, average="macro", zero_division=0)
    p_w, r_w, f1_w, _ = precision_recall_fscore_support(y_true, y_pred, average="weighted", zero_division=0)

    return {
        "test_loss": float(total_loss / total_n),
        "test_accuracy": float(np.mean(y_true == y_pred)),
        "macro_precision": float(p_m),
        "macro_recall": float(r_m),
        "macro_f1": float(f1_m),
        "weighted_precision": float(p_w),
        "weighted_recall": float(r_w),
        "weighted_f1": float(f1_w),
        "confusion_matrix": confusion_matrix(y_true, y_pred, labels=labels_list),
        "classification_report_dict": classification_report(
            y_true, y_pred, labels=labels_list, target_names=class_names, output_dict=True, zero_division=0
        ),
        "classification_report_text": classification_report(
            y_true, y_pred, labels=labels_list, target_names=class_names, zero_division=0
        ),
        "y_true": y_true,
        "y_pred": y_pred,
        "y_probs": y_probs,
    }
