from io import BytesIO
from pathlib import Path

import pandas as pd
from IPython.display import Image as IPImage, display
from PIL import Image


def show_preview(path: Path | str, max_w: int = 1400, quality: int = 90, width: int | None = 960) -> None:
    """Tampilkan preview JPEG tajam (HiDPI) inline tanpa mengubah file PNG asli."""
    with Image.open(path) as im:
        im = im.convert("RGB")
        if im.width > max_w:
            new_h = int(im.height * max_w / im.width)
            im = im.resize((max_w, new_h), Image.Resampling.LANCZOS)
        buf = BytesIO()
        im.save(buf, format="JPEG", quality=quality, optimize=True)
    display(IPImage(data=buf.getvalue(), format="jpeg", width=width))


def report_to_df(report_dict: dict) -> pd.DataFrame:
    """Ubah output_dict sklearn classification_report menjadi tabel rapi tanpa baris accuracy duplikat."""
    rows = {k: v for k, v in report_dict.items() if isinstance(v, dict)}
    df = pd.DataFrame(rows).T[["precision", "recall", "f1-score", "support"]]
    df[["precision", "recall", "f1-score"]] = df[["precision", "recall", "f1-score"]].round(4)
    df["support"] = df["support"].astype(int)
    return df
