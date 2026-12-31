"""Pipeline inferensi ONNX Runtime, validasi citra, pemeriksaan kualitas, dan rekap lot TBS."""

# Alur prediksi (semua dipanggil dari RipenessClassifier.predict()):
#   1. load_rgb_image()          -> cek file valid, koreksi rotasi EXIF, ubah ke RGB
#   2. _compute_quality_report() -> cek blur (Laplacian), gelap/silau, kontras, ukuran
#   3. _preprocess()             -> resize 224x224 & normalisasi [-1, 1]
#   4. session.run()             -> prediksi ONNX INT8 -> aksi pabrik + flag cek manual (<80% / buram)

from __future__ import annotations

from dataclasses import dataclass
from http.client import HTTPException
from io import BytesIO
import json
from pathlib import Path
import tempfile
import time
from typing import Any
from urllib.error import URLError
from urllib.request import urlopen

import numpy as np
import onnxruntime as ort
from PIL import Image, ImageOps, UnidentifiedImageError
from scipy.ndimage import laplace

ROOT = Path(__file__).resolve().parent.parent
DEFAULT_MODEL_DIR = ROOT / "models" / "exp7_vit_onnx"
HF_MODEL_BASE_URL = "https://huggingface.co/AkmalGoldi/sawitgrade-vit-onnx/resolve/main"
CLASSES = ["0Immature", "1PartiallyRipe", "2FullyRipe", "3OverRipe", "4Decayed"]
ALLOWED_EXTENSIONS = {".jpg", ".jpeg", ".png", ".webp", ".bmp"}

# Batas pengaman aplikasi (hasil kalibrasi di val.csv pada notebook 09)
DEFAULT_CONF_THRESHOLD = 0.80  # Calibrated on val.csv (INT8: 95.99% @ 92.05%; FP32: 95.74% @ 93.47%) | test: 94.92% @ 93.18%
DEFAULT_BLUR_THRESHOLD = 250.0  # Calibrated on 256x256 val.csv (clean min=1345.1, blur r=1.5 p95=84.4, max=114.6)
MIN_BRIGHTNESS = 55.0
MAX_BRIGHTNESS = 205.0
MIN_CONTRAST = 25.0
MIN_SIDE_PX = 112

CLASS_METADATA: dict[str, dict[str, str]] = {
    "0Immature": {
        "index": "0",
        "label_id": "Mentah",
        "label_en": "Immature",
        "visual": "Warna kulit hitam keunguan pekat, buah masih rapat dan belum memberondol.",
        "action": "Tolak — Tahan Panen",
        "tone": "negative",
        "impact": "Kandungan minyak belum optimal; berisiko menurunkan rendemen (OER).",
    },
    "1PartiallyRipe": {
        "index": "1",
        "label_id": "Matang Sebagian",
        "label_en": "Partially Ripe",
        "visual": "Sebagian buah mulai merah-oranye, sisi lain masih gelap kehitaman.",
        "action": "Sortir Ulang",
        "tone": "warning",
        "impact": "Brondolan lepas masih terbatas; rendemen minyak belum mencapai puncak.",
    },
    "2FullyRipe": {
        "index": "2",
        "label_id": "Matang Optimal",
        "label_en": "Fully Ripe",
        "visual": "Warna merah marun tua hingga merah-oranye, mulai tampak beberapa rongga brondolan lepas.",
        "action": "Terima — Siap Olah",
        "tone": "positive",
        "impact": "Kematangan ideal untuk pengolahan CPO dengan OER optimal dan FFA rendah.",
    },
    "3OverRipe": {
        "index": "3",
        "label_id": "Lewat Matang",
        "label_en": "Overripe",
        "visual": "Banyak buah sudah rontok, duri kering mulai menonjol, sisa buah kemerahan hingga oranye.",
        "action": "Segera Olah",
        "tone": "warning",
        "impact": "Banyak brondolan lepas; segera proses agar kadar FFA tidak meningkat.",
    },
    "4Decayed": {
        "index": "4",
        "label_id": "Busuk",
        "label_en": "Decayed",
        "visual": "Mayoritas buah sudah rontok, menyisakan tandan dan duri kering cokelat kehitaman.",
        "action": "Tolak — Pisahkan",
        "tone": "negative",
        "impact": "Memicu lonjakan Asam Lemak Bebas (FFA) dan menurunkan mutu CPO.",
    },
}


class InvalidImageError(ValueError):
    """Raised when uploaded bytes or path cannot be decoded into a valid RGB image."""


@dataclass(frozen=True)
class QualityReport:
    width: int
    height: int
    sharpness: float
    brightness: float
    contrast: float
    is_blurry: bool
    is_dark: bool
    is_overexposed: bool
    is_low_contrast: bool
    is_low_res: bool
    warnings: tuple[str, ...]

    @property
    def status(self) -> str:
        return "Perlu Cek" if self.warnings else "Baik"


# 1. Validasi file/bytes tidak kosong, perbaiki rotasi EXIF, dan ubah ke RGB
def load_rgb_image(source: Path | str | bytes | BytesIO | Image.Image) -> Image.Image:
    """Validate and decode any supported input into a non-empty RGB PIL Image."""
    if isinstance(source, Image.Image):
        img = ImageOps.exif_transpose(source).convert("RGB")
    elif isinstance(source, (bytes, bytearray)):
        if not source:
            raise InvalidImageError("File citra kosong (0 byte).")
        img = _open_stream(BytesIO(source))
    elif isinstance(source, BytesIO):
        source.seek(0)
        if not source.getbuffer().nbytes:
            raise InvalidImageError("Stream citra kosong (0 byte).")
        img = _open_stream(source)
    else:
        path = Path(source)
        if not path.exists() or not path.is_file():
            raise InvalidImageError(f"File citra tidak ditemukan: {path.name}")
        if path.stat().st_size == 0:
            raise InvalidImageError(f"File citra kosong (0 byte): {path.name}")
        with path.open("rb") as fh:
            img = _open_stream(BytesIO(fh.read()))

    if img.width < 8 or img.height < 8:
        raise InvalidImageError(f"Dimensi citra terlalu kecil ({img.width}x{img.height} px).")
    return img


def _open_stream(stream: BytesIO) -> Image.Image:
    try:
        with Image.open(stream) as raw:
            raw.load()
            return ImageOps.exif_transpose(raw).convert("RGB")
    except (UnidentifiedImageError, OSError, SyntaxError, Image.DecompressionBombError) as exc:
        raise InvalidImageError(
            "File tidak dapat dibaca sebagai citra yang valid (format rusak atau ukuran terlalu besar)."
        ) from exc


def analyze_image_quality(
    image: Image.Image,
    blur_threshold: float = DEFAULT_BLUR_THRESHOLD,
) -> QualityReport:
    """Hitung ketajaman (Laplacian variance), kecerahan, dan kontras pada skala standar 256×256."""
    return _compute_quality_report(load_rgb_image(image), blur_threshold=blur_threshold)


# 2. Cek kualitas foto (buram via Laplacian, gelap/silau, kontras, ukuran kecil)
def _compute_quality_report(rgb: Image.Image, blur_threshold: float) -> QualityReport:
    w, h = rgb.size
    std_rgb = rgb.resize((256, 256), Image.Resampling.BILINEAR)
    arr = np.asarray(std_rgb, dtype=np.float32)
    gray = np.asarray(std_rgb.convert("L"), dtype=np.float32)

    sharpness = float(laplace(gray).var())
    brightness = float(arr.mean())
    contrast = float(gray.std())

    is_blurry = sharpness < blur_threshold
    is_dark = brightness < MIN_BRIGHTNESS
    is_overexposed = brightness > MAX_BRIGHTNESS
    is_low_contrast = contrast < MIN_CONTRAST
    is_low_res = min(w, h) < MIN_SIDE_PX

    warnings: list[str] = []
    if is_blurry:
        warnings.append("Foto tampak buram; silakan ambil ulang dengan kamera lebih fokus.")
    if is_dark:
        warnings.append("Pencahayaan terlalu gelap; pindah ke area lebih terang.")
    if is_overexposed:
        warnings.append("Pencahayaan terlalu silau; hindari pantulan cahaya langsung.")
    if is_low_contrast:
        warnings.append("Detail warna foto terlalu datar / kontras rendah.")
    if is_low_res:
        warnings.append(f"Ukuran foto terlalu kecil ({w}×{h} px); minimal {MIN_SIDE_PX}×{MIN_SIDE_PX} px.")

    return QualityReport(
        width=w,
        height=h,
        sharpness=round(sharpness, 1),
        brightness=round(brightness, 1),
        contrast=round(contrast, 1),
        is_blurry=is_blurry,
        is_dark=is_dark,
        is_overexposed=is_overexposed,
        is_low_contrast=is_low_contrast,
        is_low_res=is_low_res,
        warnings=tuple(warnings),
    )


def _softmax(logits: np.ndarray) -> np.ndarray:
    shifted = logits - np.max(logits)
    exps = np.exp(shifted)
    return exps / np.sum(exps)


def _download_file(url: str, dest: Path) -> None:
    """Download a file atomically via a .part temp file to prevent corrupt cache."""
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = dest.with_suffix(dest.suffix + ".part")
    try:
        with urlopen(url, timeout=120) as resp, tmp_path.open("wb") as out:
            while True:
                chunk = resp.read(1024 * 1024)
                if not chunk:
                    break
                out.write(chunk)
        tmp_path.replace(dest)
    except (URLError, OSError, HTTPException) as exc:
        tmp_path.unlink(missing_ok=True)
        raise RuntimeError(f"Gagal mengunduh artefak model dari {url}: {exc}") from exc


def _is_dir_writable(directory: Path) -> bool:
    probe = directory / ".write_probe"
    try:
        directory.mkdir(parents=True, exist_ok=True)
        probe.write_bytes(b"")
        probe.unlink(missing_ok=True)
        return True
    except OSError:
        return False


# Unduh otomatis model ONNX dari Hugging Face jika belum ada di lokal
def _ensure_cloud_model(target_dir: Path) -> Path:
    """Ensure ONNX metadata and weights exist, downloading from HF Model Hub on cloud deploy."""
    meta_path = target_dir / "metadata.json"
    if meta_path.exists():
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
        if (target_dir / meta["selected_file"]).exists():
            return target_dir

    # Fall back to system temp cache if repository directory is missing or read-only
    work_dir = target_dir if _is_dir_writable(target_dir) else Path(tempfile.gettempdir()) / "sawitgrade_vit_onnx"
    work_dir.mkdir(parents=True, exist_ok=True)

    meta_file = work_dir / "metadata.json"
    if not meta_file.exists():
        _download_file(f"{HF_MODEL_BASE_URL}/metadata.json", meta_file)
    meta = json.loads(meta_file.read_text(encoding="utf-8"))
    model_file = work_dir / meta["selected_file"]
    if not model_file.exists():
        _download_file(f"{HF_MODEL_BASE_URL}/{meta['selected_file']}", model_file)
    return work_dir


def _load_model_metadata(model_dir: Path) -> tuple[dict[str, Any], Path]:
    meta_path = model_dir / "metadata.json"
    if not meta_path.exists():
        raise FileNotFoundError(
            f"Direktori model ONNX tidak ditemukan: {model_dir}. "
            "Jalankan `python scripts/export_vit_onnx.py` terlebih dahulu."
        )
    meta = json.loads(meta_path.read_text(encoding="utf-8"))
    if meta["classes"] != CLASSES:
        raise ValueError(f"Urutan label model tidak sesuai standar: {meta['classes']}")
    model_file = model_dir / meta["selected_file"]
    if not model_file.exists():
        raise FileNotFoundError(f"File model ONNX tidak ditemukan: {model_file}")
    return meta, model_file


# Kumpulkan alasan wajib cek manual (keyakinan < 80% atau foto buram)
def _build_review_reasons(confidence: float, conf_threshold: float, is_blurry: bool) -> list[str]:
    reasons: list[str] = []
    if confidence < conf_threshold:
        conf_str = f"{confidence * 100:.1f}".replace(".", ",")
        reasons.append(f"Tingkat keyakinan {conf_str}% di bawah batas otomatis {conf_threshold * 100:.0f}%.")
    if is_blurry:
        reasons.append("Foto tampak buram sehingga rawan keliru dinilai.")
    return reasons


class RipenessClassifier:
    """Engine inferensi ringan berbasis ONNX Runtime (tanpa PyTorch/Transformers)."""

    def __init__(self, model_dir: Path | str = DEFAULT_MODEL_DIR, allow_download: bool | None = None):
        requested_dir = Path(model_dir)
        # Auto-download hanya aktif pada path model default (mis. deploy Streamlit Cloud)
        if allow_download is None:
            allow_download = requested_dir.resolve() == DEFAULT_MODEL_DIR.resolve()
        self.model_dir = _ensure_cloud_model(requested_dir) if allow_download else requested_dir

        meta, model_file = _load_model_metadata(self.model_dir)
        self.class_names: list[str] = meta["classes"]
        self.width = int(meta["width"])
        self.height = int(meta["height"])
        self.mean = np.array(meta["image_mean"], dtype=np.float32)
        self.std = np.array(meta["image_std"], dtype=np.float32)
        self.variant = str(meta.get("selected_variant", "int8")).upper()
        self.model_size_mib = round(model_file.stat().st_size / (1024 * 1024), 1)

        opts = ort.SessionOptions()
        opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        t0 = time.perf_counter()
        self.session = ort.InferenceSession(
            str(model_file),
            sess_options=opts,
            providers=["CPUExecutionProvider"],
        )
        self.input_name = self.session.get_inputs()[0].name
        self.load_sec = round(time.perf_counter() - t0, 3)

    @property
    def device_label(self) -> str:
        return f"ONNX Runtime · {self.variant} ({self.model_size_mib:.0f} MiB)"

    # 3a. Resize bilinear 224x224 & normalisasi [-1, 1] sesuai ViTImageProcessor
    def _preprocess(self, rgb: Image.Image) -> np.ndarray:
        resized = rgb.resize((self.width, self.height), Image.Resampling.BILINEAR)
        arr = np.asarray(resized, dtype=np.float32) / 255.0
        arr = (arr - self.mean) / self.std
        return np.transpose(arr, (2, 0, 1))[None, ...]

    # 3b. Alur prediksi utama: validasi -> cek kualitas -> ONNX INT8 -> aksi & flag cek manual
    def predict(
        self,
        source: Path | str | bytes | BytesIO | Image.Image,
        conf_threshold: float = DEFAULT_CONF_THRESHOLD,
        blur_threshold: float = DEFAULT_BLUR_THRESHOLD,
    ) -> dict[str, Any]:
        """Jalankan validasi kualitas dan inferensi ONNX, lalu kembalikan keputusan sortasi."""
        rgb = load_rgb_image(source)
        quality = _compute_quality_report(rgb, blur_threshold=blur_threshold)

        t0 = time.perf_counter()
        pixel_values = self._preprocess(rgb)
        logits = self.session.run(None, {self.input_name: pixel_values})[0][0]
        probs = _softmax(logits.astype(np.float64))
        latency_ms = (time.perf_counter() - t0) * 1000.0

        order = np.argsort(probs)[::-1]
        pred_idx, second_idx = int(order[0]), int(order[1])
        pred_class = self.class_names[pred_idx]
        confidence = float(probs[pred_idx])
        review_reasons = _build_review_reasons(confidence, conf_threshold, quality.is_blurry)
        meta = CLASS_METADATA[pred_class]

        return {
            "class_name": pred_class,
            "class_index": pred_idx,
            "label_id": meta["label_id"],
            "action": meta["action"],
            "tone": meta["tone"],
            "impact": meta["impact"],
            "confidence": confidence,
            "margin": float(confidence - probs[second_idx]),
            "runner_up_class": self.class_names[second_idx],
            "runner_up_prob": float(probs[second_idx]),
            "probabilities": {cls: float(probs[i]) for i, cls in enumerate(self.class_names)},
            "needs_manual_review": bool(review_reasons),
            "review_reasons": review_reasons,
            "conf_threshold": conf_threshold,
            "latency_ms": round(latency_ms, 2),
            "device": self.device_label,
            "quality": quality,
        }


# Hitung rekap jumlah & persentase per kelas untuk Tab Sortasi Batch
def summarize_batch(records: list[dict[str, Any]]) -> dict[str, Any]:
    """Aggregate lot-level grading counts, percentages, and manual-review queue."""
    total = len(records)
    counts = {cls: 0 for cls in CLASSES}
    review_count = 0
    blur_count = 0
    latencies: list[float] = []

    for rec in records:
        counts[rec["class_name"]] += 1
        if rec["needs_manual_review"]:
            review_count += 1
        if rec["quality"].is_blurry:
            blur_count += 1
        latencies.append(float(rec["latency_ms"]))

    shares = {cls: (counts[cls] / total * 100.0 if total else 0.0) for cls in CLASSES}
    rejected = counts["0Immature"] + counts["4Decayed"]

    return {
        "total": total,
        "counts": counts,
        "shares": shares,
        "optimal_count": counts["2FullyRipe"],
        "optimal_pct": shares["2FullyRipe"],
        "rejected_count": rejected,
        "rejected_pct": (rejected / total * 100.0 if total else 0.0),
        "review_count": review_count,
        "review_pct": (review_count / total * 100.0 if total else 0.0),
        "blur_count": blur_count,
        "avg_latency_ms": round(float(np.mean(latencies)), 2) if latencies else 0.0,
    }
