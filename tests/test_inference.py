# Pengujian otomatis (18 test pytest): 5 kelas, kasus ragu (<80%), blur, file rusak, latensi (<1 dtk), batch, & HTML UI.
from __future__ import annotations

from io import BytesIO
import json
from pathlib import Path
import sys

import numpy as np
from PIL import Image, ImageEnhance, ImageFilter
import pytest

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from app.inference import (
    CLASSES,
    DEFAULT_CONF_THRESHOLD,
    InvalidImageError,
    RipenessClassifier,
    analyze_image_quality,
    load_rgb_image,
    summarize_batch,
)

SAMPLE_DIR = ROOT / "app" / "sample_images"
SAMPLES = json.loads((SAMPLE_DIR / "samples.json").read_text(encoding="utf-8"))


@pytest.fixture(scope="module")
def classifier() -> RipenessClassifier:
    clf = RipenessClassifier()
    # One warm-up forward pass so first-run ONNX Runtime overhead does not skew latency measurements.
    first_quick = next(s for s in SAMPLES if s["role"] == "quick")
    clf.predict(SAMPLE_DIR / first_quick["file"])
    return clf


def test_model_loads_with_expected_five_classes(classifier: RipenessClassifier) -> None:
    assert classifier.class_names == CLASSES
    assert len(classifier.class_names) == 5
    assert "torch" not in sys.modules
    assert "transformers" not in sys.modules


@pytest.mark.parametrize("sample", [s for s in SAMPLES if s["role"] == "quick"])
def test_functional_five_classes_unseen_samples(
    classifier: RipenessClassifier, sample: dict
) -> None:
    res = classifier.predict(SAMPLE_DIR / sample["file"])
    assert res["class_name"] == sample["true_class"]
    assert 0.80 <= res["confidence"] <= 1.0
    assert abs(sum(res["probabilities"].values()) - 1.0) < 1e-4
    assert res["margin"] >= 0.0
    assert res["needs_manual_review"] is False
    assert res["quality"].warnings == ()
    assert res["action"] and res["label_id"] and res["impact"]


def test_borderline_sample_triggers_manual_review_guard(classifier: RipenessClassifier) -> None:
    borderlines = [s for s in SAMPLES if s["role"] == "borderline"]
    assert len(borderlines) == 2
    for borderline in borderlines:
        res = classifier.predict(SAMPLE_DIR / borderline["file"], conf_threshold=DEFAULT_CONF_THRESHOLD)
        assert res["confidence"] < DEFAULT_CONF_THRESHOLD
        assert res["needs_manual_review"] is True
        assert any("di bawah batas" in r for r in res["review_reasons"])


def test_blur_detection_flags_manual_review(classifier: RipenessClassifier) -> None:
    sample = next(s for s in SAMPLES if s["true_class"] == "2FullyRipe" and s["role"] == "quick")
    img = load_rgb_image(SAMPLE_DIR / sample["file"]).filter(ImageFilter.GaussianBlur(radius=2.0))
    res = classifier.predict(img)
    assert res["quality"].is_blurry is True
    assert res["needs_manual_review"] is True
    assert any("buram" in w.lower() for w in res["quality"].warnings)


def test_quality_flags_dark_overexposed_and_low_res() -> None:
    dark = Image.fromarray(np.full((256, 256, 3), 20, dtype=np.uint8))
    bright = Image.fromarray(np.full((256, 256, 3), 240, dtype=np.uint8))
    flat_red = Image.fromarray(np.full((256, 256, 3), [220, 40, 20], dtype=np.uint8))
    tiny = Image.fromarray(np.random.default_rng(42).integers(0, 255, (64, 64, 3), dtype=np.uint8))

    assert analyze_image_quality(dark).is_dark is True
    assert analyze_image_quality(bright).is_overexposed is True
    assert analyze_image_quality(flat_red).is_low_contrast is True
    assert analyze_image_quality(tiny).is_low_res is True


def test_error_handling_invalid_inputs_and_missing_model(tmp_path: Path) -> None:
    with pytest.raises(InvalidImageError):
        load_rgb_image(b"")
    with pytest.raises(InvalidImageError):
        load_rgb_image(b"bukan-file-gambar-valid")
    with pytest.raises(InvalidImageError):
        load_rgb_image(tmp_path / "tidak_ada.jpg")

    tiny_bad = Image.fromarray(np.zeros((4, 4, 3), dtype=np.uint8))
    with pytest.raises(InvalidImageError):
        load_rgb_image(tiny_bad)

    with pytest.raises(FileNotFoundError):
        RipenessClassifier(model_dir=tmp_path / "missing_model_dir")


def test_decompression_bomb_converted_to_invalid_image_error(monkeypatch: pytest.MonkeyPatch) -> None:
    def _raise_bomb(*_args, **_kwargs):
        raise Image.DecompressionBombError("oversized image")

    monkeypatch.setattr(Image, "open", _raise_bomb)
    with pytest.raises(InvalidImageError):
        load_rgb_image(b"fake-bytes")


def test_partial_cache_triggers_cloud_download(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    import app.inference as inf

    # metadata.json exists, but the ONNX weight file is missing (simulates interrupted download)
    (tmp_path / "metadata.json").write_text(
        json.dumps(
            {
                "classes": CLASSES,
                "width": 224,
                "height": 224,
                "image_mean": [0.5, 0.5, 0.5],
                "image_std": [0.5, 0.5, 0.5],
                "selected_file": "vit_int8.onnx",
            }
        ),
        encoding="utf-8",
    )
    called: list[Path] = []

    def _fake_ensure(target: Path) -> Path:
        called.append(target)
        return target

    monkeypatch.setattr(inf, "_ensure_cloud_model", _fake_ensure)
    with pytest.raises(FileNotFoundError):
        RipenessClassifier(model_dir=tmp_path, allow_download=True)
    assert called == [tmp_path]


@pytest.mark.parametrize("mode,size,fmt", [("L", (256, 256), "PNG"), ("RGBA", (320, 200), "WEBP")])
def test_non_rgb_and_nonsquare_images_handled_gracefully(
    classifier: RipenessClassifier, mode: str, size: tuple[int, int], fmt: str
) -> None:
    sample = next(s for s in SAMPLES if s["role"] == "quick")
    base = load_rgb_image(SAMPLE_DIR / sample["file"]).resize(size).convert(mode)
    buf = BytesIO()
    base.save(buf, format=fmt)
    res = classifier.predict(buf.getvalue())
    assert res["class_name"] in CLASSES
    assert abs(sum(res["probabilities"].values()) - 1.0) < 1e-4


def test_performance_latency_under_one_second(classifier: RipenessClassifier) -> None:
    quick = [s for s in SAMPLES if s["role"] == "quick"]
    latencies = [classifier.predict(SAMPLE_DIR / s["file"])["latency_ms"] for s in quick]
    assert max(latencies) < 1000.0
    assert np.mean(latencies) < 500.0


def test_robustness_jpeg_brightness_and_rotation(classifier: RipenessClassifier) -> None:
    sample = next(s for s in SAMPLES if s["true_class"] == "2FullyRipe" and s["role"] == "quick")
    base = load_rgb_image(SAMPLE_DIR / sample["file"])

    jpeg_buf = BytesIO()
    base.save(jpeg_buf, format="JPEG", quality=30)
    darkened = ImageEnhance.Brightness(base).enhance(0.70)
    rotated = base.rotate(15, resample=Image.Resampling.BILINEAR)

    for variant in [jpeg_buf.getvalue(), darkened]:
        res = classifier.predict(variant)
        assert res["class_name"] == "2FullyRipe"
        assert abs(sum(res["probabilities"].values()) - 1.0) < 1e-4

    # Rotation introduces dark corner padding; verify pipeline stability & within-1 ordinal safety.
    rot_res = classifier.predict(rotated)
    assert abs(rot_res["class_index"] - 2) <= 1
    assert abs(sum(rot_res["probabilities"].values()) - 1.0) < 1e-4


def test_batch_summary_reconciles_totals(classifier: RipenessClassifier) -> None:
    records = [classifier.predict(SAMPLE_DIR / s["file"]) for s in SAMPLES]
    summary = summarize_batch(records)
    assert summary["total"] == len(SAMPLES)
    assert sum(summary["counts"].values()) == summary["total"]
    assert abs(sum(summary["shares"].values()) - 100.0) < 1e-4
    assert summary["review_count"] >= 1
    assert summary["optimal_count"] + summary["rejected_count"] <= summary["total"]


def test_ui_html_renderers_have_no_markdown_code_indentation(classifier: RipenessClassifier) -> None:
    from app.styles import (
        CUSTOM_CSS,
        _clean_html,
        render_batch_composition_panel,
        render_batch_empty_state,
        render_batch_kpi_strip,
        render_decision_panel,
        render_gallery_card,
        render_guide_thresholds_grid,
        render_kpi_strip,
        render_pipeline_strip,
        render_probability_bars,
        render_quality_details,
        render_quality_guide_table,
        render_sidebar_status,
        render_stage_image,
        render_topbar,
    )

    sample = next(s for s in SAMPLES if s["role"] == "borderline")
    res = classifier.predict(SAMPLE_DIR / sample["file"])
    summary = summarize_batch([res])
    empty_state = render_batch_empty_state(12)
    assert "Pakai 12 Foto Uji" in empty_state
    blocks = [
        _clean_html(CUSTOM_CSS),
        render_topbar(),
        render_stage_image("data:image/jpeg;base64,AA==", sample["code"], 256, 256),
        render_gallery_card("data:image/jpeg;base64,AA==", sample["code"], True),
        render_decision_panel(res, sample["code"]),
        render_kpi_strip(res),
        render_probability_bars(res),
        render_quality_details(res),
        render_batch_empty_state(12),
        render_batch_kpi_strip(summary),
        render_batch_composition_panel(summary),
        render_quality_guide_table(),
        render_guide_thresholds_grid(),
        render_pipeline_strip(),
        render_sidebar_status(0.32),
    ]
    for block in blocks:
        assert "{len(" not in block
        for line in block.splitlines():
            assert not line.startswith("    "), f"Indented HTML line could trigger Markdown code block: {line!r}"
