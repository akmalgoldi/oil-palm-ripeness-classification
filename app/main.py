"""Antarmuka web Streamlit SawitGrade QC untuk sortasi tunggal, batch, dan panduan mutu TBS."""

# Alur aplikasi (mulai dari main() di bawah):
#   get_classifier()    -> muat model ONNX sekali di cache
#   _render_sidebar()   -> slider batas cek manual (80%) & ketajaman (250)
#   render_single_tab() -> Tab 1: upload / 12 galeri TBS -> hasil prediksi
#   render_batch_tab()  -> Tab 2: prediksi banyak foto -> rekap + unduh CSV
#   render_guide_tab()  -> Tab 3: panduan 5 kelas & detail teknis model

from __future__ import annotations

import base64
import hashlib
from io import BytesIO
import json
from pathlib import Path
import sys

import pandas as pd
from PIL import Image, ImageFilter
import streamlit as st

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from app.inference import (
    DEFAULT_BLUR_THRESHOLD,
    DEFAULT_CONF_THRESHOLD,
    InvalidImageError,
    RipenessClassifier,
    load_rgb_image,
    summarize_batch,
)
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

SAMPLE_DIR = Path(__file__).resolve().parent / "sample_images"
SAMPLES_META = SAMPLE_DIR / "samples.json"
IMAGE_TYPES = ["jpg", "jpeg", "png", "webp", "bmp"]


# 1. Muat model ONNX sekali di cache agar tidak reload tiap klik
@st.cache_resource(show_spinner="Menyiapkan sistem sortasi...")
def get_classifier() -> RipenessClassifier:
    """Muat model ONNX sekali lalu simpan di cache resource Streamlit."""
    return RipenessClassifier()


@st.cache_data(show_spinner=False)
def load_demo_samples() -> list[dict]:
    if not SAMPLES_META.exists():
        return []
    return json.loads(SAMPLES_META.read_text(encoding="utf-8"))


def _image_to_data_uri(img: Image.Image, max_side: int = 512, quality: int = 86) -> str:
    work = img.copy()
    work.thumbnail((max_side, max_side), Image.Resampling.LANCZOS)
    buf = BytesIO()
    work.save(buf, format="JPEG", quality=quality, optimize=True)
    b64 = base64.b64encode(buf.getvalue()).decode("ascii")
    return f"data:image/jpeg;base64,{b64}"


@st.cache_data(show_spinner=False)
def load_gallery_thumbnails(filenames: tuple[str, ...]) -> dict[str, str]:
    thumbs: dict[str, str] = {}
    for fname in filenames:
        path = SAMPLE_DIR / fname
        if not path.exists():
            continue
        with Image.open(path) as im:
            thumbs[fname] = _image_to_data_uri(im.convert("RGB"), max_side=220, quality=78)
    return thumbs


def _select_gallery_sample(sample: dict) -> None:
    st.session_state["active_sample"] = sample
    # Naikkan versi key agar file_uploader ter-reset saat pengguna berpindah ke foto galeri
    st.session_state["single_uploader_ver"] = st.session_state.get("single_uploader_ver", 0) + 1


def _resolve_single_input(uploader_key: str) -> tuple[Image.Image | None, str, bytes | None, bool]:
    """Ambil citra dari file unggahan atau sampel galeri aktif dan tangani file tidak valid."""
    existing_upload = st.session_state.get(uploader_key)
    uploaded_bytes = existing_upload.getvalue() if existing_upload is not None else None
    uploaded_name = existing_upload.name if existing_upload is not None else None

    if uploaded_bytes is not None:
        source, label = uploaded_bytes, (uploaded_name or "Foto Unggahan")
    elif st.session_state.get("active_sample"):
        item = st.session_state["active_sample"]
        source, label = SAMPLE_DIR / item["file"], item.get("code", item["orig_filename"])
    else:
        return None, "", None, False

    try:
        return load_rgb_image(source), label, uploaded_bytes, False
    except InvalidImageError as exc:
        st.error(str(exc))
        return None, label, uploaded_bytes, True


def _render_single_gallery(samples: list[dict], uploaded_bytes: bytes | None) -> None:
    if not samples:
        return
    st.markdown(
        _clean_html(
            f"""
            <div class="sg-section-head">
              <div class="sg-section-title">Contoh Foto TBS</div>
              <div class="sg-section-note">{len(samples)} foto uji, klik untuk melihat hasil</div>
            </div>
            """
        ),
        unsafe_allow_html=True,
    )
    thumbs = load_gallery_thumbnails(tuple(s["file"] for s in samples))
    active_code = (
        (st.session_state.get("active_sample") or {}).get("code")
        if uploaded_bytes is None
        else None
    )
    with st.container(key="sg_gallery_grid"):
        for idx, item in enumerate(samples):
            code = item.get("code", f"TBS-{idx + 1:02d}")
            with st.container(key=f"gal_card_{idx}"):
                st.markdown(
                    render_gallery_card(thumbs.get(item["file"], ""), code, is_active=(code == active_code)),
                    unsafe_allow_html=True,
                )
                st.button(code, key=f"btn_gal_{code}", width="stretch", on_click=_select_gallery_sample, args=(item,))


# Tab 1: tampilkan foto aktif, hasil prediksi, dan galeri 12 sampel
def render_single_tab(clf: RipenessClassifier, conf_thresh: float, blur_thresh: float) -> None:
    """Tampilkan tab Sortasi Tunggal: input foto, keputusan model, dan galeri sampel."""
    samples = load_demo_samples()
    st.session_state.setdefault("active_sample", samples[0] if samples else None)
    st.session_state.setdefault("single_uploader_ver", 0)

    col_left, col_right = st.columns([5, 6], gap="large")
    with col_left:
        uploader_key = f"single_uploader_{st.session_state['single_uploader_ver']}"
        image, source_label, uploaded_bytes, had_error = _resolve_single_input(uploader_key)
        simulate_blur = st.session_state.get("simulate_blur_toggle", False)

        if image is not None:
            display_img = image.filter(ImageFilter.GaussianBlur(radius=2.0)) if simulate_blur else image
            display_label = f"{source_label} · simulasi buram" if simulate_blur else source_label
            stage_uri = _image_to_data_uri(display_img, max_side=640, quality=88)
            st.markdown(
                render_stage_image(stage_uri, display_label, display_img.width, display_img.height),
                unsafe_allow_html=True,
            )
        else:
            display_img, display_label = None, source_label
            if not had_error:
                st.info("Pilih salah satu foto di galeri bawah atau unggah foto TBS baru.")

        uploaded = st.file_uploader(
            "Unggah foto TBS baru (.jpg, .png, .webp)",
            type=IMAGE_TYPES,
            label_visibility="collapsed",
            key=uploader_key,
        )
        if uploaded is not None and uploaded_bytes is None:
            st.rerun()

        st.toggle(
            "Simulasi foto buram",
            value=simulate_blur,
            key="simulate_blur_toggle",
            help="Uji peringatan otomatis saat foto kamera tidak fokus.",
        )

    with col_right:
        if display_img is not None:
            result = clf.predict(display_img, conf_threshold=conf_thresh, blur_threshold=blur_thresh)
            st.markdown(render_decision_panel(result, display_label), unsafe_allow_html=True)
            st.markdown(render_kpi_strip(result), unsafe_allow_html=True)
            st.markdown(render_probability_bars(result), unsafe_allow_html=True)
            with st.expander("Detail kualitas foto", expanded=bool(result["quality"].warnings)):
                st.markdown(render_quality_details(result), unsafe_allow_html=True)

    _render_single_gallery(samples, uploaded_bytes)


# Tab 2 helper: kumpulkan file upload atau 12 foto uji
def _collect_batch_inputs(samples: list[dict]) -> list[tuple[str, bytes | Path]]:
    st.session_state.setdefault("batch_uploader_ver", 0)
    top_l, top_r = st.columns([8, 4], gap="medium")
    with top_l:
        uploads = st.file_uploader(
            "Unggah beberapa foto TBS untuk direkap sekaligus",
            type=IMAGE_TYPES,
            accept_multiple_files=True,
            key=f"batch_uploader_{st.session_state['batch_uploader_ver']}",
        )
    with top_r:
        st.markdown('<div class="sg-panel-title" style="margin-bottom:0.95rem;">Contoh Cepat</div>', unsafe_allow_html=True)
        use_demo_lot = st.button(f"Pakai {len(samples)} Foto Uji", type="primary", width="stretch", disabled=not samples)
        if use_demo_lot:
            st.session_state["run_demo_lot"] = True
            if uploads:
                st.session_state["batch_uploader_ver"] += 1
                st.rerun()
        elif uploads:
            st.session_state["run_demo_lot"] = False

    if uploads:
        return [(f.name, f.getvalue()) for f in uploads]
    if st.session_state.get("run_demo_lot") and samples:
        return [(s.get("code", s["orig_filename"]), SAMPLE_DIR / s["file"]) for s in samples]
    return []


# Tab 2 helper: jalankan prediksi untuk semua foto (pakai cache sesi)
def _run_batch_inference(
    clf: RipenessClassifier,
    inputs: list[tuple[str, bytes | Path]],
    conf_thresh: float,
    blur_thresh: float,
) -> tuple[list[dict], list[tuple[str, str]]]:
    cache_items = tuple(
        (name, hashlib.sha256(payload).hexdigest() if isinstance(payload, (bytes, bytearray)) else str(payload))
        for name, payload in inputs
    )
    batch_key = (cache_items, round(conf_thresh, 4), round(blur_thresh, 2))
    cached = st.session_state.get("batch_cache")
    if cached and cached["key"] == batch_key:
        return cached["records"], cached["errors"]

    records, errors = [], []
    for name, payload in inputs:
        try:
            res = clf.predict(payload, conf_threshold=conf_thresh, blur_threshold=blur_thresh)
            res["filename"] = name
            records.append(res)
        except InvalidImageError as exc:
            errors.append((name, str(exc)))
    st.session_state["batch_cache"] = {"key": batch_key, "records": records, "errors": errors}
    return records, errors


def _safe_csv_cell(value: str) -> str:
    # Cegah formula injection saat CSV dibuka di Excel/Spreadsheet
    return f"'{value}" if value.startswith(("=", "+", "-", "@", "\t", "\r")) else value


# Tab 2 helper: susun tabel hasil batch untuk ditampilkan & diunduh CSV
def _build_batch_table(records: list[dict]) -> pd.DataFrame:
    return pd.DataFrame(
        [
            {
                "Kode / File": _safe_csv_cell(r["filename"]),
                "Kematangan": r["label_id"],
                "Keyakinan (%)": round(r["confidence"] * 100.0, 1),
                "Keputusan": "Verifikasi Manual" if r["needs_manual_review"] else r["action"],
                "Kualitas Foto": r["quality"].status,
                "Waktu (ms)": r["latency_ms"],
            }
            for r in records
        ]
    )


# Tab 2: ringkasan lot, komposisi kelas, tabel hasil, dan unduh CSV
def render_batch_tab(clf: RipenessClassifier, conf_thresh: float, blur_thresh: float) -> None:
    """Tampilkan tab Sortasi Batch: ringkasan lot, tabel hasil, dan unduhan CSV."""
    samples = load_demo_samples()
    inputs = _collect_batch_inputs(samples)
    if not inputs:
        st.markdown(render_batch_empty_state(len(samples)), unsafe_allow_html=True)
        return

    records, errors = _run_batch_inference(clf, inputs, conf_thresh, blur_thresh)
    if errors:
        err_lines = "; ".join(f"{name}: {msg}" for name, msg in errors)
        st.warning(f"{len(errors)} file dilewati karena tidak valid — {err_lines}")
    if not records:
        return

    summary = summarize_batch(records)
    st.markdown(render_batch_kpi_strip(summary), unsafe_allow_html=True)
    st.markdown(render_batch_composition_panel(summary), unsafe_allow_html=True)

    table_df = _build_batch_table(records)
    st.dataframe(
        table_df,
        width="stretch",
        hide_index=True,
        height=min(500, 38 + 35 * len(table_df)),
        column_config={
            "Keyakinan (%)": st.column_config.NumberColumn("Keyakinan (%)", format="%.1f"),
            "Waktu (ms)": st.column_config.NumberColumn("Waktu (ms)", format="%.1f"),
        },
    )
    st.download_button(
        label="Unduh Rekap (.csv)",
        data=table_df.to_csv(index=False).encode("utf-8"),
        file_name="sawitgrade_lot_report.csv",
        mime="text/csv",
    )


# Tab 3: tabel kriteria 5 kelas, batas cek otomatis, dan detail teknis model
def render_guide_tab(clf: RipenessClassifier) -> None:
    """Tampilkan tab Panduan Mutu: kriteria 5 kelas, aturan cek otomatis, dan detail model."""
    st.markdown('<div class="sg-panel-title">Kriteria 5 Tingkat Kematangan TBS</div>', unsafe_allow_html=True)
    st.markdown(render_quality_guide_table(), unsafe_allow_html=True)
    st.markdown('<div class="sg-panel-title">Batas Cek Otomatis</div>', unsafe_allow_html=True)
    st.markdown(render_guide_thresholds_grid(), unsafe_allow_html=True)

    with st.expander("Detail Teknis Model", expanded=False):
        st.markdown(render_pipeline_strip(), unsafe_allow_html=True)
        bench_df = pd.DataFrame(
            [
                {"Model": "Baseline CNN", "Test Acc": "61,42%", "Macro F1": "0,5920", "Ukuran / Latensi": "96 MiB", "Status": "Baseline"},
                {"Model": "MobileNetV2 Fine-Tuning", "Test Acc": "85,38%", "Macro F1": "0,8629", "Ukuran / Latensi": "21 MiB · 142 ms CPU", "Status": "Opsi Edge"},
                {"Model": "ViT-Base (PyTorch FP32)", "Test Acc": "92,34%", "Macro F1": "0,9298", "Ukuran / Latensi": "327 MiB · 250 ms CPU", "Status": "Master"},
                {"Model": "ViT-Base (ONNX INT8)", "Test Acc": "92,48%", "Macro F1": "0,9325", "Ukuran / Latensi": "83 MiB · 47 ms CPU", "Status": "Aktif"},
            ]
        )
        st.dataframe(bench_df, width="stretch", hide_index=True)
        st.caption(
            f"Runtime aktif: {clf.device_label} (muat {f'{clf.load_sec:.2f}'.replace('.', ',')} detik). "
            "Diujikan pada 718 citra uji resmi; McNemar p = 5,29e-08; unggul di 7/7 gangguan lapangan dengan 0 salah meleset ≥ 3 tingkat."
        )


# Sidebar: slider batas cek manual (80%) dan ketajaman foto (250)
def _render_sidebar(clf: RipenessClassifier) -> tuple[float, float]:
    with st.sidebar:
        st.markdown('<div class="sg-panel-title">Pengaturan</div>', unsafe_allow_html=True)
        conf_pct = st.slider(
            "Batas Cek Manual (%)",
            min_value=50,
            max_value=95,
            value=int(DEFAULT_CONF_THRESHOLD * 100),
            step=5,
            help="Hasil dengan tingkat keyakinan di bawah nilai ini diarahkan ke verifikasi manual.",
        )
        st.caption("Dikalibrasi di data validasi (95,99% akurasi otomatis pada 92,05% data); verifikasi uji: 94,92% pada 93,18% data.")

        blur_thresh = st.slider(
            "Batas Ketajaman Foto",
            min_value=100,
            max_value=1000,
            value=int(DEFAULT_BLUR_THRESHOLD),
            step=50,
            help="Semakin tinggi nilainya, semakin ketat pemeriksaan foto buram.",
        )
        st.divider()
        st.markdown('<div class="sg-panel-title">Status Sistem</div>', unsafe_allow_html=True)
        st.markdown(render_sidebar_status(clf.load_sec), unsafe_allow_html=True)
    return conf_pct / 100.0, float(blur_thresh)


# 2. Alur utama UI: muat model, sidebar pengaturan, dan 3 tab aplikasi
def main() -> None:
    """Titik masuk utama aplikasi Streamlit SawitGrade QC."""
    st.set_page_config(
        page_title="SawitGrade QC — Kematangan TBS",
        layout="wide",
        initial_sidebar_state="collapsed",
    )
    st.markdown(_clean_html(CUSTOM_CSS), unsafe_allow_html=True)

    try:
        clf = get_classifier()
    except (FileNotFoundError, ValueError, RuntimeError) as exc:
        st.error(f"Sistem gagal dimuat: {exc}")
        st.stop()

    conf_thresh, blur_thresh = _render_sidebar(clf)
    st.markdown(render_topbar(), unsafe_allow_html=True)

    tab_single, tab_batch, tab_guide = st.tabs(["Sortasi Tunggal", "Sortasi Batch", "Panduan Mutu"])
    with tab_single:
        render_single_tab(clf, conf_thresh=conf_thresh, blur_thresh=blur_thresh)
    with tab_batch:
        render_batch_tab(clf, conf_thresh=conf_thresh, blur_thresh=blur_thresh)
    with tab_guide:
        render_guide_tab(clf)


if __name__ == "__main__":
    main()