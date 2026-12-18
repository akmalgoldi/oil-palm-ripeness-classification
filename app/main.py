from __future__ import annotations

import json
from pathlib import Path
import sys

import pandas as pd
from PIL import ImageFilter
import streamlit as st

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from app.inference import (
    CLASS_METADATA,
    CLASSES,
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
    render_batch_kpi_strip,
    render_decision_panel,
    render_kpi_strip,
    render_probability_bars,
    render_quality_details,
    render_topbar,
)

SAMPLE_DIR = Path(__file__).resolve().parent / "sample_images"
SAMPLES_META = SAMPLE_DIR / "samples.json"


@st.cache_resource(show_spinner="Menyiapkan model ViT-Base ONNX INT8...")
def get_classifier() -> RipenessClassifier:
    return RipenessClassifier()


def load_demo_samples() -> list[dict]:
    if not SAMPLES_META.exists():
        return []
    return json.loads(SAMPLES_META.read_text(encoding="utf-8"))


def render_single_tab(clf: RipenessClassifier, conf_thresh: float, blur_thresh: float) -> None:
    samples = load_demo_samples()
    quick_samples = [s for s in samples if s["role"] in {"quick", "borderline"}]

    if "active_sample" not in st.session_state:
        default = next((s for s in quick_samples if s["true_class"] == "2FullyRipe"), quick_samples[0] if quick_samples else None)
        st.session_state["active_sample"] = default
    if "single_uploader_ver" not in st.session_state:
        st.session_state["single_uploader_ver"] = 0

    col_left, col_right = st.columns([5, 6], gap="large")

    with col_left:
        st.markdown('<div class="sg-panel-title">Foto Tandan Buah Segar</div>', unsafe_allow_html=True)
        uploaded = st.file_uploader(
            "Unggah foto TBS (.jpg, .jpeg, .png, .webp)",
            type=["jpg", "jpeg", "png", "webp", "bmp"],
            label_visibility="collapsed",
            key=f"single_uploader_{st.session_state['single_uploader_ver']}",
        )

        if quick_samples:
            st.markdown('<div class="sg-panel-title" style="margin-top:0.75rem;">Sampel Cepat (Data Uji)</div>', unsafe_allow_html=True)
            grid_cols = st.columns(3, gap="small") + st.columns(3, gap="small")
            button_labels = {
                "0Immature": "0 · Mentah",
                "1PartiallyRipe": "1 · Matang Seb.",
                "2FullyRipe": "2 · Matang Opt.",
                "3OverRipe": "3 · Lewat Matang",
                "4Decayed": "4 · Busuk",
            }
            active_file = (st.session_state.get("active_sample") or {}).get("file") if uploaded is None else None
            for col, item in zip(grid_cols, quick_samples):
                lbl = "Uji Review (<80%)" if item["role"] == "borderline" else button_labels[item["true_class"]]
                btn_type = "primary" if item["file"] == active_file else "secondary"
                if col.button(lbl, key=f"sample_{item['file']}", type=btn_type, use_container_width=True):
                    st.session_state["active_sample"] = item
                    st.session_state["single_uploader_ver"] += 1
                    st.rerun()

        simulate_blur = st.toggle(
            "Simulasi kamera buram (uji deteksi blur)",
            value=False,
        )

        image = None
        source_name = ""

        if uploaded is not None:
            try:
                image = load_rgb_image(uploaded.getvalue())
                source_name = uploaded.name
            except InvalidImageError as exc:
                st.error(str(exc))
                return
        elif st.session_state.get("active_sample"):
            item = st.session_state["active_sample"]
            try:
                image = load_rgb_image(SAMPLE_DIR / item["file"])
                source_name = item["orig_filename"]
            except InvalidImageError as exc:
                st.error(str(exc))
                return

        if image is None:
            st.info("Unggah foto TBS atau pilih salah satu sampel di atas.")
            return

        if simulate_blur:
            image = image.filter(ImageFilter.GaussianBlur(radius=2.0))
            source_name = f"{source_name} (simulasi blur)"

        st.image(image, caption=f"{source_name} · {image.width} × {image.height} px", use_container_width=True)

    with col_right:
        result = clf.predict(image, conf_threshold=conf_thresh, blur_threshold=blur_thresh)
        st.markdown(render_decision_panel(result, source_name), unsafe_allow_html=True)
        st.markdown(render_kpi_strip(result), unsafe_allow_html=True)
        st.markdown(render_probability_bars(result), unsafe_allow_html=True)
        with st.expander("Detail kualitas citra", expanded=bool(result["quality"].warnings)):
            st.markdown(render_quality_details(result), unsafe_allow_html=True)


def render_batch_tab(clf: RipenessClassifier, conf_thresh: float, blur_thresh: float) -> None:
    samples = load_demo_samples()
    if "batch_uploader_ver" not in st.session_state:
        st.session_state["batch_uploader_ver"] = 0

    top_l, top_r = st.columns([8, 4], gap="medium")
    with top_l:
        uploads = st.file_uploader(
            "Unggah beberapa foto TBS sekaligus untuk sortasi lot / truk",
            type=["jpg", "jpeg", "png", "webp", "bmp"],
            accept_multiple_files=True,
            key=f"batch_uploader_{st.session_state['batch_uploader_ver']}",
        )
    with top_r:
        st.markdown('<div class="sg-panel-title">Simulasi Cepat Lot</div>', unsafe_allow_html=True)
        use_demo_lot = st.button(
            f"Muat Lot Demo ({len(samples)} TBS Uji)",
            type="primary",
            use_container_width=True,
            disabled=not samples,
        )
        if use_demo_lot:
            st.session_state["run_demo_lot"] = True
            if uploads:
                st.session_state["batch_uploader_ver"] += 1
                st.rerun()
        elif uploads:
            st.session_state["run_demo_lot"] = False

    inputs: list[tuple[str, bytes | Path]] = []
    if uploads:
        inputs = [(f.name, f.getvalue()) for f in uploads]
    elif st.session_state.get("run_demo_lot") and samples:
        inputs = [(s["orig_filename"], SAMPLE_DIR / s["file"]) for s in samples]

    if not inputs:
        st.markdown(
            _clean_html(
                """
                <div class="sg-panel">
                  <div class="sg-panel-title">Belum Ada Lot yang Diproses</div>
                  <p style="font-size:0.86rem;color:#525852;margin:0;">
                    Unggah beberapa foto TBS atau klik <strong>Muat Lot Demo</strong> untuk melihat rekap mutu lot dan unduh CSV.
                  </p>
                </div>
                """
            ),
            unsafe_allow_html=True,
        )
        return

    records = []
    errors = []
    for name, payload in inputs:
        try:
            res = clf.predict(payload, conf_threshold=conf_thresh, blur_threshold=blur_thresh)
            res["filename"] = name
            records.append(res)
        except InvalidImageError as exc:
            errors.append((name, str(exc)))

    if errors:
        err_lines = "; ".join(f"{name}: {msg}" for name, msg in errors)
        st.warning(f"{len(errors)} file dilewati karena tidak valid — {err_lines}")

    if not records:
        return

    summary = summarize_batch(records)
    st.markdown(render_batch_kpi_strip(summary), unsafe_allow_html=True)

    dist_rows = []
    for cls in CLASSES:
        cnt = summary["counts"][cls]
        pct = summary["shares"][cls]
        is_top = cnt == max(summary["counts"].values()) and cnt > 0
        top_cls = " is-top" if is_top else ""
        tone = CLASS_METADATA[cls]["tone"]
        fill_cls = f" is-top is-top-{tone}" if is_top else ""
        lbl = f"{CLASS_METADATA[cls]['index']} · {CLASS_METADATA[cls]['label_id']}"
        dist_rows.append(
            f"""
            <div class="sg-bar-row">
              <div class="sg-bar-name{top_cls}">{lbl}</div>
              <div class="sg-bar-track"><div class="sg-bar-fill{fill_cls}" style="width:{pct:.1f}%"></div></div>
              <div class="sg-bar-num{top_cls}">{cnt} ({pct:.0f}%)</div>
            </div>
            """
        )
    st.markdown(
        _clean_html(
            f'<div class="sg-panel"><div class="sg-panel-title">Komposisi Mutu Lot ({summary["total"]} Tandan)</div>{"".join(dist_rows)}</div>'
        ),
        unsafe_allow_html=True,
    )

    table_df = pd.DataFrame(
        [
            {
                "File": r["filename"],
                "Label": r["label_id"],
                "Confidence (%)": round(r["confidence"] * 100.0, 1),
                "Keputusan": "Review Manual" if r["needs_manual_review"] else r["action"],
                "Kualitas": r["quality"].status,
                "Waktu (ms)": r["latency_ms"],
            }
            for r in records
        ]
    )

    df_height = min(460, 38 + 35 * len(table_df))
    st.dataframe(table_df, use_container_width=True, hide_index=True, height=df_height)

    st.download_button(
        label="Unduh Rekap Sortasi Lot (.csv)",
        data=table_df.to_csv(index=False).encode("utf-8"),
        file_name="sawitgrade_lot_report.csv",
        mime="text/csv",
    )


def render_info_tab(clf: RipenessClassifier) -> None:
    st.markdown(
        _clean_html(
            """
            <div class="sg-panel">
              <div class="sg-panel-title">Alur Pemrosesan Citra</div>
              <div class="sg-pipe">
                <div class="sg-pipe-step">
                  <div class="sg-pipe-num">01 · INPUT</div>
                  <div class="sg-pipe-title">Validasi &amp; RGB</div>
                  <div class="sg-pipe-desc">Cek file valid, koreksi EXIF, dan konversi ke RGB 3 kanal.</div>
                </div>
                <div class="sg-pipe-step">
                  <div class="sg-pipe-num">02 · KUALITAS</div>
                  <div class="sg-pipe-title">Deteksi Blur</div>
                  <div class="sg-pipe-desc">Hitung Laplacian variance, kecerahan, dan kontras (256×256).</div>
                </div>
                <div class="sg-pipe-step">
                  <div class="sg-pipe-num">03 · PREPROCESS</div>
                  <div class="sg-pipe-title">ViT Processor</div>
                  <div class="sg-pipe-desc">Resize bilinear 224×224 dan normalisasi piksel ke [-1, 1].</div>
                </div>
                <div class="sg-pipe-step">
                  <div class="sg-pipe-num">04 · MODEL</div>
                  <div class="sg-pipe-title">ViT-Base ONNX INT8</div>
                  <div class="sg-pipe-desc">Bobot 83 MiB (kompresi 4×), inferensi ONNX Runtime ~47 ms CPU.</div>
                </div>
                <div class="sg-pipe-step">
                  <div class="sg-pipe-num">05 · GUARD</div>
                  <div class="sg-pipe-title">Keputusan PKS</div>
                  <div class="sg-pipe-desc">Aksi OER/FFA + flag Review Manual bila confidence &lt; 80% atau buram.</div>
                </div>
              </div>
            </div>
            """
        ),
        unsafe_allow_html=True,
    )

    st.markdown('<div class="sg-panel-title">Perbandingan Model (718 Citra Uji Resmi)</div>', unsafe_allow_html=True)
    bench_df = pd.DataFrame(
        [
            {"Model": "Baseline CNN", "Test Acc": "61,42%", "Macro F1": "0,5920", "Ukuran / Latensi": "96 MiB", "Status": "Baseline"},
            {"Model": "MobileNetV2 Fine-Tuning", "Test Acc": "85,38%", "Macro F1": "0,8629", "Ukuran / Latensi": "21 MiB · 142 ms CPU", "Status": "Fallback Edge"},
            {"Model": "ViT-Base (PyTorch FP32)", "Test Acc": "92,34%", "Macro F1": "0,9298", "Ukuran / Latensi": "327 MiB · 250 ms CPU", "Status": "Model Master"},
            {"Model": "ViT-Base (ONNX INT8)", "Test Acc": "92,48%", "Macro F1": "0,9325", "Ukuran / Latensi": "83 MiB · 47 ms CPU", "Status": "Aktif"},
        ]
    )
    st.dataframe(bench_df, use_container_width=True, hide_index=True)
    st.caption(
        f"Runtime aktif: {clf.device_label} (muat {f'{clf.load_sec:.2f}'.replace('.', ',')} dtk). "
        "Uji McNemar (n=718): p = 5,29e-08; ViT unggul di 7/7 skenario gangguan lapangan dengan 0 kesalahan ekstrem (off-by-3+)."
    )


def main() -> None:
    st.set_page_config(
        page_title="SawitGrade QC — Klasifikasi Kematangan TBS",
        layout="wide",
        initial_sidebar_state="collapsed",
    )
    st.markdown(_clean_html(CUSTOM_CSS), unsafe_allow_html=True)

    try:
        clf = get_classifier()
    except (FileNotFoundError, ValueError, RuntimeError) as exc:
        st.error(f"Gagal memuat model inferensi: {exc}")
        st.stop()

    with st.sidebar:
        st.markdown('<div class="sg-panel-title">Pengaturan Ambang</div>', unsafe_allow_html=True)
        conf_pct = st.slider(
            "Ambang Review Manual (%)",
            min_value=50,
            max_value=95,
            value=int(DEFAULT_CONF_THRESHOLD * 100),
            step=5,
            help="Prediksi di bawah ambang ini ditandai untuk verifikasi manual grader.",
        )
        st.caption("Ambang 80% menjaga akurasi auto-grading sebesar 95,54% pada 93,73% sampel uji.")

        blur_thresh = st.slider(
            "Ambang Ketajaman Blur",
            min_value=100,
            max_value=1000,
            value=int(DEFAULT_BLUR_THRESHOLD),
            step=50,
            help="Laplacian variance minimum pada skala 256×256. Di bawah nilai ini foto ditandai buram.",
        )

        st.divider()
        st.markdown('<div class="sg-panel-title">Info Model</div>', unsafe_allow_html=True)
        st.markdown(
            _clean_html(
                f"""
                <div class="sg-kv-row"><span class="sg-kv-k">Model</span><span class="sg-kv-v">ViT-Base ONNX INT8</span></div>
                <div class="sg-kv-row"><span class="sg-kv-k">Ukuran / Muat</span><span class="sg-kv-v">{clf.model_size_mib:.0f} MiB · {f'{clf.load_sec:.2f}'.replace('.', ',')} dtk</span></div>
                <div class="sg-kv-row"><span class="sg-kv-k">Test Acc (718)</span><span class="sg-kv-v">92,48% · F1 0,9325</span></div>
                """
            ),
            unsafe_allow_html=True,
        )

    st.markdown(render_topbar(clf.device_label), unsafe_allow_html=True)

    tab_single, tab_batch, tab_info = st.tabs(["Sortasi Tunggal", "Sortasi Batch (Lot)", "Info Sistem"])
    with tab_single:
        render_single_tab(clf, conf_thresh=conf_pct / 100.0, blur_thresh=float(blur_thresh))
    with tab_batch:
        render_batch_tab(clf, conf_thresh=conf_pct / 100.0, blur_thresh=float(blur_thresh))
    with tab_info:
        render_info_tab(clf)


if __name__ == "__main__":
    main()
