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
    render_gallery_card,
    render_kpi_strip,
    render_probability_bars,
    render_quality_details,
    render_quality_guide_table,
    render_stage_image,
    render_topbar,
)

SAMPLE_DIR = Path(__file__).resolve().parent / "sample_images"
SAMPLES_META = SAMPLE_DIR / "samples.json"


@st.cache_resource(show_spinner="Menyiapkan sistem sortasi...")
def get_classifier() -> RipenessClassifier:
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
    st.session_state["single_uploader_ver"] = st.session_state.get("single_uploader_ver", 0) + 1


def render_single_tab(clf: RipenessClassifier, conf_thresh: float, blur_thresh: float) -> None:
    samples = load_demo_samples()

    if "active_sample" not in st.session_state:
        st.session_state["active_sample"] = samples[0] if samples else None
    if "single_uploader_ver" not in st.session_state:
        st.session_state["single_uploader_ver"] = 0

    col_left, col_right = st.columns([5, 6], gap="large")

    with col_left:
        uploader_key = f"single_uploader_{st.session_state['single_uploader_ver']}"
        uploaded_bytes = None
        uploaded_name = None
        existing_upload = st.session_state.get(uploader_key)
        if existing_upload is not None:
            uploaded_bytes = existing_upload.getvalue()
            uploaded_name = existing_upload.name

        image = None
        source_label = ""
        if uploaded_bytes is not None:
            try:
                image = load_rgb_image(uploaded_bytes)
                source_label = uploaded_name or "Foto Unggahan"
            except InvalidImageError as exc:
                st.error(str(exc))
        elif st.session_state.get("active_sample"):
            item = st.session_state["active_sample"]
            try:
                image = load_rgb_image(SAMPLE_DIR / item["file"])
                source_label = item.get("code", item["orig_filename"])
            except InvalidImageError as exc:
                st.error(str(exc))

        simulate_blur = st.session_state.get("simulate_blur_toggle", False)
        if image is not None:
            display_img = (
                image.filter(ImageFilter.GaussianBlur(radius=2.0)) if simulate_blur else image
            )
            display_label = f"{source_label} · simulasi buram" if simulate_blur else source_label
            stage_uri = _image_to_data_uri(display_img, max_side=640, quality=88)
            st.markdown(
                render_stage_image(stage_uri, display_label, display_img.width, display_img.height),
                unsafe_allow_html=True,
            )
        else:
            display_img = None
            display_label = source_label
            st.info("Pilih salah satu foto di galeri bawah atau unggah foto TBS baru.")

        uploaded = st.file_uploader(
            "Unggah foto TBS baru (.jpg, .png, .webp)",
            type=["jpg", "jpeg", "png", "webp", "bmp"],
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

    # Zone 2: Full-width responsive 12-photo clickable gallery
    if samples:
        st.markdown(
            _clean_html(
                f"""
                <div class="sg-section-head">
                  <div class="sg-section-title">Pilih Contoh Foto TBS</div>
                  <div class="sg-section-note">{len(samples)} tandan uji — klik foto untuk langsung menilai</div>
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
                    thumb_uri = thumbs.get(item["file"], "")
                    st.markdown(
                        render_gallery_card(thumb_uri, code, is_active=(code == active_code)),
                        unsafe_allow_html=True,
                    )
                    st.button(
                        code,
                        key=f"btn_gal_{code}",
                        width="stretch",
                        on_click=_select_gallery_sample,
                        args=(item,),
                    )


def render_batch_tab(clf: RipenessClassifier, conf_thresh: float, blur_thresh: float) -> None:
    samples = load_demo_samples()
    if "batch_uploader_ver" not in st.session_state:
        st.session_state["batch_uploader_ver"] = 0

    top_l, top_r = st.columns([8, 4], gap="medium")
    with top_l:
        uploads = st.file_uploader(
            "Unggah beberapa foto TBS sekaligus untuk rekap satu lot pengiriman",
            type=["jpg", "jpeg", "png", "webp", "bmp"],
            accept_multiple_files=True,
            key=f"batch_uploader_{st.session_state['batch_uploader_ver']}",
        )
    with top_r:
        st.markdown('<div class="sg-panel-title" style="margin-bottom:0.95rem;">Simulasi Cepat</div>', unsafe_allow_html=True)
        use_demo_lot = st.button(
            f"Muat Contoh Lot ({len(samples)} TBS)",
            type="primary",
            width="stretch",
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
        inputs = [(s.get("code", s["orig_filename"]), SAMPLE_DIR / s["file"]) for s in samples]

    if not inputs:
        st.markdown(
            _clean_html(
                """
                <div class="sg-panel">
                  <div class="sg-panel-title">Belum Ada Lot yang Diproses</div>
                  <p style="font-size:0.86rem;color:#525852;margin:0;">
                    Unggah beberapa foto TBS sekaligus atau klik <strong>Muat Contoh Lot</strong> untuk melihat ringkasan mutu dan mengunduh rekap CSV.
                  </p>
                </div>
                """
            ),
            unsafe_allow_html=True,
        )
        return

    cache_items = tuple(
        (name, hashlib.sha256(payload).hexdigest() if isinstance(payload, (bytes, bytearray)) else str(payload))
        for name, payload in inputs
    )
    batch_key = (cache_items, round(conf_thresh, 4), round(blur_thresh, 2))
    cached = st.session_state.get("batch_cache")
    if cached and cached["key"] == batch_key:
        records, errors = cached["records"], cached["errors"]
    else:
        records, errors = [], []
        for name, payload in inputs:
            try:
                res = clf.predict(payload, conf_threshold=conf_thresh, blur_threshold=blur_thresh)
                res["filename"] = name
                records.append(res)
            except InvalidImageError as exc:
                errors.append((name, str(exc)))
        st.session_state["batch_cache"] = {"key": batch_key, "records": records, "errors": errors}

    if errors:
        err_lines = "; ".join(f"{name}: {msg}" for name, msg in errors)
        st.warning(f"{len(errors)} file dilewati karena tidak valid — {err_lines}")

    if not records:
        return

    summary = summarize_batch(records)
    st.markdown(render_batch_kpi_strip(summary), unsafe_allow_html=True)

    dist_rows = []
    max_cnt = max(summary["counts"].values())
    for cls in CLASSES:
        cnt = summary["counts"][cls]
        pct = summary["shares"][cls]
        is_top = cnt == max_cnt and cnt > 0
        top_cls = " is-top" if is_top else ""
        tone = CLASS_METADATA[cls]["tone"]
        fill_cls = f" is-top is-top-{tone}" if is_top else ""
        lbl = CLASS_METADATA[cls]["label_id"]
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
                "Kode / File": r["filename"],
                "Kematangan": r["label_id"],
                "Keyakinan (%)": round(r["confidence"] * 100.0, 1),
                "Keputusan": "Verifikasi Manual" if r["needs_manual_review"] else r["action"],
                "Kualitas Foto": r["quality"].status,
                "Waktu (ms)": r["latency_ms"],
            }
            for r in records
        ]
    )
    df_height = min(500, 38 + 35 * len(table_df))
    st.dataframe(
        table_df,
        width="stretch",
        hide_index=True,
        height=df_height,
        column_config={
            "Keyakinan (%)": st.column_config.NumberColumn("Keyakinan (%)", format="%.1f"),
            "Waktu (ms)": st.column_config.NumberColumn("Waktu (ms)", format="%.1f"),
        },
    )

    st.download_button(
        label="Unduh Rekap Lot (.csv)",
        data=table_df.to_csv(index=False).encode("utf-8"),
        file_name="sawitgrade_lot_report.csv",
        mime="text/csv",
    )


def render_guide_tab(clf: RipenessClassifier) -> None:
    st.markdown('<div class="sg-panel-title">Standar 5 Tingkat Kematangan TBS</div>', unsafe_allow_html=True)
    st.markdown(render_quality_guide_table(), unsafe_allow_html=True)

    st.markdown('<div class="sg-panel-title">Aturan Pengaman Sortasi Otomatis</div>', unsafe_allow_html=True)
    st.markdown(
        _clean_html(
            """
            <div class="sg-guide-grid">
              <div class="sg-guide-card">
                <div class="sg-guide-card-title">Batas Keyakinan 80%</div>
                <p class="sg-guide-card-desc">Tandan dengan tingkat keyakinan di bawah batas otomatis diteruskan ke antrean verifikasi manual petugas grading.</p>
              </div>
              <div class="sg-guide-card">
                <div class="sg-guide-card-title">Deteksi Foto Buram</div>
                <p class="sg-guide-card-desc">Foto yang kabur akibat kamera goyang langsung ditandai agar diambil ulang sebelum masuk keputusan sortasi.</p>
              </div>
              <div class="sg-guide-card">
                <div class="sg-guide-card-title">Cahaya &amp; Ukuran Foto</div>
                <p class="sg-guide-card-desc">Foto terlalu gelap, silau, atau beresolusi terlalu kecil memberi peringatan otomatis pada detail kualitas foto.</p>
              </div>
            </div>
            """
        ),
        unsafe_allow_html=True,
    )

    with st.expander("Detail Teknis Model", expanded=False):
        st.markdown(
            _clean_html(
                """
                <div class="sg-pipe">
                  <div class="sg-pipe-step">
                    <div class="sg-pipe-num">01 · INPUT</div>
                    <div class="sg-pipe-title">Validasi &amp; RGB</div>
                    <div class="sg-pipe-desc">Cek file valid, koreksi EXIF, konversi ke RGB 3 kanal.</div>
                  </div>
                  <div class="sg-pipe-step">
                    <div class="sg-pipe-num">02 · KUALITAS</div>
                    <div class="sg-pipe-title">Laplacian Check</div>
                    <div class="sg-pipe-desc">Ukur ketajaman, kecerahan, dan kontras skala 256×256.</div>
                  </div>
                  <div class="sg-pipe-step">
                    <div class="sg-pipe-num">03 · PREPROCESS</div>
                    <div class="sg-pipe-title">ViT Processor</div>
                    <div class="sg-pipe-desc">Resize bilinear 224×224, normalisasi piksel ke [-1, 1].</div>
                  </div>
                  <div class="sg-pipe-step">
                    <div class="sg-pipe-num">04 · MODEL</div>
                    <div class="sg-pipe-title">ViT-Base ONNX INT8</div>
                    <div class="sg-pipe-desc">83 MiB (kompresi 4×), latensi CPU rerata 47,3 ms.</div>
                  </div>
                  <div class="sg-pipe-step">
                    <div class="sg-pipe-num">05 · GUARD</div>
                    <div class="sg-pipe-title">Aturan Keputusan</div>
                    <div class="sg-pipe-desc">Rekomendasi OER/FFA + flag verifikasi manual (&lt;80% / buram).</div>
                  </div>
                </div>
                """
            ),
            unsafe_allow_html=True,
        )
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
            f"Runtime aktif: {clf.device_label} (muat {f'{clf.load_sec:.2f}'.replace('.', ',')} dtk). "
            "Evaluasi 718 citra uji resmi; McNemar p = 5,29e-08; unggul di 7/7 skenario gangguan lapangan dengan 0 kesalahan off-by-3+."
        )


def main() -> None:
    st.set_page_config(
        page_title="SawitGrade QC — Sortasi Mutu TBS",
        layout="wide",
        initial_sidebar_state="collapsed",
    )
    st.markdown(_clean_html(CUSTOM_CSS), unsafe_allow_html=True)

    try:
        clf = get_classifier()
    except (FileNotFoundError, ValueError, RuntimeError) as exc:
        st.error(f"Sistem gagal dimuat: {exc}")
        st.stop()

    with st.sidebar:
        st.markdown('<div class="sg-panel-title">Pengaturan Sortasi</div>', unsafe_allow_html=True)
        conf_pct = st.slider(
            "Batas Verifikasi Manual (%)",
            min_value=50,
            max_value=95,
            value=int(DEFAULT_CONF_THRESHOLD * 100),
            step=5,
            help="Hasil dengan tingkat keyakinan di bawah nilai ini diarahkan ke verifikasi manual.",
        )
        st.caption("Batas 80% menjaga ketepatan keputusan otomatis sebesar 94,92% pada 93,18% sampel uji.")

        blur_thresh = st.slider(
            "Batas Ketajaman Foto",
            min_value=100,
            max_value=1000,
            value=int(DEFAULT_BLUR_THRESHOLD),
            step=50,
            help="Semakin tinggi nilainya, semakin ketat pemeriksaan foto buram.",
        )
        st.divider()
        st.markdown('<div class="sg-panel-title">Status Aplikasi</div>', unsafe_allow_html=True)
        st.markdown(
            _clean_html(
                f"""
                <div class="sg-kv-row"><span class="sg-kv-k">Kondisi</span><span class="sg-kv-v">Siap Digunakan</span></div>
                <div class="sg-kv-row"><span class="sg-kv-k">Waktu Muat</span><span class="sg-kv-v">{f'{clf.load_sec:.2f}'.replace('.', ',')} detik</span></div>
                <div class="sg-kv-row"><span class="sg-kv-k">Jumlah Kelas</span><span class="sg-kv-v">5 Tingkat Mutu</span></div>
                """
            ),
            unsafe_allow_html=True,
        )

    st.markdown(render_topbar(), unsafe_allow_html=True)

    tab_single, tab_batch, tab_guide = st.tabs(["Sortasi Tunggal", "Sortasi Batch", "Panduan Mutu"])
    with tab_single:
        render_single_tab(clf, conf_thresh=conf_pct / 100.0, blur_thresh=float(blur_thresh))
    with tab_batch:
        render_batch_tab(clf, conf_thresh=conf_pct / 100.0, blur_thresh=float(blur_thresh))
    with tab_guide:
        render_guide_tab(clf)


if __name__ == "__main__":
    main()
