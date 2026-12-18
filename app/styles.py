from __future__ import annotations

from html import escape
from typing import Any

from app.inference import CLASS_METADATA, CLASSES

CUSTOM_CSS = """
<style>
@import url('https://fonts.googleapis.com/css2?family=IBM+Plex+Mono:wght@400;500&family=IBM+Plex+Sans:wght@400;500;600;700&display=swap');

:root {
    --ground: #F6F7F5;
    --surface: #FFFFFF;
    --raised: #F2F4F0;
    --border: #E4E6E1;
    --rule: #ECEEE9;
    --control: #CFD4CC;
    --ink: #141714;
    --muted: #525852;
    --accent: #1B5E3A;
    --pos-bg: #E6F4EC; --pos-ink: #114228; --pos-bd: #B8DFC8;
    --warn-bg: #FFFBEB; --warn-ink: #854D0E; --warn-bd: #FDE68A;
    --neg-bg: #FEF2F2; --neg-ink: #991B1B; --neg-bd: #FECACA;
}

html, body, [class*="css"], .stApp {
    font-family: "IBM Plex Sans", -apple-system, BlinkMacSystemFont, "Segoe UI", sans-serif;
    color: var(--ink);
    background-color: var(--ground);
}

#MainMenu, footer, [data-testid="stToolbar"] { visibility: hidden; height: 0; }
header[data-testid="stHeader"] { background: transparent; height: 0.5rem; }

.block-container {
    max-width: 1120px;
    padding-top: 1rem !important;
    padding-bottom: 2rem !important;
    padding-left: 1.75rem !important;
    padding-right: 1.75rem !important;
}

section[data-testid="stSidebar"] {
    background-color: var(--surface) !important;
    border-right: 1px solid var(--border);
}
section[data-testid="stSidebar"] .block-container {
    padding-top: 1.25rem !important;
    padding-left: 1.1rem !important;
    padding-right: 1.1rem !important;
}

.stTabs [data-baseweb="tab-list"] {
    gap: 1.5rem;
    border-bottom: 1px solid var(--border);
    margin-bottom: 1.1rem;
}
.stTabs [data-baseweb="tab"] {
    height: 2.4rem;
    padding: 0 0.15rem;
    font-size: 0.9rem;
    font-weight: 500;
    color: var(--muted);
    background: transparent !important;
}
.stTabs [aria-selected="true"] {
    color: var(--ink) !important;
    font-weight: 600 !important;
    border-bottom: 2px solid var(--ink) !important;
}
.stTabs [data-baseweb="tab-highlight"] { background-color: var(--ink) !important; }

.stButton > button {
    border-radius: 6px;
    border: 1px solid var(--control);
    background: var(--surface);
    color: var(--ink);
    font-size: 0.82rem;
    font-weight: 500;
    min-height: 2.1rem;
    padding: 0.25rem 0.6rem;
    box-shadow: none !important;
    transition: background-color 120ms ease, border-color 120ms ease;
}
.stButton > button:hover {
    background: var(--raised);
    border-color: #9CA39A;
    color: var(--ink);
}
.stButton > button[kind="primary"] {
    background: var(--ink) !important;
    border-color: var(--ink) !important;
    color: #FFFFFF !important;
}
.stButton > button[kind="primary"]:hover { background: #272B27 !important; }

[data-testid="stFileUploader"] section {
    background: var(--surface);
    border: 1px dashed var(--control);
    border-radius: 8px;
    padding: 0.7rem 0.9rem;
}
[data-testid="stImage"] img {
    max-height: 300px;
    object-fit: contain;
    border-radius: 6px;
    border: 1px solid var(--border);
    background: var(--surface);
}

.sg-topbar {
    display: flex;
    align-items: center;
    justify-content: space-between;
    gap: 1rem;
    padding: 0 0 0.8rem 0;
    margin-bottom: 0.35rem;
    border-bottom: 1px solid var(--border);
}
.sg-brand {
    display: flex;
    align-items: center;
    gap: 0.7rem;
}
.sg-topbar h1.sg-title {
    font-size: 1.35rem !important;
    font-weight: 600 !important;
    letter-spacing: -0.015em !important;
    line-height: 1.2 !important;
    color: var(--ink) !important;
    margin: 0 !important;
    padding: 0 !important;
}
.sg-sub {
    font-size: 0.82rem;
    color: var(--muted);
    margin: 0.12rem 0 0 0 !important;
    line-height: 1.3;
}
.sg-mono {
    font-family: "IBM Plex Mono", ui-monospace, SFMono-Regular, monospace;
    font-variant-numeric: tabular-nums;
}

.sg-panel {
    background: var(--surface);
    border: 1px solid var(--border);
    border-radius: 8px;
    padding: 1.05rem 1.2rem;
    margin-bottom: 0.85rem;
}
.sg-panel-title {
    font-size: 0.78rem;
    font-weight: 600;
    color: var(--muted);
    margin: 0 0 0.55rem 0;
}

.sg-decision-row {
    display: flex;
    align-items: flex-start;
    justify-content: space-between;
    gap: 0.8rem;
    flex-wrap: wrap;
}
.sg-grade-name {
    font-size: 1.5rem;
    font-weight: 600;
    letter-spacing: -0.02em;
    line-height: 1.2;
    color: var(--ink);
    margin: 0;
}
.sg-grade-code {
    font-family: "IBM Plex Mono", monospace;
    font-size: 0.8rem;
    color: var(--muted);
    margin-top: 0.2rem;
}
.sg-impact {
    font-size: 0.86rem;
    color: var(--muted);
    margin: 0.55rem 0 0 0;
    line-height: 1.45;
}

.sg-pill {
    display: inline-block;
    padding: 0.22rem 0.62rem;
    border-radius: 4px;
    font-size: 0.78rem;
    font-weight: 600;
    border: 1px solid transparent;
    white-space: nowrap;
}
.sg-pill-positive { background: var(--pos-bg); color: var(--pos-ink); border-color: var(--pos-bd); }
.sg-pill-warning  { background: var(--warn-bg); color: var(--warn-ink); border-color: var(--warn-bd); }
.sg-pill-negative { background: var(--neg-bg); color: var(--neg-ink); border-color: var(--neg-bd); }

.sg-notice {
    margin-top: 0.75rem;
    padding: 0.65rem 0.8rem;
    border-radius: 6px;
    border: 1px solid var(--warn-bd);
    background: var(--warn-bg);
    color: var(--warn-ink);
    font-size: 0.83rem;
    line-height: 1.45;
}
.sg-notice strong { display: block; margin-bottom: 0.12rem; font-weight: 600; }

.sg-kpi-strip {
    display: grid;
    grid-template-columns: repeat(3, minmax(0, 1fr));
    border: 1px solid var(--border);
    border-radius: 8px;
    background: var(--surface);
    margin-bottom: 0.85rem;
    overflow: hidden;
}
.sg-kpi-strip-4 { grid-template-columns: repeat(4, minmax(0, 1fr)); }
.sg-kpi-cell {
    padding: 0.8rem 1rem;
    border-right: 1px solid var(--rule);
}
.sg-kpi-cell:last-child { border-right: none; }
.sg-kpi-label {
    font-size: 0.75rem;
    color: var(--muted);
    margin-bottom: 0.2rem;
}
.sg-kpi-val {
    font-size: 1.28rem;
    font-weight: 600;
    color: var(--ink);
    font-variant-numeric: tabular-nums;
    line-height: 1.2;
}
.sg-kpi-val .sg-unit {
    font-size: 0.76rem;
    font-weight: 400;
    color: var(--muted);
    margin-left: 0.15rem;
}
.sg-kpi-sub {
    font-size: 0.73rem;
    color: var(--muted);
    margin-top: 0.18rem;
    font-variant-numeric: tabular-nums;
}

.sg-bar-row {
    display: grid;
    grid-template-columns: 150px 1fr minmax(68px, auto);
    align-items: center;
    gap: 0.65rem;
    padding: 0.42rem 0;
    border-bottom: 1px solid var(--rule);
}
.sg-bar-row:last-child { border-bottom: none; }
.sg-bar-name {
    font-size: 0.83rem;
    color: var(--muted);
    white-space: nowrap;
    overflow: hidden;
    text-overflow: ellipsis;
}
.sg-bar-name.is-top { color: var(--ink); font-weight: 600; }
.sg-bar-track {
    height: 8px;
    background: var(--raised);
    border-radius: 3px;
    overflow: hidden;
}
.sg-bar-fill {
    height: 100%;
    background: #C7CDC4;
    border-radius: 3px;
}
.sg-bar-fill.is-top { background: var(--accent); }
.sg-bar-fill.is-top-warning { background: #B45309; }
.sg-bar-fill.is-top-negative { background: #B91C1C; }
.sg-bar-num {
    text-align: right;
    font-family: "IBM Plex Mono", monospace;
    font-size: 0.8rem;
    color: var(--muted);
    font-variant-numeric: tabular-nums;
    white-space: nowrap;
}
.sg-bar-num.is-top { color: var(--ink); font-weight: 600; }

.sg-kv-row {
    display: flex;
    justify-content: space-between;
    align-items: center;
    padding: 0.38rem 0;
    border-bottom: 1px solid var(--rule);
    font-size: 0.82rem;
}
.sg-kv-row:last-child { border-bottom: none; }
.sg-kv-k { color: var(--muted); }
.sg-kv-v {
    font-family: "IBM Plex Mono", monospace;
    font-variant-numeric: tabular-nums;
    color: var(--ink);
    font-weight: 500;
}

.sg-pipe {
    display: grid;
    grid-template-columns: repeat(5, minmax(0, 1fr));
    gap: 0.6rem;
    margin: 0.65rem 0 0.25rem 0;
}
.sg-pipe-step {
    background: var(--ground);
    border: 1px solid var(--border);
    border-radius: 6px;
    padding: 0.75rem 0.8rem;
}
.sg-pipe-num {
    font-family: "IBM Plex Mono", monospace;
    font-size: 0.72rem;
    color: var(--accent);
    font-weight: 600;
}
.sg-pipe-title {
    font-size: 0.85rem;
    font-weight: 600;
    color: var(--ink);
    margin: 0.18rem 0 0.22rem 0;
}
.sg-pipe-desc {
    font-size: 0.76rem;
    color: var(--muted);
    line-height: 1.4;
}

@media (max-width: 900px) {
    .sg-kpi-strip, .sg-kpi-strip-4, .sg-pipe { grid-template-columns: repeat(2, minmax(0, 1fr)); }
}
</style>
"""

LOGO_SVG = """
<svg width="28" height="28" viewBox="0 0 32 32" fill="none" xmlns="http://www.w3.org/2000/svg" aria-label="SawitGrade QC">
  <rect x="1" y="1" width="30" height="30" rx="6" fill="#E6F4EC" stroke="#B8DFC8" stroke-width="1.2"/>
  <path d="M16 6.5C11.8 9.2 9.5 13.3 9.5 17.5C9.5 21.4 12.4 24.5 16 24.5C19.6 24.5 22.5 21.4 22.5 17.5C22.5 13.3 20.2 9.2 16 6.5Z" stroke="#1B5E3A" stroke-width="1.75"/>
  <circle cx="16" cy="14.2" r="1.5" fill="#1B5E3A"/>
  <circle cx="13.2" cy="17.8" r="1.5" fill="#1B5E3A"/>
  <circle cx="18.8" cy="17.8" r="1.5" fill="#1B5E3A"/>
  <circle cx="16" cy="20.8" r="1.5" fill="#1B5E3A"/>
</svg>
"""


def _fmt_num(value: float, decimals: int = 1) -> str:
    """Format number using Indonesian thousands/decimal separators (1.234,5)."""
    formatted = f"{value:,.{decimals}f}"
    return formatted.replace(",", "_").replace(".", ",").replace("_", ".")


def _clean_html(markup: str) -> str:
    """Strip leading indentation per line so Streamlit's Markdown parser never treats HTML as code blocks."""
    return "\n".join(line.lstrip() for line in markup.strip().splitlines())


def render_topbar(device_label: str) -> str:
    return _clean_html(
        f"""
        <div class="sg-topbar">
          <div class="sg-brand">
            {LOGO_SVG}
            <div>
              <h1 class="sg-title">SawitGrade QC</h1>
              <p class="sg-sub">Klasifikasi Kematangan TBS Kelapa Sawit · {escape(device_label)}</p>
            </div>
          </div>
        </div>
        """
    )


def render_decision_panel(result: dict[str, Any], source_name: str) -> str:
    tone = result["tone"]
    if result["needs_manual_review"]:
        decision_badge = '<span class="sg-pill sg-pill-warning">Review Manual Grader</span>'
    else:
        decision_badge = f'<span class="sg-pill sg-pill-{tone}">{escape(result["action"])}</span>'

    notice_html = ""
    if result["needs_manual_review"]:
        reasons = " ".join(escape(r) for r in result["review_reasons"])
        notice_html = f"""
        <div class="sg-notice">
          <strong>Perlu verifikasi manual petugas grading</strong>
          {reasons} Rekomendasi indikatif model: {escape(result["action"])}.
        </div>
        """

    return _clean_html(
        f"""
        <div class="sg-panel">
          <div class="sg-panel-title">Hasil Klasifikasi · <span class="sg-mono">{escape(source_name)}</span></div>
          <div class="sg-decision-row">
            <div>
              <div class="sg-grade-name">{escape(result["label_id"])}</div>
              <div class="sg-grade-code">{escape(result["class_name"])}</div>
            </div>
            <div>{decision_badge}</div>
          </div>
          <p class="sg-impact">{escape(result["impact"])}</p>
          {notice_html}
        </div>
        """
    )


def render_kpi_strip(result: dict[str, Any]) -> str:
    q = result["quality"]
    conf_pct = _fmt_num(result["confidence"] * 100.0, 1)
    lat_txt = _fmt_num(result["latency_ms"], 1)
    thresh_txt = f"Ambang otomatis {result['conf_threshold'] * 100:.0f}%"
    q_val = "Buram" if q.is_blurry else q.status
    q_sub = f"{q.width} × {q.height} px"

    return _clean_html(
        f"""
        <div class="sg-kpi-strip">
          <div class="sg-kpi-cell">
            <div class="sg-kpi-label">Confidence</div>
            <div class="sg-kpi-val">{conf_pct}<span class="sg-unit">%</span></div>
            <div class="sg-kpi-sub">{thresh_txt}</div>
          </div>
          <div class="sg-kpi-cell">
            <div class="sg-kpi-label">Kualitas Foto</div>
            <div class="sg-kpi-val">{escape(q_val)}</div>
            <div class="sg-kpi-sub">{q_sub}</div>
          </div>
          <div class="sg-kpi-cell">
            <div class="sg-kpi-label">Waktu Proses</div>
            <div class="sg-kpi-val">{lat_txt}<span class="sg-unit">ms</span></div>
            <div class="sg-kpi-sub">Target &lt; 1.000 ms</div>
          </div>
        </div>
        """
    )


def render_probability_bars(result: dict[str, Any]) -> str:
    """Single clean ordinal bar list (0 Mentah -> 4 Busuk) combining stage order and probabilities."""
    rows = []
    for cls in CLASSES:
        prob = result["probabilities"][cls]
        is_top = cls == result["class_name"]
        top_cls = " is-top" if is_top else ""
        tone = CLASS_METADATA[cls]["tone"]
        fill_cls = f" is-top is-top-{tone}" if is_top else ""
        pct = prob * 100.0
        width = max(pct, 0.8 if pct > 0 else 0.0)
        lbl = f"{CLASS_METADATA[cls]['index']} · {CLASS_METADATA[cls]['label_id']}"
        rows.append(
            f"""
            <div class="sg-bar-row">
              <div class="sg-bar-name{top_cls}">{escape(lbl)}</div>
              <div class="sg-bar-track"><div class="sg-bar-fill{fill_cls}" style="width:{width:.1f}%"></div></div>
              <div class="sg-bar-num{top_cls}">{_fmt_num(pct, 1)}%</div>
            </div>
            """
        )
    return _clean_html(
        f"""
        <div class="sg-panel">
          <div class="sg-panel-title">Probabilitas 5 Tingkat Kematangan (0 Mentah → 4 Busuk)</div>
          {"".join(rows)}
        </div>
        """
    )


def render_quality_details(result: dict[str, Any]) -> str:
    """Compact key-value quality table rendered inside an optional expander."""
    q = result["quality"]
    warn_html = ""
    if q.warnings:
        warn_items = "".join(f"<li>{escape(w)}</li>" for w in q.warnings)
        warn_html = f'<ul style="margin:0.5rem 0 0 1.1rem;padding:0;font-size:0.8rem;color:#854D0E;">{warn_items}</ul>'
    return _clean_html(
        f"""
        <div>
          <div class="sg-kv-row"><span class="sg-kv-k">Dimensi Asli</span><span class="sg-kv-v">{q.width} × {q.height} px</span></div>
          <div class="sg-kv-row"><span class="sg-kv-k">Ketajaman (Laplacian Var)</span><span class="sg-kv-v">{_fmt_num(q.sharpness, 1)}</span></div>
          <div class="sg-kv-row"><span class="sg-kv-k">Rerata Kecerahan</span><span class="sg-kv-v">{_fmt_num(q.brightness, 1)} / 255</span></div>
          <div class="sg-kv-row"><span class="sg-kv-k">Kontras (Std Piksel)</span><span class="sg-kv-v">{_fmt_num(q.contrast, 1)}</span></div>
          {warn_html}
        </div>
        """
    )


def render_batch_kpi_strip(summary: dict[str, Any]) -> str:
    return _clean_html(
        f"""
        <div class="sg-kpi-strip sg-kpi-strip-4">
          <div class="sg-kpi-cell">
            <div class="sg-kpi-label">Total Tandan</div>
            <div class="sg-kpi-val">{summary["total"]}<span class="sg-unit">TBS</span></div>
            <div class="sg-kpi-sub">Rerata {_fmt_num(summary["avg_latency_ms"], 1)} ms/tandan</div>
          </div>
          <div class="sg-kpi-cell">
            <div class="sg-kpi-label">Matang Optimal</div>
            <div class="sg-kpi-val">{_fmt_num(summary["optimal_pct"], 1)}<span class="sg-unit">%</span></div>
            <div class="sg-kpi-sub">{summary["optimal_count"]} dari {summary["total"]} tandan</div>
          </div>
          <div class="sg-kpi-cell">
            <div class="sg-kpi-label">Ditolak (Mentah + Busuk)</div>
            <div class="sg-kpi-val">{_fmt_num(summary["rejected_pct"], 1)}<span class="sg-unit">%</span></div>
            <div class="sg-kpi-sub">{summary["rejected_count"]} tandan perlu dipisah</div>
          </div>
          <div class="sg-kpi-cell">
            <div class="sg-kpi-label">Review Manual</div>
            <div class="sg-kpi-val">{summary["review_count"]}<span class="sg-unit">tandan</span></div>
            <div class="sg-kpi-sub">{_fmt_num(summary["review_pct"], 1)}% lot · {summary["blur_count"]} buram</div>
          </div>
        </div>
        """
    )
