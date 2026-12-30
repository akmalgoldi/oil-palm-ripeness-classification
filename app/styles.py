from __future__ import annotations

from html import escape
from typing import Any

from app.inference import CLASS_METADATA, CLASSES

CUSTOM_CSS = """
<style>
@import url('https://fonts.googleapis.com/css2?family=IBM+Plex+Sans:wght@400;500;600;700&display=swap');

:root {
    --ground: #E8EFE6;
    --surface: #F5F8F4;
    --raised: #DCE6DA;
    --border: #C9D6C6;
    --rule: #D9E3D6;
    --control: #B5C5B2;
    --ink: #162119;
    --muted: #4A5A4E;
    --accent: #1F5A3B;
    --accent-soft: #D4EBDC;
    --accent-bd: #9DCBB0;
    --pos-bg: #D4EBDC; --pos-ink: #124027; --pos-bd: #9DCBB0;
    --warn-bg: #FFF8E6; --warn-ink: #854D0E; --warn-bd: #F3D999;
    --neg-bg: #FEF2F2; --neg-ink: #991B1B; --neg-bd: #F5C2C2;
    --radius-card: 10px;
    --radius-sm: 7px;
}

html, body, [class*="css"], .stApp {
    font-family: "IBM Plex Sans", -apple-system, BlinkMacSystemFont, "Segoe UI", sans-serif;
    color: var(--ink);
    background-color: var(--ground);
    -webkit-font-smoothing: antialiased;
}

#MainMenu, footer, [data-testid="stDecoration"], [data-testid="stStatusWidget"], [data-testid="stAppDeployButton"] {
    visibility: hidden;
    height: 0;
    display: none !important;
}
header[data-testid="stHeader"] {
    background: transparent;
}
[data-testid="stToolbarActions"] {
    display: none !important;
}

.block-container {
    max-width: 1180px;
    padding-top: 0.85rem !important;
    padding-bottom: 2.25rem !important;
    padding-left: 1.5rem !important;
    padding-right: 1.5rem !important;
}

/* Sidebar */
section[data-testid="stSidebar"] {
    background-color: var(--surface) !important;
    border-right: 1px solid var(--border);
}
section[data-testid="stSidebar"] .block-container {
    padding-top: 1.25rem !important;
    padding-left: 1.1rem !important;
    padding-right: 1.1rem !important;
}

/* Top navigation tabs */
.stTabs [data-baseweb="tab-list"] {
    gap: 1.65rem;
    border-bottom: 1px solid var(--border);
    margin-bottom: 1.25rem;
    overflow-x: auto;
    scrollbar-width: none;
}
.stTabs [data-baseweb="tab-list"]::-webkit-scrollbar { display: none; }
.stTabs [data-baseweb="tab"] {
    height: 2.5rem;
    padding: 0 0.1rem;
    font-size: 0.92rem;
    font-weight: 500;
    color: var(--muted);
    background: transparent !important;
    white-space: nowrap;
}
.stTabs [aria-selected="true"] {
    color: var(--ink) !important;
    font-weight: 600 !important;
}
.stTabs [data-baseweb="tab-highlight"] {
    background-color: var(--accent) !important;
    height: 2px !important;
}

/* Buttons */
.stButton > button {
    border-radius: var(--radius-sm);
    border: 1px solid var(--control);
    background: var(--surface);
    color: var(--ink);
    font-size: 0.85rem;
    font-weight: 500;
    min-height: 2.35rem;
    padding: 0.35rem 0.85rem;
    box-shadow: none !important;
    transition: background-color 140ms ease, border-color 140ms ease;
}
.stButton > button:hover {
    background: var(--raised);
    border-color: #8CA188;
    color: var(--ink);
}
.stButton > button[kind="primary"] {
    background: var(--ink) !important;
    border-color: var(--ink) !important;
    color: #F5F8F4 !important;
}
.stButton > button[kind="primary"]:hover {
    background: #233328 !important;
}

/* File uploader */
[data-testid="stFileUploader"] section {
    background: var(--surface);
    border: 1px dashed var(--control);
    border-radius: var(--radius-sm);
    padding: 0.65rem 0.85rem;
}
[data-testid="stFileUploader"] section:hover {
    border-color: var(--accent);
}

/* Expander */
[data-testid="stExpander"] {
    background: var(--surface);
    border: 1px solid var(--border) !important;
    border-radius: var(--radius-card) !important;
    overflow: hidden;
}
[data-testid="stExpander"] summary {
    font-size: 0.85rem;
    font-weight: 500;
    color: var(--ink);
}

/* Top bar */
.sg-topbar {
    display: flex;
    align-items: center;
    justify-content: space-between;
    gap: 1rem;
    padding: 0 0 0.9rem 0;
    margin-bottom: 0.35rem;
    flex-wrap: wrap;
}
.sg-brand {
    display: flex;
    align-items: center;
    gap: 0.78rem;
}
.sg-topbar h1.sg-title {
    font-size: 1.42rem !important;
    font-weight: 600 !important;
    letter-spacing: -0.02em !important;
    line-height: 1.18 !important;
    color: var(--ink) !important;
    margin: 0 !important;
    padding: 0 !important;
}
.sg-sub {
    font-size: 0.84rem;
    color: var(--muted);
    margin: 0.14rem 0 0 0 !important;
    line-height: 1.3;
}
.sg-ready-pill {
    display: inline-flex;
    align-items: center;
    gap: 0.45rem;
    padding: 0.32rem 0.72rem;
    border-radius: 999px;
    background: var(--pos-bg);
    border: 1px solid var(--pos-bd);
    color: var(--pos-ink);
    font-size: 0.78rem;
    font-weight: 600;
    white-space: nowrap;
}
.sg-ready-dot {
    width: 7px;
    height: 7px;
    border-radius: 50%;
    background: var(--accent);
}

/* Panels & section titles */
.sg-panel {
    background: var(--surface);
    border: 1px solid var(--border);
    border-radius: var(--radius-card);
    padding: 1.1rem 1.25rem;
    margin-bottom: 0.85rem;
}
.sg-panel-title {
    font-size: 0.8rem;
    font-weight: 600;
    color: var(--muted);
    margin: 0 0 0.55rem 0;
}
.sg-section-head {
    display: flex;
    align-items: baseline;
    justify-content: space-between;
    gap: 0.75rem;
    margin: 1.35rem 0 0.65rem 0;
    padding-top: 1.1rem;
    border-top: 1px solid var(--border);
    flex-wrap: wrap;
}
.sg-section-title {
    font-size: 0.96rem;
    font-weight: 600;
    color: var(--ink);
    margin: 0;
}
.sg-section-note {
    font-size: 0.8rem;
    color: var(--muted);
    margin: 0;
}

/* Zone 1 active photo frame */
.sg-stage {
    background: var(--surface);
    border: 1px solid var(--border);
    border-radius: var(--radius-card);
    overflow: hidden;
    margin-bottom: 0.8rem;
}
.sg-stage-media {
    background: var(--raised);
    display: flex;
    align-items: center;
    justify-content: center;
    padding: 0.65rem;
    min-height: 240px;
}
.sg-stage-media img {
    display: block;
    width: 100%;
    max-height: 295px;
    object-fit: contain;
    border-radius: 6px;
}
.sg-stage-bar {
    display: flex;
    align-items: center;
    justify-content: space-between;
    gap: 0.5rem;
    padding: 0.6rem 0.9rem;
    border-top: 1px solid var(--rule);
    background: var(--surface);
    font-size: 0.8rem;
    color: var(--muted);
    font-variant-numeric: tabular-nums;
}
.sg-stage-code {
    font-weight: 600;
    color: var(--ink);
}

/* Decision card */
.sg-decision-row {
    display: flex;
    align-items: flex-start;
    justify-content: space-between;
    gap: 0.6rem 0.8rem;
    flex-wrap: wrap;
}
.sg-grade-name {
    font-size: 1.65rem;
    font-weight: 600;
    letter-spacing: -0.025em;
    line-height: 1.18;
    color: var(--ink);
    margin: 0;
}
.sg-impact {
    font-size: 0.88rem;
    color: var(--muted);
    margin: 0.65rem 0 0 0;
    line-height: 1.48;
}
.sg-pill {
    display: inline-block;
    padding: 0.28rem 0.68rem;
    border-radius: 6px;
    font-size: 0.8rem;
    font-weight: 600;
    border: 1px solid transparent;
    white-space: nowrap;
}
.sg-pill-positive { background: var(--pos-bg); color: var(--pos-ink); border-color: var(--pos-bd); }
.sg-pill-warning  { background: var(--warn-bg); color: var(--warn-ink); border-color: var(--warn-bd); }
.sg-pill-negative { background: var(--neg-bg); color: var(--neg-ink); border-color: var(--neg-bd); }

.sg-notice {
    margin-top: 0.8rem;
    padding: 0.7rem 0.88rem;
    border-radius: var(--radius-sm);
    border: 1px solid var(--warn-bd);
    background: var(--warn-bg);
    color: var(--warn-ink);
    font-size: 0.84rem;
    line-height: 1.45;
}
.sg-notice strong { display: block; margin-bottom: 0.14rem; font-weight: 600; }

/* Divided KPI strip */
.sg-kpi-strip {
    display: grid;
    grid-template-columns: repeat(3, minmax(0, 1fr));
    border: 1px solid var(--border);
    border-radius: var(--radius-card);
    background: var(--surface);
    margin-bottom: 0.85rem;
    overflow: hidden;
}
.sg-kpi-strip-4 { grid-template-columns: repeat(4, minmax(0, 1fr)); }
.sg-kpi-cell {
    padding: 0.85rem 1.05rem;
    border-right: 1px solid var(--rule);
}
.sg-kpi-cell:last-child { border-right: none; }
.sg-kpi-label {
    font-size: 0.76rem;
    color: var(--muted);
    margin-bottom: 0.22rem;
}
.sg-kpi-val {
    font-size: 1.32rem;
    font-weight: 600;
    color: var(--ink);
    font-variant-numeric: tabular-nums;
    line-height: 1.2;
}
.sg-kpi-val .sg-unit {
    font-size: 0.78rem;
    font-weight: 400;
    color: var(--muted);
    margin-left: 0.14rem;
}
.sg-kpi-sub {
    font-size: 0.74rem;
    color: var(--muted);
    margin-top: 0.2rem;
    font-variant-numeric: tabular-nums;
}

/* Probability & composition bars */
.sg-bar-row {
    display: grid;
    grid-template-columns: 148px minmax(0, 1fr) minmax(68px, auto);
    align-items: center;
    gap: 0.7rem;
    padding: 0.44rem 0;
    border-bottom: 1px solid var(--rule);
}
.sg-bar-row:last-child { border-bottom: none; }
.sg-bar-name {
    font-size: 0.85rem;
    color: var(--muted);
    white-space: nowrap;
    overflow: hidden;
    text-overflow: ellipsis;
}
.sg-bar-name.is-top { color: var(--ink); font-weight: 600; }
.sg-bar-track {
    height: 8px;
    background: var(--raised);
    border-radius: 4px;
    overflow: hidden;
}
.sg-bar-fill {
    height: 100%;
    background: #B4C3B1;
    border-radius: 4px;
    transition: width 220ms ease;
}
.sg-bar-fill.is-top { background: var(--accent); }
.sg-bar-fill.is-top-warning { background: #B45309; }
.sg-bar-fill.is-top-negative { background: #B91C1C; }
.sg-bar-num {
    text-align: right;
    font-size: 0.83rem;
    color: var(--muted);
    font-variant-numeric: tabular-nums;
    white-space: nowrap;
}
.sg-bar-num.is-top { color: var(--ink); font-weight: 600; }

/* Key-value rows */
.sg-kv-row {
    display: flex;
    justify-content: space-between;
    align-items: center;
    gap: 0.75rem;
    padding: 0.44rem 0;
    border-bottom: 1px solid var(--rule);
    font-size: 0.84rem;
}
.sg-kv-row:last-child { border-bottom: none; }
.sg-kv-k { color: var(--muted); }
.sg-kv-v {
    font-variant-numeric: tabular-nums;
    color: var(--ink);
    font-weight: 500;
}

/* Responsive clickable 12-photo gallery grid (targets Streamlit's stVerticalBlock directly) */
.st-key-sg_gallery_grid {
    display: grid !important;
    grid-template-columns: repeat(6, minmax(0, 1fr)) !important;
    gap: 0.7rem !important;
    width: 100% !important;
}
.st-key-sg_gallery_grid > * {
    min-width: 0 !important;
    width: 100% !important;
}
[class*="st-key-gal_card_"] {
    position: relative !important;
    display: flex !important;
    flex-direction: column !important;
    gap: 0 !important;
    min-width: 0 !important;
    width: 100% !important;
    background: var(--surface);
    border: 1.5px solid var(--border);
    border-radius: var(--radius-sm);
    overflow: hidden;
    transition: border-color 140ms ease, background-color 140ms ease;
}
[class*="st-key-gal_card_"]:hover {
    border-color: var(--accent);
}
[class*="st-key-gal_card_"]:has(button:focus-visible) {
    outline: 2px solid var(--accent);
    outline-offset: 2px;
}
[class*="st-key-gal_card_"]:has(.sg-gal-img-wrap.is-active) {
    border-color: var(--accent);
    background: var(--accent-soft);
}
/* Keep intermediate wrappers static and reset Streamlit's -1rem markdown offset */
[class*="st-key-gal_card_"] [data-testid="stElementContainer"],
[class*="st-key-gal_card_"] [data-testid="stMarkdown"],
[class*="st-key-gal_card_"] [data-testid="stMarkdownContainer"],
[class*="st-key-gal_card_"] .stButton,
[class*="st-key-gal_card_"] .stButton > div,
[class*="st-key-gal_card_"] [data-testid="stLayoutWrapper"] {
    position: static !important;
    margin: 0 !important;
    padding: 0 !important;
    width: 100% !important;
    flex: 0 0 auto !important;
}
[class*="st-key-gal_card_"] [data-testid="stMarkdownContainer"] {
    display: block !important;
    line-height: 0 !important;
    margin-bottom: 0 !important;
}
[class*="st-key-gal_card_"] .stButton > button {
    position: static !important;
    display: flex !important;
    align-items: center !important;
    justify-content: center !important;
    width: 100% !important;
    min-height: 2.25rem !important;
    height: 2.25rem !important;
    padding: 0 0.5rem !important;
    border: none !important;
    border-top: 1px solid var(--rule) !important;
    border-radius: 0 !important;
    background: transparent !important;
    color: var(--muted) !important;
    font-size: 0.8rem !important;
    font-weight: 500 !important;
    line-height: 1.2 !important;
    font-variant-numeric: tabular-nums !important;
    box-shadow: none !important;
    cursor: pointer !important;
}
[class*="st-key-gal_card_"] .stButton > button p {
    margin: 0 !important;
    line-height: 1.2 !important;
}
[class*="st-key-gal_card_"] .stButton > button:hover {
    background: transparent !important;
    color: var(--ink) !important;
}
[class*="st-key-gal_card_"]:has(.sg-gal-img-wrap.is-active) .stButton > button {
    color: var(--pos-ink) !important;
    font-weight: 600 !important;
}
[class*="st-key-gal_card_"] .stButton > button::after {
    content: "";
    position: absolute;
    inset: 0;
    z-index: 4;
}
.sg-gal-img-wrap {
    position: relative;
    z-index: 1;
    aspect-ratio: 1 / 1;
    width: 100%;
    overflow: hidden;
    background: var(--raised);
    line-height: 0;
}
.sg-gal-img-wrap img {
    width: 100%;
    height: 100%;
    object-fit: cover;
    display: block;
    transition: transform 180ms ease;
}
[class*="st-key-gal_card_"]:hover .sg-gal-img-wrap img {
    transform: scale(1.04);
}
.sg-gal-active-dot {
    position: absolute;
    top: 7px;
    right: 7px;
    width: 10px;
    height: 10px;
    border-radius: 50%;
    background: var(--accent);
    border: 2px solid #F5F8F4;
}

/* Guide cards & table (Tab 3: Panduan Mutu) */
.sg-guide-grid {
    display: grid;
    grid-template-columns: repeat(3, minmax(0, 1fr));
    gap: 0.75rem;
    margin-bottom: 1rem;
}
.sg-guide-card {
    background: var(--surface);
    border: 1px solid var(--border);
    border-radius: var(--radius-card);
    padding: 0.95rem 1.05rem;
}
.sg-guide-card-title {
    font-size: 0.88rem;
    font-weight: 600;
    color: var(--ink);
    margin: 0 0 0.28rem 0;
}
.sg-guide-card-desc {
    font-size: 0.82rem;
    color: var(--muted);
    line-height: 1.45;
    margin: 0;
}
.sg-table-wrap {
    overflow-x: auto;
    background: var(--surface);
    border: 1px solid var(--border);
    border-radius: var(--radius-card);
    margin-bottom: 1rem;
}
.sg-table {
    width: 100%;
    border-collapse: collapse;
    font-size: 0.85rem;
    line-height: 1.45;
}
.sg-table th {
    text-align: left;
    font-size: 0.76rem;
    font-weight: 600;
    color: var(--muted);
    padding: 0.7rem 0.95rem;
    border-bottom: 1px solid var(--border);
    white-space: nowrap;
}
.sg-table td {
    padding: 0.72rem 0.95rem;
    border-bottom: 1px solid var(--rule);
    vertical-align: top;
    color: var(--ink);
}
.sg-table tr:last-child td { border-bottom: none; }
.sg-table .sg-td-muted { color: var(--muted); }

/* Technical pipeline (inside collapsed expander only) */
.sg-pipe {
    display: grid;
    grid-template-columns: repeat(5, minmax(0, 1fr));
    gap: 0.6rem;
    margin: 0.5rem 0 0.85rem 0;
}
.sg-pipe-step {
    background: var(--ground);
    border: 1px solid var(--border);
    border-radius: var(--radius-sm);
    padding: 0.72rem 0.8rem;
}
.sg-pipe-num {
    font-size: 0.72rem;
    color: var(--accent);
    font-weight: 600;
    font-variant-numeric: tabular-nums;
}
.sg-pipe-title {
    font-size: 0.84rem;
    font-weight: 600;
    color: var(--ink);
    margin: 0.16rem 0 0.2rem 0;
}
.sg-pipe-desc {
    font-size: 0.76rem;
    color: var(--muted);
    line-height: 1.4;
}

/* Tablet breakpoint (<= 1024px) */
@media (max-width: 1024px) {
    header[data-testid="stHeader"] {
        background: var(--ground) !important;
        border-bottom: 1px solid var(--border);
        height: 2.75rem !important;
    }
    .block-container {
        padding-top: 3.35rem !important;
    }
    .st-key-sg_gallery_grid {
        grid-template-columns: repeat(4, minmax(0, 1fr)) !important;
    }
    .sg-kpi-strip-4 {
        grid-template-columns: repeat(2, minmax(0, 1fr));
    }
    .sg-kpi-strip-4 .sg-kpi-cell:nth-child(2) { border-right: none; }
    .sg-kpi-strip-4 .sg-kpi-cell:nth-child(-n+2) { border-bottom: 1px solid var(--rule); }
    .sg-pipe {
        grid-template-columns: repeat(2, minmax(0, 1fr));
    }
    .sg-guide-grid {
        grid-template-columns: 1fr;
    }
}

/* Mobile breakpoint (<= 640px) */
@media (max-width: 640px) {
    .block-container {
        padding-top: 3.35rem !important;
        padding-left: 0.9rem !important;
        padding-right: 0.9rem !important;
    }
    .sg-topbar h1.sg-title {
        font-size: 1.24rem !important;
    }
    .sg-grade-name {
        font-size: 1.38rem;
    }
    .sg-stage-media {
        min-height: 220px;
        padding: 0.5rem;
    }
    .sg-stage-media img {
        max-height: 260px;
    }
    .st-key-sg_gallery_grid {
        grid-template-columns: repeat(3, minmax(0, 1fr)) !important;
        gap: 0.5rem !important;
    }
    .sg-kpi-strip {
        grid-template-columns: repeat(2, minmax(0, 1fr));
    }
    .sg-kpi-strip .sg-kpi-cell:nth-child(2) { border-right: none; }
    .sg-kpi-strip .sg-kpi-cell:nth-child(-n+2) { border-bottom: 1px solid var(--rule); }
    .sg-kpi-strip:not(.sg-kpi-strip-4) .sg-kpi-cell:last-child {
        grid-column: 1 / -1;
        border-right: none;
    }
    .sg-bar-row {
        grid-template-columns: 120px minmax(0, 1fr) minmax(56px, auto);
        gap: 0.5rem;
    }
    .sg-pipe {
        grid-template-columns: 1fr;
    }
    .sg-panel {
        padding: 0.9rem 1rem;
    }
    .sg-section-head {
        margin-top: 1rem;
        padding-top: 0.9rem;
    }
}
</style>
"""

LOGO_SVG = """
<svg width="32" height="32" viewBox="0 0 32 32" fill="none" xmlns="http://www.w3.org/2000/svg" aria-label="SawitGrade QC">
<rect x="1" y="1" width="30" height="30" rx="7" fill="#D4EBDC" stroke="#9DCBB0" stroke-width="1.2"/>
<path d="M16 6.2C11.6 9.1 9.2 13.4 9.2 17.6C9.2 21.6 12.2 24.8 16 24.8C19.8 24.8 22.8 21.6 22.8 17.6C22.8 13.4 20.4 9.1 16 6.2Z" stroke="#1F5A3B" stroke-width="1.75"/>
<circle cx="16" cy="14" r="1.6" fill="#1F5A3B"/>
<circle cx="13.1" cy="17.8" r="1.6" fill="#1F5A3B"/>
<circle cx="18.9" cy="17.8" r="1.6" fill="#1F5A3B"/>
<circle cx="16" cy="21" r="1.6" fill="#1F5A3B"/>
</svg>
"""


def _fmt_num(value: float, decimals: int = 1) -> str:
    """Format number using Indonesian thousands/decimal separators (1.234,5)."""
    formatted = f"{value:,.{decimals}f}"
    return formatted.replace(",", "_").replace(".", ",").replace("_", ".")


def _clean_html(markup: str) -> str:
    """Strip leading indentation per line so Streamlit's Markdown parser never treats HTML as code blocks."""
    return "\n".join(line.lstrip() for line in markup.strip().splitlines())


def render_topbar() -> str:
    return _clean_html(
        f"""
        <div class="sg-topbar">
          <div class="sg-brand">
            {LOGO_SVG}
            <div>
              <h1 class="sg-title">SawitGrade QC</h1>
              <p class="sg-sub">Klasifikasi Kematangan TBS Kelapa Sawit</p>
            </div>
          </div>
          <div class="sg-ready-pill"><span class="sg-ready-dot"></span>Model Aktif</div>
        </div>
        """
    )


def render_stage_image(data_uri: str, label: str, width: int, height: int) -> str:
    return _clean_html(
        f"""
        <div class="sg-stage">
          <div class="sg-stage-media">
            <img src="{data_uri}" alt="Foto TBS {escape(label)}"/>
          </div>
          <div class="sg-stage-bar">
            <span class="sg-stage-code">{escape(label)}</span>
            <span>{width} × {height} px</span>
          </div>
        </div>
        """
    )


def render_gallery_card(data_uri: str, code: str, is_active: bool) -> str:
    active_cls = " is-active" if is_active else ""
    dot_html = '<span class="sg-gal-active-dot" aria-hidden="true"></span>' if is_active else ""
    return _clean_html(
        f"""
        <div class="sg-gal-img-wrap{active_cls}">
          <img src="{data_uri}" alt="Contoh foto {escape(code)}"/>
          {dot_html}
        </div>
        """
    )


def render_decision_panel(result: dict[str, Any], source_name: str) -> str:
    tone = result["tone"]
    if result["needs_manual_review"]:
        decision_badge = '<span class="sg-pill sg-pill-warning">Verifikasi Manual</span>'
    else:
        decision_badge = f'<span class="sg-pill sg-pill-{tone}">{escape(result["action"])}</span>'

    notice_html = ""
    if result["needs_manual_review"]:
        reasons = " ".join(escape(r) for r in result["review_reasons"])
        notice_html = f"""
        <div class="sg-notice">
          <strong>Perlu cek manual</strong>
          {reasons} Rekomendasi sementara: {escape(result["action"])}.
        </div>
        """

    return _clean_html(
        f"""
        <div class="sg-panel">
          <div class="sg-panel-title">Hasil · {escape(source_name)}</div>
          <div class="sg-decision-row">
            <div class="sg-grade-name">{escape(result["label_id"])}</div>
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
    lat_sub = "Di bawah 1 detik" if result["latency_ms"] < 1000.0 else "Di atas 1 detik"
    thresh_txt = f"Batas otomatis {result['conf_threshold'] * 100:.0f}%"
    q_val = "Buram" if q.is_blurry else q.status
    q_sub = "Perlu foto ulang" if q.is_blurry else ("Siap dinilai" if not q.warnings else "Perlu diperhatikan")

    return _clean_html(
        f"""
        <div class="sg-kpi-strip">
          <div class="sg-kpi-cell">
            <div class="sg-kpi-label">Tingkat Keyakinan</div>
            <div class="sg-kpi-val">{conf_pct}<span class="sg-unit">%</span></div>
            <div class="sg-kpi-sub">{thresh_txt}</div>
          </div>
          <div class="sg-kpi-cell">
            <div class="sg-kpi-label">Kualitas Foto</div>
            <div class="sg-kpi-val">{escape(q_val)}</div>
            <div class="sg-kpi-sub">{escape(q_sub)}</div>
          </div>
          <div class="sg-kpi-cell">
            <div class="sg-kpi-label">Waktu Proses</div>
            <div class="sg-kpi-val">{lat_txt}<span class="sg-unit">ms</span></div>
            <div class="sg-kpi-sub">{lat_sub}</div>
          </div>
        </div>
        """
    )


def render_probability_bars(result: dict[str, Any]) -> str:
    rows = []
    for cls in CLASSES:
        prob = result["probabilities"][cls]
        is_top = cls == result["class_name"]
        top_cls = " is-top" if is_top else ""
        tone = CLASS_METADATA[cls]["tone"]
        fill_cls = f" is-top is-top-{tone}" if is_top else ""
        pct = prob * 100.0
        width = max(pct, 0.8 if pct > 0 else 0.0)
        lbl = CLASS_METADATA[cls]["label_id"]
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
          <div class="sg-panel-title">Skor per Kelas</div>
          {"".join(rows)}
        </div>
        """
    )


def render_quality_details(result: dict[str, Any]) -> str:
    q = result["quality"]
    sharp_lbl = "Kurang (buram)" if q.is_blurry else "Tajam"
    bright_lbl = "Terlalu gelap" if q.is_dark else ("Terlalu silau" if q.is_overexposed else "Cukup")
    contrast_lbl = "Rendah" if q.is_low_contrast else "Baik"
    res_lbl = f"{q.width} × {q.height} px" + (" (kecil)" if q.is_low_res else "")

    warn_html = ""
    if q.warnings:
        warn_items = "".join(f"<li>{escape(w)}</li>" for w in q.warnings)
        warn_html = f'<ul style="margin:0.55rem 0 0 1.1rem;padding:0;font-size:0.82rem;color:#854D0E;">{warn_items}</ul>'

    return _clean_html(
        f"""
        <div>
          <div class="sg-kv-row"><span class="sg-kv-k">Ketajaman Foto</span><span class="sg-kv-v">{escape(sharp_lbl)} ({_fmt_num(q.sharpness, 0)})</span></div>
          <div class="sg-kv-row"><span class="sg-kv-k">Pencahayaan</span><span class="sg-kv-v">{escape(bright_lbl)} ({_fmt_num(q.brightness, 0)}/255)</span></div>
          <div class="sg-kv-row"><span class="sg-kv-k">Kontras Warna</span><span class="sg-kv-v">{escape(contrast_lbl)}</span></div>
          <div class="sg-kv-row"><span class="sg-kv-k">Ukuran Foto</span><span class="sg-kv-v">{escape(res_lbl)}</span></div>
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
            <div class="sg-kpi-label">Ditolak (Mentah &amp; Busuk)</div>
            <div class="sg-kpi-val">{_fmt_num(summary["rejected_pct"], 1)}<span class="sg-unit">%</span></div>
            <div class="sg-kpi-sub">{summary["rejected_count"]} tandan perlu dipisah</div>
          </div>
          <div class="sg-kpi-cell">
            <div class="sg-kpi-label">Perlu Cek Manual</div>
            <div class="sg-kpi-val">{summary["review_count"]}<span class="sg-unit">tandan</span></div>
            <div class="sg-kpi-sub">{_fmt_num(summary["review_pct"], 1)}% lot · {summary["blur_count"]} buram</div>
          </div>
        </div>
        """
    )


def render_quality_guide_table() -> str:
    rows = []
    for cls in CLASSES:
        meta = CLASS_METADATA[cls]
        tone = meta["tone"]
        rows.append(
            f"""
            <tr>
              <td style="white-space:nowrap;font-weight:600;">{escape(meta["label_id"])} <span style="font-weight:400;color:var(--muted);">({escape(meta["label_en"])})</span></td>
              <td class="sg-td-muted">{escape(meta["visual"])}</td>
              <td class="sg-td-muted">{escape(meta["impact"])}</td>
              <td style="white-space:nowrap;"><span class="sg-pill sg-pill-{tone}">{escape(meta["action"])}</span></td>
            </tr>
            """
        )
    return _clean_html(
        f"""
        <div class="sg-table-wrap">
          <table class="sg-table">
            <thead>
              <tr>
                <th>Tingkat Kematangan</th>
                <th>Ciri Visual Utama</th>
                <th>Dampak Mutu Pengolahan</th>
                <th>Tindakan Sortasi</th>
              </tr>
            </thead>
            <tbody>
              {"".join(rows)}
            </tbody>
          </table>
        </div>
        """
    )


def render_batch_empty_state(sample_count: int) -> str:
    return _clean_html(
        f"""
        <div class="sg-panel">
          <div class="sg-panel-title">Belum Ada Foto</div>
          <p style="font-size:0.86rem;color:#4A5A4E;margin:0;">
            Unggah beberapa foto TBS atau klik <strong>Pakai {sample_count} Foto Uji</strong> untuk melihat ringkasan dan mengunduh rekap CSV.
          </p>
        </div>
        """
    )


def render_batch_composition_panel(summary: dict[str, Any]) -> str:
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
              <div class="sg-bar-name{top_cls}">{escape(lbl)}</div>
              <div class="sg-bar-track"><div class="sg-bar-fill{fill_cls}" style="width:{pct:.1f}%"></div></div>
              <div class="sg-bar-num{top_cls}">{cnt} ({pct:.0f}%)</div>
            </div>
            """
        )
    return _clean_html(
        f"""
        <div class="sg-panel">
          <div class="sg-panel-title">Komposisi Kematangan ({summary["total"]} TBS)</div>
          {"".join(dist_rows)}
        </div>
        """
    )


def render_guide_thresholds_grid() -> str:
    return _clean_html(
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
    )


def render_pipeline_strip() -> str:
    return _clean_html(
        """
        <div class="sg-pipe">
          <div class="sg-pipe-step">
            <div class="sg-pipe-num">01 · INPUT</div>
            <div class="sg-pipe-title">Validasi &amp; RGB</div>
            <div class="sg-pipe-desc">Cek file foto valid, perbaiki orientasi EXIF, lalu ubah ke format RGB.</div>
          </div>
          <div class="sg-pipe-step">
            <div class="sg-pipe-num">02 · KUALITAS</div>
            <div class="sg-pipe-title">Cek Kualitas Foto</div>
            <div class="sg-pipe-desc">Ukur ketajaman (Laplacian), kecerahan, dan kontras pada skala 256×256.</div>
          </div>
          <div class="sg-pipe-step">
            <div class="sg-pipe-num">03 · PERSIAPAN</div>
            <div class="sg-pipe-title">Penyesuaian Foto</div>
            <div class="sg-pipe-desc">Ubah ukuran ke 224×224 dan normalisasi nilai piksel ke [-1, 1].</div>
          </div>
          <div class="sg-pipe-step">
            <div class="sg-pipe-num">04 · MODEL</div>
            <div class="sg-pipe-title">ViT-Base ONNX INT8</div>
            <div class="sg-pipe-desc">Bobot 83 MiB (4× lebih ringkas), rata-rata proses 47,3 ms di CPU.</div>
          </div>
          <div class="sg-pipe-step">
            <div class="sg-pipe-num">05 · PENGAMAN</div>
            <div class="sg-pipe-title">Aturan Keputusan</div>
            <div class="sg-pipe-desc">Tentukan aksi sortasi dan tanda verifikasi manual bila keyakinan &lt; 80% atau buram.</div>
          </div>
        </div>
        """
    )


def render_sidebar_status(load_sec: float) -> str:
    return _clean_html(
        f"""
        <div class="sg-kv-row"><span class="sg-kv-k">Status</span><span class="sg-kv-v">Aktif</span></div>
        <div class="sg-kv-row"><span class="sg-kv-k">Waktu Muat</span><span class="sg-kv-v">{_fmt_num(load_sec, 2)} detik</span></div>
        <div class="sg-kv-row"><span class="sg-kv-k">Jumlah Kelas</span><span class="sg-kv-v">5 Tingkat Mutu</span></div>
        """
    )
