from pathlib import Path
import re
import subprocess
import tempfile
import markdown
from PIL import Image

ROOT = Path(__file__).resolve().parent.parent
OUT_DIR = ROOT / "reports" / "pdf"

REPORT_JOBS = [
    (ROOT / "reports" / "problem_statement" / "problem_statement.md", "00_problem_statement.pdf"),
    (ROOT / "reports" / "eda" / "eda_report.md", "01_eda_report.pdf"),
    (ROOT / "reports" / "experiments" / "exp1_baseline.md", "02_exp1_baseline.pdf"),
    (ROOT / "reports" / "experiments" / "exp2_augmentation.md", "03_exp2_augmentation.pdf"),
    (ROOT / "reports" / "experiments" / "exp3_dropout.md", "04_exp3_dropout.pdf"),
    (ROOT / "reports" / "experiments" / "exp4_batchnorm.md", "05_exp4_batchnorm.pdf"),
    (ROOT / "reports" / "experiments" / "exp5_lr_tuning.md", "06_exp5_lr_tuning.pdf"),
    (ROOT / "reports" / "experiments" / "exp6_transfer_learning.md", "07_exp6_transfer_learning.pdf"),
    (ROOT / "reports" / "experiments" / "exp7_vit.md", "08_exp7_vit.pdf"),
    (ROOT / "reports" / "evaluation" / "final_evaluation_report.md", "09_final_evaluation_report.pdf"),
    (ROOT / "reports" / "system" / "system_development_and_testing.md", "10_system_testing_report.pdf"),
]

BROWSER_CANDIDATES = [
    Path(r"C:\Program Files\Google\Chrome\Application\chrome.exe"),
    Path(r"C:\Program Files (x86)\Google\Chrome\Application\chrome.exe"),
    Path(r"C:\Program Files\Microsoft\Edge\Application\msedge.exe"),
    Path(r"C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe"),
]

CSS = """
@page {
    size: A4;
    margin: 16mm 15mm 16mm 15mm;
    @bottom-right {
        content: "Halaman " counter(page) " / " counter(pages);
        font-family: "Segoe UI", Arial, sans-serif;
        font-size: 8pt;
        color: #64748b;
    }
}
* {
    box-sizing: border-box;
}
body {
    font-family: "Segoe UI", -apple-system, BlinkMacSystemFont, Roboto, Arial, sans-serif;
    font-size: 10pt;
    line-height: 1.55;
    color: #1f2937;
    margin: 0;
    padding: 0;
}
h1 {
    font-size: 18pt;
    font-weight: 700;
    color: #0f172a;
    border-bottom: 2px solid #0f172a;
    padding-bottom: 6px;
    margin: 0 0 12px 0;
    break-after: avoid;
}
h2 {
    font-size: 13pt;
    font-weight: 700;
    color: #1e3a5f;
    margin: 18px 0 8px 0;
    padding-bottom: 3px;
    border-bottom: 1px solid #cbd5e1;
    break-after: avoid;
}
h3 {
    font-size: 10.8pt;
    font-weight: 700;
    color: #334155;
    margin: 13px 0 5px 0;
    break-after: avoid;
}
p {
    margin: 0 0 8px 0;
    text-align: left;
    orphans: 3;
    widows: 3;
}
ul, ol {
    margin: 4px 0 9px 0;
    padding-left: 20px;
}
li {
    margin-bottom: 4px;
    break-inside: avoid;
    orphans: 3;
    widows: 3;
}
hr {
    border: none;
    border-top: 1px solid #e2e8f0;
    margin: 14px 0;
}
code {
    font-family: Consolas, "Cascadia Mono", monospace;
    font-size: 8.8pt;
    background-color: #f1f5f9;
    color: #0f172a;
    padding: 1px 4px;
    border-radius: 3px;
}
pre {
    background-color: #f8fafc;
    border: 1px solid #e2e8f0;
    border-radius: 5px;
    padding: 9px 11px;
    overflow-x: auto;
    font-size: 8.5pt;
    line-height: 1.4;
    break-inside: avoid;
}
pre code {
    background: none;
    padding: 0;
}
table {
    width: 100%;
    border-collapse: collapse;
    margin: 10px 0 12px 0;
    font-size: 8.6pt;
    line-height: 1.38;
}
thead {
    display: table-header-group;
}
tr {
    break-inside: avoid;
}
th {
    background-color: #f1f5f9;
    color: #0f172a;
    font-weight: 700;
    border: 1px solid #cbd5e1;
    padding: 6px 7px;
    text-align: left;
}
td {
    border: 1px solid #cbd5e1;
    padding: 5px 7px;
    vertical-align: top;
}
tbody tr:nth-child(even) {
    background-color: #f8fafc;
}
figure.report-fig {
    margin: 12px 0 14px 0;
    padding: 6px 0;
    text-align: center;
    break-inside: avoid;
    page-break-inside: avoid;
}
figure.report-fig img {
    display: block;
    margin: 0 auto;
    max-width: 100%;
    max-height: 150mm;
    width: auto;
    height: auto;
    border: 1px solid #e2e8f0;
    border-radius: 4px;
}
figure.report-fig figcaption {
    margin-top: 6px;
    font-size: 8.8pt;
    color: #475569;
    font-style: italic;
}
img {
    max-width: 100%;
    max-height: 150mm;
    height: auto;
}
"""


COMPACT_PS_CSS = """
@page { margin: 12mm 13mm 13mm 13mm; }
body { font-size: 8.8pt; line-height: 1.42; }
h1 { font-size: 14.5pt; padding-bottom: 4px; margin: 0 0 8px 0; }
h2 { font-size: 11pt; margin: 10px 0 4px 0; padding-bottom: 2px; }
p { margin: 0 0 5px 0; }
ul, ol { margin: 2px 0 5px 0; padding-left: 18px; }
li { margin-bottom: 2px; }
table { margin: 5px 0 7px 0; font-size: 8.1pt; line-height: 1.3; }
th, td { padding: 3.5px 6px; }
"""


def find_browser() -> Path:
    for bp in BROWSER_CANDIDATES:
        if bp.exists():
            return bp
    raise FileNotFoundError("Chrome/Edge tidak ditemukan untuk konversi PDF.")


def stage_image(img_path: Path, tmp_dir: Path, max_w: int = 1600) -> Path:
    """Salin gambar ke JPEG berkualitas tinggi (90) di folder sementara agar ukuran PDF ramping dan tajam."""
    out_img = tmp_dir / f"{img_path.stem}.jpg"
    if not out_img.exists():
        with Image.open(img_path) as im:
            im = im.convert("RGB")
            if im.width > max_w:
                new_h = int(im.height * (max_w / im.width))
                im = im.resize((max_w, new_h), Image.Resampling.LANCZOS)
            im.save(out_img, format="JPEG", quality=90, optimize=True)
    return out_img


def normalize_markdown(raw_md: str) -> str:
    """Samakan perilaku list GFM (tanpa baris kosong sebelum list & indentasi 2 spasi) agar python-markdown merender <ul>/<ol> rapi."""
    list_re = re.compile(r"^(\s*)(?:[-*+]|\d+\.)\s+")
    out: list[str] = []
    in_code = False

    for line in raw_md.splitlines():
        if line.strip().startswith("```"):
            in_code = not in_code
            out.append(line)
            continue
        if in_code:
            out.append(line)
            continue

        m = list_re.match(line)
        if m:
            indent = len(m.group(1))
            # Python-Markdown butuh indentasi 4 spasi per level nested list
            if 0 < indent < 4:
                line = "    " + line[indent:]
            if out:
                prev = out[-1]
                if prev.strip() and not list_re.match(prev) and not prev.lstrip().startswith(("#", ">", "|", "---")):
                    out.append("")
        out.append(line)

    return "\n".join(out)


def render_html(md_path: Path, tmp_dir: Path) -> str:
    raw_md = normalize_markdown(md_path.read_text(encoding="utf-8"))
    body = markdown.markdown(
        raw_md,
        extensions=["tables", "fenced_code", "sane_lists"],
        output_format="html5",
    )

    # Resolve relative image sources to optimized temp JPEG URIs
    def _resolve_img(match: re.Match) -> str:
        src = match.group(1)
        if src.startswith(("http://", "https://", "file://", "data:")):
            return match.group(0)
        resolved = (md_path.parent / src).resolve()
        if not resolved.exists():
            raise FileNotFoundError(f"Gambar tidak ditemukan untuk {md_path.name}: {src}")
        staged = stage_image(resolved, tmp_dir)
        return f'src="{staged.as_uri()}"'

    body = re.sub(r'src="([^"]+)"', _resolve_img, body)

    # Strip local file anchor tags (keep text clean for standalone PDF distribution)
    body = re.sub(
        r'<a href="(?!https?://)[^"]+">(.*?)</a>',
        r"\1",
        body,
    )

    # Pair <p><img ...></p> + <p><em>Gambar ...</em></p> inside <figure> to prevent page splits
    body = re.sub(
        r"<p>\s*(<img [^>]+>)\s*</p>\s*<p>\s*<em>(Gambar.*?)</em>\s*</p>",
        r'<figure class="report-fig">\1<figcaption>\2</figcaption></figure>',
        body,
    )
    # Also wrap any standalone image paragraph
    body = re.sub(
        r"<p>\s*(<img [^>]+>)\s*</p>",
        r'<figure class="report-fig">\1</figure>',
        body,
    )

    extra_css = COMPACT_PS_CSS if md_path.name == "problem_statement.md" else ""
    return f"""<!DOCTYPE html>
<html lang="id">
<head>
<meta charset="utf-8">
<title>{md_path.stem}</title>
<style>{CSS}{extra_css}</style>
</head>
<body>
{body}
</body>
</html>
"""


def export_all() -> None:
    browser = find_browser()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    print(f"Menggunakan browser: {browser}")

    with tempfile.TemporaryDirectory() as tmpdir:
        tmp = Path(tmpdir)
        for md_path, pdf_name in REPORT_JOBS:
            html_file = tmp / f"{md_path.stem}.html"
            pdf_path = OUT_DIR / pdf_name
            html_file.write_text(render_html(md_path, tmp), encoding="utf-8")

            cmd = [
                str(browser),
                "--headless=new",
                "--disable-gpu",
                "--no-sandbox",
                "--allow-file-access-from-files",
                "--no-pdf-header-footer",
                f"--print-to-pdf={pdf_path}",
                html_file.as_uri(),
            ]
            res = subprocess.run(cmd, capture_output=True, text=True, check=False)
            if res.returncode != 0 or not pdf_path.exists():
                raise RuntimeError(f"Gagal membuat {pdf_name}: {res.stderr}")
            size_kb = pdf_path.stat().st_size / 1024
            print(f"  OK: reports/pdf/{pdf_name} ({size_kb:.1f} KB)")

    print(f"\nSelesai! Seluruh {len(REPORT_JOBS)} laporan PDF tersimpan di: {OUT_DIR}")


if __name__ == "__main__":
    export_all()
