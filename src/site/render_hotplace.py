"""Render the offline map with embedded brand assets, without rerunning models.

python src/site/render_hotplace.py [existing_html] [output_html]
The regular data builder uses render_hotplace() too.
"""
import base64
import json
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
SITE = ROOT / "src/site"


def image_url(name):
    raw = (SITE / "assets" / name).read_bytes()
    return "data:image/png;base64," + base64.b64encode(raw).decode("ascii")


def render_hotplace(data, leaflet_css, leaflet_js):
    if not isinstance(data, str):
        data = json.dumps(data, ensure_ascii=False, separators=(",", ":"))
    brand = {"red": image_url("heat-mascot-red.png"),
             "green": image_url("heat-mascot-green.png")}
    values = {
        "TITLE_FONT": (SITE / "title_font.css").read_text(encoding="utf-8"),
        "LEAFLET_CSS": leaflet_css,
        "LEAFLET_JS": leaflet_js,
        "DATA": data.replace("</", "<\\/"),
        "BRAND_LOGO": image_url("heat-logo.png"),
        "BRAND_DATA": json.dumps(brand, separators=(",", ":")),
        "MASCOT_CSS": (SITE / "mascot.css").read_text(encoding="utf-8"),
        "MASCOT_JS": (SITE / "mascot.js").read_text(encoding="utf-8"),
    }
    template = (SITE / "hotplace.html").read_text(encoding="utf-8")
    html = re.sub(r"\{\{([A-Z_]+)\}\}", lambda m: values[m[1]], template)
    assert not re.search(r"\{\{[A-Z_]+\}\}", html), "Unresolved template token"
    return html


def refresh(source, output):
    old = source.read_text(encoding="utf-8")
    styles = re.findall(r"<style[^>]*>(.*?)</style>", old, re.S)
    scripts = re.findall(r"<script([^>]*)>(.*?)</script>", old, re.S)
    css = next(s for s in styles if ".leaflet-pane" in s)
    js = next(body for _, body in scripts if "Leaflet 1.9.4" in body[:200])
    data = next(body for attrs, body in scripts if re.search(r'\bid=["\']data["\']', attrs))
    json.loads(data)  # Fail before writing if the source data is not intact.
    html = render_hotplace(data, css, js)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(html, encoding="utf-8")
    print(f"wrote {output} ({len(html.encode('utf-8')) / 1e6:.2f} MB); reused forecast data")


if __name__ == "__main__":
    source = Path(sys.argv[1]) if len(sys.argv) > 1 else ROOT / "maps/HEAT_hotplace.html"
    output = Path(sys.argv[2]) if len(sys.argv) > 2 else source
    refresh(source, output)
