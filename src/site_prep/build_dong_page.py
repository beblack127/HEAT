"""Build maps/HEAT_forecast.html: the dong forecast page, in the style of maps/HEAT_system.html.

Takes Leaflet (CSS and JS), the page style, dong and gu boundaries, gu labels and the Han river from
maps/HEAT_system.html (midterm page), and the forecast data for two origins
(src/site_prep/make_dong_json.py): data/processed/site/dongs.json (main tab, origin 2025-05-26) and
data/processed/site/origin_2025-08-25/dongs.json (latest tab). Template: src/site_prep/dong_page.html. One self-contained file, no network.
Usage: python src/site_prep/build_dong_page.py [out_html] [artifact_dir]
  artifact_dir: also write a claude.ai Artifact build there (page + data.json)
"""
import json, os, re, sys

HEAT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
OUT = sys.argv[1] if len(sys.argv) > 1 else os.path.join(HEAT, "maps", "HEAT_forecast.html")
src = open(os.path.join(HEAT, "maps", "HEAT_system.html"), encoding="utf-8").read()
styles = re.findall(r"<style[^>]*>(.*?)</style>", src, re.S)
scripts = re.findall(r"<script([^>]*)>(.*?)</script>", src, re.S)
leaflet_css, base_style = styles[0], styles[1]
leaflet_js = next(b for a, b in scripts if "Leaflet 1.9.4" in b[:200])
old = json.loads(next(b for a, b in scripts if 'id="data"' in a))
SITE = os.path.join(HEAT, "data", "processed", "site")
fcs = {"main": json.load(open(os.path.join(SITE, "dongs.json"), encoding="utf-8")),
       "latest": json.load(open(os.path.join(SITE, "origin_2025-08-25", "dongs.json"), encoding="utf-8"))}
fc = fcs["main"]
for f in old["dongs"]["features"]:
    f["properties"] = {k: f["properties"][k] for k in ("dong_code8", "gu", "dong_name")}
# 신설동 + 용두동 have one series (old 용신동 11230536, panel.CODE_MERGE): draw them as one feature
parts = [f for f in old["dongs"]["features"] if f["properties"]["dong_code8"] in ("11230515", "11230533")]
if len(parts) == 2 and "11230536" in fc["dongs"]:
    polys = [p for f in parts for p in ([f["geometry"]["coordinates"]] if f["geometry"]["type"] == "Polygon" else f["geometry"]["coordinates"])]
    merged = {"type": "Feature", "properties": {"dong_code8": "11230536", "gu": parts[0]["properties"]["gu"], "dong_name": "신설동·용두동"},
              "geometry": {"type": "MultiPolygon", "coordinates": polys}}
    old["dongs"]["features"] = [f for f in old["dongs"]["features"] if f not in parts] + [merged]
data = {"geo": {k: old[k] for k in ("dongs", "gus", "gu_labels", "river")}, "forecasts": fcs}
missing = [f["properties"]["dong_code8"] for f in old["dongs"]["features"] if f["properties"]["dong_code8"] not in fc["dongs"]]
tpl = open(os.path.join(HEAT, "src", "site_prep", "dong_page.html"), encoding="utf-8").read()
html = (tpl.replace("{{LEAFLET_CSS}}", leaflet_css).replace("{{BASE_STYLE}}", base_style).replace("{{LEAFLET_JS}}", leaflet_js)
        .replace("{{DATA}}", json.dumps(data, ensure_ascii=False, separators=(",", ":")).replace("</", "<\\/")))
open(OUT, "w", encoding="utf-8").write(html)
if len(sys.argv) > 2:
    # Artifact build (claude.ai page): no document wrapper (added at publish), Leaflet JS from cdnjs, data in a
    # separate data.json fetched by the page, and the dark tokens repeated under [data-theme="dark"].
    adir = sys.argv[2]
    os.makedirs(adir, exist_ok=True)
    dark = re.search(r'@media \(prefers-color-scheme: dark\)\{ :root:not\(\[data-theme="light"\]\)\{(.*?)\}\}', base_style, re.S).group(1)
    extra = (f':root[data-theme="dark"]{{{dark} color-scheme:dark}}\n'
             '@media (prefers-color-scheme: dark){:root:not([data-theme="light"]){color-scheme:dark}}\n'
             '@media (min-width:761px){.app{height:100%}}')
    head = tpl.split("<title>", 1)[1].split("</head>", 1)[0]
    body = tpl.split("<body>", 1)[1].rsplit("</body>", 1)[0]
    art = ("<title>" + head + body).replace("{{LEAFLET_CSS}}", leaflet_css).replace("{{BASE_STYLE}}", base_style + "\n" + extra)
    art = art.replace("<script>{{LEAFLET_JS}}</script>", '<script src="https://cdnjs.cloudflare.com/ajax/libs/leaflet/1.9.4/leaflet.min.js"></script>')
    art = art.replace('<script id="data" type="application/json">{{DATA}}</script>\n<script>', '<script type="module">')
    art = art.replace("const D = JSON.parse(document.getElementById('data').textContent);",
                      "const D = await fetch('data.json').then(r => r.json()).catch(e => { document.getElementById('panel').innerHTML = '<p class=\"empty\">자료를 불러오지 못했어요.</p>'; throw e; });")
    assert "{{" not in art and 'type="module"' in art and "await fetch" in art
    open(os.path.join(adir, "HEAT_forecast_artifact.html"), "w", encoding="utf-8").write(art)
    json.dump(data, open(os.path.join(adir, "data.json"), "w", encoding="utf-8"), ensure_ascii=False, separators=(",", ":"))
    print(f"artifact build in {adir}: page {len(art) / 1e3:.0f} KB")
print(f"wrote {OUT} ({len(html) / 1e6:.2f} MB); map dongs {len(old['dongs']['features'])}, forecast dongs {len(fc['dongs'])}, "
      f"map dongs without forecast {len(missing)}: {missing}")
