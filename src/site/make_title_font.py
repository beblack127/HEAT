"""제목용 글씨체(Black Han Sans, SIL OFL)를 화면에 쓰는 글자만 남겨 src/site/title_font.css로 만든다.

인터넷 없이 HTML을 열어도 같은 글씨로 보이게 하려는 것이다. 본문 글씨(IBM Plex Sans KR)는 Google Fonts에서 받고,
못 받으면 시스템 고딕으로 보인다.

글자 목록: 화면 템플릿(src/site/hotplace.html)의 모든 글자 + 동·구 이름 + ASCII.
템플릿 문구나 동 이름이 바뀌면 다시 돌린다.

준비: npm pack @fontsource/black-han-sans@5.3.1 → 압축을 풀어 package/ 경로를 첫 인자로 준다. pip install brotli 필요.
사용법: python src/site/make_title_font.py <fontsource package dir>
"""
import base64
import io
import json
import re
import sys
from pathlib import Path

from fontTools.subset import Options, Subsetter
from fontTools.ttLib import TTFont

ROOT = Path(__file__).resolve().parents[2]
PKG = Path(sys.argv[1])
OUT = ROOT / "src" / "site" / "title_font.css"

chars = set((ROOT / "src" / "site" / "hotplace.html").read_text(encoding="utf-8")) | set((ROOT / "src" / "site" / "build_hotplace.py").read_text(encoding="utf-8"))   # 유형 이름(TYPE_TEXT)도 제목 글꼴로 쓴다
t = (ROOT / "maps" / "HEAT_system.html").read_text(encoding="utf-8")
data = json.loads(next(b for a, b in re.findall(r"<script([^>]*)>(.*?)</script>", t, re.S) if 'id="data"' in a))
for f in data["dongs"]["features"]:
    chars |= set(f["properties"]["dong_name"]) | set(f["properties"]["gu"])
chars |= set("신설동·용두동")
chars |= {chr(c) for c in range(0x20, 0x7F)} | set("−–~…·✓▼")
cps = {ord(c) for c in chars if ord(c) >= 0x20}


def parse_range(s):
    out = set()
    for part in s.split(","):
        a = part.strip().replace("U+", "")
        if "-" in a:
            x, y = a.split("-")
            out |= set(range(int(x, 16), int(y, 16) + 1))
        else:
            out.add(int(a, 16))
    return out


uni = json.loads((PKG / "unicode.json").read_text())
css, total = [], 0
for key, rng in uni.items():
    need = sorted(cps & parse_range(rng))
    if not need:
        continue
    name = key.strip("[]")
    src = PKG / "files" / f"black-han-sans-{name}-400-normal.woff2"
    font = TTFont(src)
    opt = Options()
    opt.flavor = "woff2"
    opt.layout_features = ["*"]
    sub = Subsetter(opt)
    sub.populate(unicodes=need)
    sub.subset(font)
    buf = io.BytesIO()
    font.flavor = "woff2"
    font.save(buf)
    b = buf.getvalue()
    total += len(b)
    ur = ",".join(f"U+{c:x}" for c in need)
    css.append("@font-face{font-family:'Black Han Sans';font-style:normal;font-weight:400;font-display:swap;"
               f"src:url(data:font/woff2;base64,{base64.b64encode(b).decode()}) format('woff2');unicode-range:{ur}}}")
OUT.write_text("/* Black Han Sans (SIL Open Font License 1.1), 화면에 쓰는 글자만 남김: src/site/make_title_font.py */\n" + "\n".join(css) + "\n", encoding="utf-8")
print(f"{len(cps)} glyphs, {len(css)} faces, {total / 1e3:.0f} KB woff2 -> {OUT}")
