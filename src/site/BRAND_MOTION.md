# HEAT logo and map character

Based on `main` commit `7088ac1a1789d797b417810e0003a5ff3d283856`.
Implementation branch: `codex/brand-mascot-motion`.
The public demonstration is `https://beblack127.github.io/HEAT/`, built from
`gh-pages/index.html`. Publish the generated `maps/HEAT_hotplace.html` there.

The header uses the supplied rounded HEAT logo. Clicking a dong sends the supplied
3D-rendered flame image along an arc, then lands it at the click with a small
shadow, landing ring and dong label. List and search selections land on an interior
point of the largest polygon. Red is used for 핫플 and green for 뜨는 곳.

The marker remains geographically anchored during zoom and pan. New selections
cancel an older flight. Closing the details clears it; updating a forecast origin
or chart does not replay it. Reduced-motion users get an immediate static marker.
On a phone, selection keeps the landing visible and offers a 상세 보기 button.

These are the PNG characters supplied in the conversation, not newly constructed
3D meshes. Asset provenance is in `assets/README.md`. All assets, CSS and JavaScript
are embedded in `maps/HEAT_hotplace.html`, retaining the single-file offline map.

## Rebuild the interface without running models

From the repository root:

```sh
python3 src/site/render_hotplace.py
python3 -m http.server 8765 --bind 127.0.0.1
```

Open `http://127.0.0.1:8765/maps/HEAT_hotplace.html` or open the HTML file directly.
The full `build_hotplace.py` data builder uses the same renderer for future builds.

## Validation (2026-12-15)

- `node src/site/check_mascot.cjs`: interior landing points for all 426 map features,
  polygon holes / concavity, rapid selections, mode color, quiet refresh, zoom,
  clearing and reduced motion passed.
- Forecast JSON in the generated HTML is byte-for-byte identical to the base commit.
- Python syntax, every inline JavaScript block and `git diff --check` passed.
- Browser: direct map clicks (including rapid clicks), red / green landing, list
  selection, zoom to 400%, forecast comparison tab, desktop 1280×900 and mobile
  390×844 checked. Mobile has no horizontal overflow and its detail button works.
- No browser errors or warnings were observed during these checks.
- Forecast models were not rerun. Original local `HEAT/` work was preserved.
