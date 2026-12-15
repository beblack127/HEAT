/* Geographic sprite controller. Does not read or alter forecast values. */
(function (global) {
  'use strict';
  function area(ring) {
    let a = 0;
    for (let i = 0, j = ring.length - 1; i < ring.length; j = i++)
      a += ring[j][0] * ring[i][1] - ring[i][0] * ring[j][1];
    return Math.abs(a) / 2;
  }
  function insideRing(p, ring) {
    let hit = false;
    for (let i = 0, j = ring.length - 1; i < ring.length; j = i++) {
      const a = ring[i], b = ring[j];
      if ((a[1] > p[1]) !== (b[1] > p[1]) && p[0] < (b[0] - a[0]) * (p[1] - a[1]) / (b[1] - a[1]) + a[0]) hit = !hit;
    }
    return hit;
  }
  const polygons = f => f.geometry.type === 'Polygon' ? [f.geometry.coordinates] : f.geometry.coordinates;
  const inPolygon = (p, rings) => insideRing(p, rings[0]) && !rings.slice(1).some(r => insideRing(p, r));
  const contains = (feature, latlng) => polygons(feature).some(r => inPolygon([latlng.lng, latlng.lat], r));
  function distance2(p, rings) {
    let best = Infinity;
    for (const ring of rings) for (let i = 0, j = ring.length - 1; i < ring.length; j = i++) {
      const a = ring[j], b = ring[i], x = b[0] - a[0], y = b[1] - a[1];
      const t = Math.max(0, Math.min(1, ((p[0] - a[0]) * x + (p[1] - a[1]) * y) / (x * x + y * y || 1)));
      best = Math.min(best, (p[0] - a[0] - t * x) ** 2 + (p[1] - a[1] - t * y) ** 2);
    }
    return best;
  }
  // Search the largest land polygon, including holes. Bounding-box centers can
  // lie in the river or another dong for concave / multipart neighborhoods.
  function anchor(feature, clicked) {
    if (clicked && contains(feature, clicked)) return {lat: clicked.lat, lng: clicked.lng};
    const rings = [...polygons(feature)].sort((a, b) => area(b[0]) - area(a[0]))[0];
    const xs = rings[0].map(p => p[0]), ys = rings[0].map(p => p[1]);
    const x0 = Math.min(...xs), x1 = Math.max(...xs), y0 = Math.min(...ys), y1 = Math.max(...ys);
    let point = null, clearance = -1;
    for (let y = 0; y < 25; y++) for (let x = 0; x < 25; x++) {
      const p = [x0 + (x + .5) / 25 * (x1 - x0), y0 + (y + .5) / 25 * (y1 - y0)];
      if (!inPolygon(p, rings)) continue;
      const d = distance2(p, rings);
      if (d > clearance) { point = p; clearance = d; }
    }
    // A very narrow polygon can miss the grid. Scan horizontal intervals for
    // an interior point instead of falling back to an outside box center.
    if (!point) for (let k = 1; k < rings[0].length && !point; k++) {
      const y = (rings[0][k - 1][1] + rings[0][k][1]) / 2, intersections = [];
      for (const ring of rings) for (let i = 0, j = ring.length - 1; i < ring.length; j = i++) {
        const a = ring[j], b = ring[i];
        if ((a[1] > y) !== (b[1] > y)) intersections.push(a[0] + (y - a[1]) * (b[0] - a[0]) / (b[1] - a[1]));
      }
      intersections.sort((a, b) => a - b);
      for (let i = 1; i < intersections.length; i++) {
        const p = [(intersections[i - 1] + intersections[i]) / 2, y];
        if (inPolygon(p, rings)) { point = p; break; }
      }
    }
    if (!point) throw new Error('Could not find a mascot landing point');
    return {lat: point[1], lng: point[0]};
  }

  class Mascot {
    constructor(map, L, images, options = {}) {
      this.map = map; this.L = L; this.images = images; this.marker = null;
      this.animations = []; this.serial = 0; this.mode = 'hot'; this.unit = null;
      this.status = options.status; this.guide = options.guide;
      this.motion = options.motion || global.matchMedia('(prefers-reduced-motion: reduce)');
      this.motion.addEventListener('change', () => { if (this.motion.matches) this.finish(); });
      map.createPane('heatMascot');
      map.getPane('heatMascot').style.zIndex = '470';
      map.getPane('heatMascot').style.pointerEvents = 'none';
      map.on('zoomstart', () => this.finish());
      global.document.addEventListener('visibilitychange', () => { if (global.document.hidden) this.finish(); });
      for (const src of Object.values(images)) { const img = new global.Image(); img.src = src; }
    }
    element() { return this.marker && this.marker.getElement(); }
    cancel() { this.serial++; this.animations.forEach(a => a.cancel()); this.animations = []; }
    finish() {
      this.cancel();
      const el = this.element();
      if (el) { el.classList.add('is-landed'); el.dataset.state = 'landed'; }
    }
    setMode(mode) {
      this.mode = mode;
      const el = this.element();
      if (el) {
        el.dataset.mode = mode;
        el.querySelector('img').src = this.images[mode === 'em' ? 'green' : 'red'];
      }
    }
    visit(feature, name, mode, clicked, animate = true) {
      const unit = feature.properties.dong_code8;
      this.setMode(mode);
      if (this.marker && this.unit === unit && !clicked) return;
      let start = null;
      if (this.marker) {
        start = this.map.latLngToContainerPoint(this.marker.getLatLng());
        const transform = global.getComputedStyle(this.element().querySelector('.heat-mascot-flight')).transform;
        if (global.DOMMatrix && transform && transform !== 'none') {
          const m = new global.DOMMatrix(transform); start = {x: start.x + m.m41, y: start.y + m.m42};
        }
      }
      this.cancel();
      const target = anchor(feature, clicked);
      if (!this.marker) {
        const icon = this.L.divIcon({className: 'heat-mascot-host', iconSize: [112, 136], iconAnchor: [56, 116],
          html: '<div class="heat-mascot-shadow"></div><div class="heat-mascot-ring"></div><div class="heat-mascot-flight"><img class="heat-mascot-img" alt="" draggable="false"></div><div class="heat-mascot-label"></div>'});
        this.marker = this.L.marker(target, {icon, pane: 'heatMascot', interactive: false, keyboard: false}).addTo(this.map);
      } else this.marker.setLatLng(target);
      this.unit = unit;
      const el = this.element(); el.dataset.unit = unit; el.dataset.state = 'flying';
      el.setAttribute('aria-hidden', 'true'); el.classList.remove('is-landed');
      el.querySelector('.heat-mascot-label').textContent = name;
      this.setMode(mode);
      if (this.guide) this.guide.hidden = true;
      if (this.status) this.status.textContent = name + '을 선택했어요.';
      const sprite = el.querySelector('.heat-mascot-flight');
      if (!animate || this.motion.matches || !sprite.animate) { this.finish(); return; }
      const end = this.map.latLngToContainerPoint(target), size = this.map.getSize();
      start = start || {x: size.x + 70, y: Math.min(size.y * .25, end.y - 70)};
      const dx = start.x - end.x, dy = start.y - end.y;
      const distance = Math.hypot(dx, dy), lift = Math.min(100, Math.max(38, distance * .16));
      const duration = Math.min(1100, Math.max(650, 650 + distance * .25));
      const frames = [
        {transform: `translate(${dx}px,${dy}px) rotate(-12deg) scale(.82)`, opacity: 1, offset: 0},
        {transform: `translate(${dx * .55}px,${dy * .55 - lift}px) rotate(9deg) scale(1.04)`, offset: .45},
        {transform: `translate(${dx * .12}px,${dy * .12 - lift * .35}px) rotate(-4deg) scale(1)`, offset: .78},
        {transform: 'translate(0,-8px) scale(.97,1.05)', offset: .9},
        {transform: 'translate(0,0) scale(1.08,.93)', offset: .96},
        {transform: 'translate(0,0) scale(1)', opacity: 1, offset: 1}
      ];
      const token = this.serial;
      const flight = sprite.animate(frames, {duration, easing: 'cubic-bezier(.22,.65,.28,1)'});
      this.animations.push(flight);
      this.animations.push(el.querySelector('.heat-mascot-shadow').animate([
        {opacity: 0, transform: 'scale(.3)'}, {opacity: 0, transform: 'scale(.3)', offset: .7}, {opacity: 1, transform: 'scale(1)'}
      ], {duration}));
      flight.finished.then(() => {
        if (token !== this.serial || !this.marker) return;
        this.finish();
        if (this.motion.matches) return;
        this.animations.push(el.querySelector('.heat-mascot-ring').animate([
          {opacity: .5, transform: 'scale(.55)'}, {opacity: 0, transform: 'scale(1.8)'}
        ], {duration: 480, easing: 'ease-out'}));
      }).catch(() => {}); // A rapid second click cancels the old flight.
    }
    clear() {
      this.cancel();
      if (this.marker) this.marker.remove();
      this.marker = null; this.unit = null;
      if (this.status) this.status.textContent = '';
      if (this.guide) this.guide.hidden = false;
    }
  }
  global.HeatBrand = {Mascot, anchor, contains};
})(window);
