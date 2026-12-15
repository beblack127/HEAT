/* Run: node src/site/check_mascot.cjs
   Checks real map geometry and interruptible animation state without a browser. */
const assert = require('node:assert/strict');
const fs = require('node:fs');
const path = require('node:path');
const vm = require('node:vm');
const root = path.resolve(__dirname, '../..');
const html = fs.readFileSync(path.join(root, 'maps/HEAT_hotplace.html'), 'utf8');
const data = JSON.parse(html.match(/<script id="data" type="application\/json">([\s\S]*?)<\/script>/)[1]);
const animations = [];
class Element {
  constructor() {
    this.dataset = {}; this.style = {}; this.src = ''; this.hidden = false;
    this.classes = new Set(); this.children = new Map();
    this.classList = {add: x => this.classes.add(x), remove: x => this.classes.delete(x)};
  }
  setAttribute() {}
  querySelector(s) { if (!this.children.has(s)) this.children.set(s, new Element()); return this.children.get(s); }
  animate(frames, options) {
    let resolve, reject;
    const a = {frames, options, cancelled: false, finished: new Promise((a, b) => {resolve = a; reject = b;})};
    // Real browsers emit no unhandled rejection for a cancelled shadow/ripple
    // unless code observes its finished promise. Attach a catch in this fake.
    a.finished.catch(() => {});
    a.resolve = () => resolve(); a.cancel = () => {a.cancelled = true; reject(new Error('cancelled'));};
    animations.push(a); return a;
  }
}
let motionListener;
const motion = {matches: false, addEventListener: (_, f) => {motionListener = f;}};
const doc = {hidden: false, addEventListener() {}};
const win = {document: doc, matchMedia: () => motion, Image: class {}, getComputedStyle: () => ({transform: 'none'})};
vm.runInNewContext(fs.readFileSync(path.join(__dirname, 'mascot.js'), 'utf8'), {window: win});
const {anchor, contains, Mascot} = win.HeatBrand;
const features = data.geo.dongs.features;
for (const f of features) {
  const p = anchor(f);
  assert.ok(contains(f, p), f.properties.dong_name + ': anchor must be on its land');
  const q = anchor(f, p);
  assert.equal(q.lat, p.lat); assert.equal(q.lng, p.lng);
}
const holed = {properties: {dong_code8: 'hole'}, geometry: {type: 'Polygon', coordinates: [
  [[0,0],[10,0],[10,10],[0,10],[0,0]], [[3,3],[3,7],[7,7],[7,3],[3,3]]
]}};
assert.ok(contains(holed, anchor(holed, {lat: 5, lng: 5})), 'ignore a click in a polygon hole');
const concave = {properties: {dong_code8: 'L'}, geometry: {type: 'Polygon', coordinates: [
  [[0,0],[10,0],[10,2],[2,2],[2,10],[0,10],[0,0]]
]}};
assert.ok(contains(concave, anchor(concave)), 'concave land must not use outside bbox center');
const panes = {}, listeners = {};
const map = {
  createPane(n) {panes[n] = {style: {}};}, getPane: n => panes[n], on: (n, f) => {listeners[n] = f;},
  latLngToContainerPoint: p => ({x: (p.lng - 126) * 1000, y: (38 - p.lat) * 1000}),
  getSize: () => ({x: 1200, y: 800})
};
let removed = 0;
const L = {divIcon: x => x, marker(p) {
  const el = new Element();
  return {p, addTo() {return this;}, getElement: () => el, getLatLng() {return this.p;},
    setLatLng(p) {this.p = p;}, remove() {removed++;}};
}};
const status = new Element(), guide = new Element();
const mascot = new Mascot(map, L, {red: 'RED', green: 'GREEN'}, {status, guide});
const A = features[0], B = features[120];
const flush = () => new Promise(resolve => setImmediate(resolve));
(async () => {
  mascot.visit(A, '첫 동', 'hot');
  assert.equal(mascot.element().dataset.state, 'flying');
  const first = animations[0];
  mascot.visit(B, '두 번째 동', 'em');
  assert.equal(first.cancelled, true);
  const unit = B.properties.dong_code8;
  assert.equal(mascot.element().dataset.unit, unit);
  assert.equal(mascot.element().querySelector('img').src, 'GREEN');
  first.resolve(); await flush();
  assert.equal(mascot.element().dataset.unit, unit, 'cancelled arrival cannot overwrite a newer choice');
  assert.equal(mascot.element().dataset.state, 'flying');
  animations[2].resolve(); await flush();
  assert.equal(mascot.element().dataset.state, 'landed');
  const n = animations.length;
  mascot.visit(B, '두 번째 동', 'hot', null, false);
  assert.equal(animations.length, n, 'quiet panel refresh must not restart the flight');
  assert.equal(mascot.element().querySelector('img').src, 'RED');
  assert.equal(guide.hidden, true);
  mascot.visit(A, '첫 동', 'hot');
  listeners.zoomstart();
  assert.equal(mascot.element().dataset.state, 'landed', 'zoom stops flight at its geographic destination');
  mascot.clear();
  assert.equal(mascot.marker, null); assert.equal(guide.hidden, false); assert.equal(removed, 1);
  motion.matches = true;
  const before = animations.length;
  mascot.visit(A, '첫 동', 'hot');
  assert.equal(animations.length, before, 'reduced motion skips flight');
  assert.equal(mascot.element().dataset.state, 'landed');
  motion.matches = false; mascot.visit(B, '두 번째 동', 'em');
  motion.matches = true; motionListener();
  assert.equal(mascot.element().dataset.state, 'landed', 'changing motion preference stops a running flight');
  mascot.clear(); await flush();
  console.log(`Passed: ${features.length} real dong anchors, holes/concavity, interrupted flight, color, quiet refresh, zoom, clear and reduced motion.`);
})();
