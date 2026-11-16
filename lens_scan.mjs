// Usage: node lens_scan.mjs IMAGE... > out.json
// Prints {path: [{text, x, y, w, h}, ...]} using Google Lens OCR, scanning in overlapping tiles
// because Lens downsizes inputs to ~1000px and would lose small lettering.
import Lens, { BoundingBox } from 'chrome-lens-ocr';
import sharp from 'sharp';
import { createRequire } from 'module';

// chrome-lens-ocr drops each line's rotation. Its parser reads the proto box's centre just before
// building a BoundingBox for that line (synchronously), so remember the rotation there and attach it
// when the BoundingBox stores its pixel coordinates. `r` is in radians, 0 for upright text.
const require = createRequire(import.meta.url);
const geo = require(require.resolve('chrome-lens-ocr').replace(/src[\/\\]index\.js$/, 'src/utils/proto_generated/lens_overlay_geometry_pb.cjs'));
let lastRotation = 0;
const getCenterX = geo.CenterRotatedBox.prototype.getCenterX;
geo.CenterRotatedBox.prototype.getCenterX = function () { lastRotation = this.getRotationZ(); return getCenterX.call(this); };
Object.defineProperty(BoundingBox.prototype, 'pixelCoords', {
  configurable: true,
  get() { return this._px; },
  set(v) { this._px = v; this.rotation = lastRotation; lastRotation = 0; },
});

const TILE = 1000, STEP = 800;
const lens = new Lens();

async function scan(path) {
  const { width, height } = await sharp(path).metadata();
  const out = [];
  const xs = [], ys = [];
  for (let x = 0; ; x += STEP) { xs.push(Math.min(x, Math.max(0, width - TILE))); if (x + TILE >= width) break; }
  for (let y = 0; ; y += STEP) { ys.push(Math.min(y, Math.max(0, height - TILE))); if (y + TILE >= height) break; }
  const tiles = [];
  for (const y0 of ys) for (const x0 of xs) tiles.push([x0, y0]);
  await Promise.all(tiles.map(async ([x0, y0]) => {
    const w = Math.min(TILE, width - x0), h = Math.min(TILE, height - y0);
    const buf = await sharp(path).extract({ left: x0, top: y0, width: w, height: h }).png().toBuffer();
    let res;
    for (let attempt = 0; attempt < 3; attempt++) {
      try { res = await lens.scanByBuffer(buf); break; }
      catch (e) { if (attempt === 2) { console.error(`tile ${x0},${y0} of ${path} failed: ${e.message}`); return; } await new Promise(r => setTimeout(r, 2000 * (attempt + 1))); }
    }
    for (const s of res.segments) {
      const p = s.boundingBox.pixelCoords;
      out.push({ text: s.text, x: x0 + p.x, y: y0 + p.y, w: p.width, h: p.height, r: s.boundingBox.rotation || 0 });
    }
  }));
  return out;
}

const paths = process.argv.slice(2), result = {};
const CONC = 3;  // pages in flight; each page scans all its tiles at once
for (let i = 0; i < paths.length; i += CONC)
  await Promise.all(paths.slice(i, i + CONC).map(async p => { result[p] = await scan(p); }));
process.stdout.write(JSON.stringify(result));
