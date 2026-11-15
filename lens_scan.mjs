// Usage: node lens_scan.mjs IMAGE... > out.json
// Prints {path: [{text, x, y, w, h}, ...]} using Google Lens OCR, scanning in overlapping tiles
// because Lens downsizes inputs to ~1000px and would lose small lettering.
import Lens from 'chrome-lens-ocr';
import sharp from 'sharp';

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
      out.push({ text: s.text, x: x0 + p.x, y: y0 + p.y, w: p.width, h: p.height });
    }
  }));
  return out;
}

const paths = process.argv.slice(2), result = {};
const CONC = 3;  // pages in flight; each page scans all its tiles at once
for (let i = 0; i < paths.length; i += CONC)
  await Promise.all(paths.slice(i, i + CONC).map(async p => { result[p] = await scan(p); }));
process.stdout.write(JSON.stringify(result));
