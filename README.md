<img src="assets/icon.svg" width="64" height="64" alt="">

# MangaTransplant

Takes the high-resolution Thai scan of a MANGA Plus chapter and transplants the English lettering onto it.

![English scan (left) vs transplanted result (right)](assets/before_after.png)

## Usage

```bash
npm install                                   # once, for the Google Lens check
python3 -P mangatransplant.py 100274 --last   # latest Kagurabachi chapter
python3 -P mangatransplant.py 100274 -c 139   # one chapter (repeat -c for more)
python3 -P mangatransplant.py 100274 -b 130 -e 139
```

The argument is the **English** title ID (from `mangaplus.shueisha.co.jp/titles/<id>`). The Thai edition is found automatically. CBZ files go to `./transplanted` (`-o` to change).

### Requirements

- `mloader` from **mloader-ng** (`pip install mloader-ng`; not the old `mloader` package)
- Python with `opencv-python` and `numpy`
- Node.js (for the Google Lens check)
- Optional, recommended: `pip install --user spandrel` for AI-upscaled lettering. A CUDA build of `torch` makes it fast (~1 s per page); without one it runs on the CPU. Without spandrel, `mangatransplant.py` falls back to plain upscaling; `--no-sr` turns the model off.

## How it works

1. `mloader` downloads both editions as raw images.
2. Each English page is matched to its Thai page with SIFT features (Thai double-page spreads take two English pages).
3. If the English pages are already about as large as the Thai ones (some series ship 2100 px English), there is nothing to gain: the English pages are used unchanged. `--min-gain` sets the threshold (default 1.25x).
4. The alignment is refined with ECC, then locally per 128 px tile, so panels the Thai edition shifted by a few pixels still line up.
5. Thai blacks are raised (solid black is ~22, not 0). The chapter's black point is measured against the English pages and fixed with a linear levels curve. `--black N` overrides it, `--no-black-fix` turns it off.
6. Both pages are compared at English resolution. Spots that differ strongly are lettering; art matches and is left alone. A Thai line longer than its English one leaves its last glyphs just outside that mask, so small Thai-only ink blocks within 45 px of it are added too (glyph-sized: panel borders and art are skipped). `--no-stray` turns that off and reproduces the plain mask byte for byte.
7. The area around each lettering spot is replaced with English pixels, upscaled by the `anime6b` model (or Lanczos plus sharpening without it). Lettering that sits on art (sound effects, captions drawn over screentone) gets a tight mask and keeps the plain Lanczos art around it, so the sharp Thai texture is not swapped for soft upscaled art; bubbles keep the wide mask. `--no-art-text` restores the wide mask everywhere, byte for byte, and each page prints `art text: page NNN, K of N regions, mask X% -> Y% of page`.
8. Safety net: Google Lens OCRs each finished page (`lens_scan.mjs`). Any line still containing Thai script gets the English pixels pasted over it. Skip with `--no-lens`. `--verify` OCRs the patched pages once more and prints every Thai line that survived (`verify: page NNN: "<text>" at x,y,w,h`); one-glyph boxes under 20 px are counted as `ignored` because they are usually Lens reading an art shape.

`transplant.py EN_DIR TH_DIR OUT_DIR --debug` runs steps 2-8 on folders you already have and writes mask overlays.

## Super-resolution models (`--sr`)

| `--sr` | model | ~s per English page | peak VRAM |
| --- | --- | --- | --- |
| `anime6b` (default) | RealESRGAN_x4plus_anime_6B | 1.0 | 1.4 GB |
| `animevideov3` | realesr-animevideov3 | 0.2 | 0.1 GB |
| `animesharp` | 4x-AnimeSharp | 2.9 | 1.4 GB |

Weights download to `~/.cache/mangatransplant/models/` on first use. `anime6b` gives the crispest strokes; `animevideov3` is 5x faster and close. The mask always comes from the original English page, so the model only changes the pasted pixels. The model is used per mask region, only where the Lanczos pixels inside it are at least 80% near-white (>225) or near-black (<40); lettering over screentone, stipple or hatching keeps the Lanczos pixels, because the model smooths that texture into a flat blotch (`sr regions: page NNN, K of N use the model`).

## Testing

`python3 -P batch_test.py --count 30` downloads chapter 1 of each series (then chapter 2, 3, ...), runs the pipeline and writes `batch_out/report.md` plus a contact sheet of mask overlays per chapter. It never picks recent chapters. Every chapter runs with `--verify`: the report's "Thai left" column counts the Thai lines still on the patched pages, each one is cropped to `<chapter>/verify_NNN_K.png`, and they are listed under "Remaining Thai" with a verdict column. `--sr MODEL` passes a super-resolution model through to `transplant.py`.

## Limits

- Where the English edition left text untranslated (signs, magazines), the result shows the English edition's version of that spot.
- English pages with no Thai counterpart (front matter) are dropped; Thai-only pages (credits, ads) stay as they are.
- Only chapters released in both languages can be transplanted.
