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

Lettering is upscaled with the `anime6b` AI model when `spandrel` is installed (`pip install --user spandrel`; uses the GPU when torch has CUDA, ~1 s per page). `--no-sr` turns it off.

Requires `mloader` from **mloader-ng** (`pip install mloader-ng`; not the old `mloader` package), Python with `opencv-python` + `numpy`, and Node.js.

Super-resolving the lettering (`--sr`, see below) additionally needs `pip install --user spandrel`; a CUDA build of `torch` makes it fast, and without one it falls back to the CPU.

## Super-resolution (`--sr`)

The English scan is only ~784 px wide, so its lettering is soft next to the Thai art. `--sr MODEL` runs the English pages through an anime super-resolution model first and pastes those pixels instead of Lanczos-upscaled ones:

```bash
python3 -P transplant.py EN_DIR TH_DIR OUT_DIR --sr anime6b
```

Weights download to `~/.cache/mangatransplant/models/` on first use. Only English pages that pair with a Thai page are upscaled, once each, at fp16 on CUDA (CPU fallback). The mask, the alignment and the black-point fix still come from the original English page, so `--debug` overlays and the non-`--sr` output are unchanged.

| `--sr` | model | ~s per English page | peak VRAM |
| --- | --- | --- | --- |
| `anime6b` | RealESRGAN_x4plus_anime_6B | 1.0 | 1.4 GB |
| `animevideov3` | realesr-animevideov3 | 0.2 | 0.1 GB |
| `animesharp` | 4x-AnimeSharp | 2.9 | 1.4 GB |

**Recommended: `anime6b`.** It gives the crispest lettering of the three (fewest mid-grey pixels along the strokes, cleanest thin italic strokes). `animevideov3` is 5x faster and close, `animesharp` is smoother but 3x slower for no visible gain. A `.pth`/`.safetensors` path also works, as long as spandrel can load it.

Super-resolved lettering skips the unsharp mask in `clean_lettering` (the model is already sharp; sharpening it again only rings), and it is warped from a pre-shrunk copy of the 4x page rather than resampled in one Lanczos pass, which is measurably cleaner (no aliasing).

## How it works

1. `mloader` downloads both editions as raw images.
2. Each English page is matched to its Thai page with SIFT features (Thai double-page spreads take two English pages).
3. The alignment is refined with ECC, then both are compared at the English resolution. Spots that differ strongly are lettering; art matches and is left alone.
4. The area around each lettering spot is replaced with the upscaled, sharpened English pixels. With `--sr` those pixels come from an anime super-resolution model instead of Lanczos, and are not sharpened again.
5. Safety net: Google Lens OCRs each finished page (`lens_scan.mjs`). Any line still containing Thai script gets the English pixels pasted over it. Skip with `--no-lens`.

`transplant.py EN_DIR TH_DIR OUT_DIR --debug` runs steps 2-5 on folders you already have and writes mask overlays.

## Limits

- English lettering is upscaled from the low-res scan, so it is softer than the art. `--sr` (above) fixes most of the gap.
- Where the English edition left text untranslated (signs, magazines), the result shows the English edition's version of that spot.
- Only chapters released in both languages can be transplanted.
