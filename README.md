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

Requires `mloader` from **mloader-ng** (`pip install mloader-ng`; not the old `mloader` package), Python with `opencv-python` + `numpy`, and Node.js.

## How it works

1. `mloader` downloads both editions as raw images.
2. Each English page is matched to its Thai page with SIFT features (Thai double-page spreads take two English pages).
3. The alignment is refined with ECC, then both are compared at the English resolution. Spots that differ strongly are lettering; art matches and is left alone.
4. The area around each lettering spot is replaced with the upscaled, sharpened English pixels.
5. Safety net: Google Lens OCRs each finished page (`lens_scan.mjs`). Any line still containing Thai script gets the English pixels pasted over it. Skip with `--no-lens`.

`transplant.py EN_DIR TH_DIR OUT_DIR --debug` runs steps 2-5 on folders you already have and writes mask overlays.

## Limits

- English lettering is upscaled from the low-res scan, so it is softer than the art.
- Where the English edition left text untranslated (signs, magazines), the result shows the English edition's version of that spot.
- Only chapters released in both languages can be transplanted.
