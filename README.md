<img src="assets/icon.svg" width="64" height="64" alt="">

# MangaTransplant

MANGA Plus publishes the same chapter in several languages, and the English pages are often the smallest and softest of them. MangaTransplant puts the English lettering onto the sharpest foreign edition: it removes the foreign text, rebuilds the art underneath, and sets the English text again.

![One Piece: ships under a rainbow, before and after](assets/compare_ships.png)

- **Sharp art.** Everything outside the lettering is the foreign print at its full resolution (1444 × 2100 for Kagurabachi, against 784 × 1145 in English).
- **Real type.** Dialogue and narration are set from font outlines fitted to the English scan. They are not enlarged pixels.
- **Real print under the text.** Covered art comes from other language editions of the same page where they show it, and otherwise from matching print on the page.
- **Checked, not assumed.** Every finished page is read again with OCR and compared with the originals. A chapter with a doubtful spot is held back.

## Before and after

Left: the official English page, enlarged to the same size. Right: the result. Click a picture to see it at full size.

![Kagurabachi: a caption over dense hatching](assets/compare_aerial.png)

![Kagurabachi: outlined lettering over a forest](assets/compare_forest.png)

![One Piece: screentone and English effect names beside the Japanese ones](assets/compare_children.png)

![Kagurabachi: fine hatching on a flower](assets/compare_flower.png)

### Whole pages

![A whole One Piece page, before and after](assets/page_onepiece.png)

![A whole Kagurabachi page, before and after](assets/page_kagurabachi.png)

### Where the parts come from

Left: the English edition. Middle: the foreign edition, which has the sharp art. Right: the result, with the English lettering set on that art.

![A smokescreen panel in three versions](assets/compare_smokescreen.png)

![Stone lantern with stippled shading](assets/compare_lantern.png)

![Close-up of a face with lettering over screentone](assets/compare_swordsman.png)

![Narration over line art](assets/compare_caption.png)

![A One Piece panel: English balloon and effect name over the Japanese effect](assets/compare_onepiece.png)

The pictures are from Kagurabachi chapters 140 and 141 and One Piece chapters 1201 and 1202. They are unretouched output of the program. The close-ups are enlarged, and the whole pages are reduced to fit.

## Install

You need Python 3.12 or newer, Node.js, and preferably an NVIDIA card. It also runs without one, more slowly.

```bash
git clone https://github.com/77x7/mangatransplant && cd mangatransplant
npm install                                  # Google Lens OCR
pip install mloader-ng opencv-python numpy scipy pillow fonttools torch
pip install spandrel                         # recommended: better enlarged lettering
```

`gcc` is optional. With it, the slowest loops are compiled on first use; without it, the same work is done by OpenCV.

The chapter's pages are sent to Google Lens to be read. `--no-lens` turns that off, along with the checks that depend on it.

## Use

```bash
python3 mangatransplant.py 100274 --last          # the latest Kagurabachi chapter
python3 mangatransplant.py 100274 -c 139          # one chapter (repeat -c for more)
python3 mangatransplant.py 100274 -b 130 -e 139 --verify
```

The number is the **English** title ID, from `mangaplus.shueisha.co.jp/titles/<id>`. The matching foreign edition is found automatically. The result is a CBZ of lossless PNGs in `./transplanted`.

| Series | Foreign edition used | Why |
|---|---|---|
| Kagurabachi | Portuguese | sharp print, well redrawn sound effects |
| One Piece | French | sharp, true black, keeps the Japanese sound effects |
| Ichi the Witch, Akane-banashi | French | sharp, true black, but redraws the sound effects |
| anything else | Thai | `--source fr\|es\|th\|…` overrides it |

If you already have the page folders:

```bash
python3 transplant.py ENGLISH FOREIGN OUT --src-lang pt --keep-sfx --verify
```

### Setting real type

The second pass replaces the enlarged lettering with type and does the finest art repair. It needs font files, which are not included because most comic fonts are commercial.

```bash
python3 font_library.py FONTS --fetch       # index your fonts, fetch four free ones
python3 retype.py ENGLISH OUT FINAL --source FOREIGN --donor OTHER_EDITION \
  --series Kagurabachi --vector-fonts FONTS.zip --type-model MODEL.pt --font-inventory FONTS/inventory.json
python3 page_gate.py ENGLISH FOREIGN OUT FINAL report.json --donor OTHER_EDITION
```

`page_gate.py` first mends a page which scores 20 or more: it puts the English scan where our print failed, and keeps that only if the page is better afterwards. It exits with 0 for a clean chapter. Otherwise it exits with 3, scores each faulty page from 0 (flawless) to 100 (unusable), and writes a picture of every spot it doubts.

## How it works

1. **Pair** the pages of both editions by their art, then align them to a fraction of a pixel.
2. **Find the lettering**: where the editions differ, where OCR reads text, and where a comic text detector sees it.
3. **Remove the foreign text** and rebuild the art, preferring another edition's print, then matching print from the page, then a small inpainting network guided by the English page.
4. **Set the English text**: choose the font line by line, and fit size, slant, weight and position to the English scan.
5. **Check** every page for leftover text, damaged letters, lost ink, faded screentone and misspelt words.

[docs/pipeline.md](docs/pipeline.md) covers every option, check and report field.

## Speed

A 15-page Kagurabachi chapter takes about 3.5 minutes from download to checked result, using five foreign editions, on a Ryzen 7 5800X with an RTX 3060 Ti. That needs about 13 GB of free memory; with fewer `--workers` it needs less and takes longer.

## Limits

- A chapter must exist in both languages. MANGA Plus only lists the first and the newest chapters of a series.
- It is tuned on a handful of series. Look through the first chapter of a new one before trusting it.
- Small blemishes can remain where text covered detailed art in every edition.
- Colour pages stay as they are in the English edition.

## Tests

```bash
python3 -m unittest
```

## License

The program is under the [MIT License](LICENSE). Two things are not part of it: the Alata font in `models/`, which has [its own license](models/Alata-OFL.txt), and the manga excerpts in `assets/`.

## Legal

This is an unofficial project, not connected to Shueisha or MANGA Plus. It contains no chapters: it works on pages you have access to yourself. The short excerpts above show what the program does, and their rights remain with their authors and publishers. Please support the official releases.
