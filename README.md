<img src="assets/icon.svg" width="64" height="64" alt="">

# MangaTransplant

Takes a high-resolution scan of a MANGA Plus chapter (Thai, French or another edition) and transplants the English lettering onto it.

![English scan (left) vs transplanted result (right)](assets/before_after.png)

## Usage

```bash
npm install                                   # once, for the Google Lens check
python3 -P mangatransplant.py 100274 --last   # latest Kagurabachi chapter
python3 -P mangatransplant.py 100274 -c 139   # one chapter (repeat -c for more)
python3 -P mangatransplant.py 100274 -b 130 -e 139
MT_PAGE_WORKERS=1 python3 -P mangatransplant.py 100274 -b 130 -e 139 --verify -o /path/to/staging
# Replace MANGA Plus English lettering on an existing English TCB scan
python3 -P transplant.py /path/to/mplus /path/to/tcb /path/to/out --replace-english --verify
```

CBZ files contain full-resolution PNGs by default. Explicit `--quality N` selects JPEG for hybrid pages. Copied English pages always stay lossless. PNG inputs are copied directly and JPEG inputs retain their decoded pixels at their original size.

For a library run, use a separate output folder, one page worker on memory-constrained machines, and `--verify`. If OCR fails or detects remaining source lines, the command keeps the chapter's PNGs under `.pages/<title>/<chapter>/`, leaves any existing CBZ untouched, and continues to the next chapter. It exits with an error listing withheld chapters after the batch. OCR can miss visual defects, so keep the original library and spot-check new series before replacing anything.

The argument is the **English** title ID (from `mangaplus.shueisha.co.jp/titles/<id>`). The downloader looks up the source edition automatically using the series preferences in `mangatransplant.py`.

| Series | Source | Why |
|---|---|---|
| Ichi the Witch, Akane-banashi, One Piece | French | sharp, true black, keeps the Japanese sound effects with small labels |
| Kagurabachi | Portuguese | Keep the redrawn Portuguese sound effects and use English dialogue and narration. |
| anything else | Thai | |

For Portuguese Kagurabachi, the standalone downloader enables `--keep-sfx`. When using `transplant.py` directly, pass `--src-lang pt --keep-sfx --verify`. The compositor pairs local labels even when the editions put them on opposite sides of the drawing. It keeps the Portuguese effect and suppresses the paired English label. It can still use an English effect elsewhere on the page.

Verification compares protected effect boxes with the original pixels after level correction, even when the final OCR misses the label. The page report records `checked_effect_boxes` and `suppressed_labels`. An unchanged effect that OCR flagged as leftover text can appear in `retained_effects`. A damaged effect or a detected duplicate triggers an English page fallback. Portuguese runs with `--keep-sfx --verify` also keep the English original when three distinct small labels disagree with OCR and lack a reliable visual check. For dense print with three or more unmeasurable labels below 0.6% of page height per character, a single disagreement on those labels triggers fallback. Unresolved source text still blocks the chapter. OCR can miss stylized lettering.

The Thai edition of Ichi, Akane and One Piece erases the Japanese sound effects and draws large Thai ones; Spanish Ichi and Akane are softer than Thai; French Kagurabachi is the softest. These were measured on the latest chapters. Early chapters that came out in a French volume (Ichi and Akane chapter 1) use the volume's lettering, which redraws the big sound effects in French; there the pipeline pastes the English sound effect over a larger area. `--source es` keeps them intact at a softer resolution. `--source fr|es|th|...` overrides the choice. CBZ files go to `./transplanted` (`-o` to change).

### Requirements

- `mloader` from **mloader-ng** (`pip install mloader-ng`; not the old `mloader` package)
- Python with `opencv-python` and `numpy`
- Node.js (for the Google Lens check)
- Optional, recommended: `pip install --user spandrel` for AI-upscaled lettering. A CUDA build of `torch` makes it fast (~1 s per page); without one it runs on the CPU. Without spandrel, `mangatransplant.py` falls back to plain upscaling; `--no-sr` turns the model off.

## How it works

1. `mloader` downloads both editions as raw images.
2. English pages determine the reading order. SIFT matches must cover the artwork and place it within the source page. A grayscale spread can combine two consecutive English pages only when they match opposite halves at similar scales. An English spread split across two source files stays intact. Unmatched pages, blank spacers and titles without reliable alignment retain their English originals. Source-only pages are omitted.
3. Color detected in either edition bypasses compositing, levels, upscaling and OCR. A color spread retains each English original separately. The detector looks for saturated print on at least 0.1% of the page or a broader wash of muted color. The English originals are also used if the chapter or individual page is below `--min-gain` (default 1.25×).
4. The alignment is refined with ECC, then locally per 128 px tile, so panels the Thai edition shifted by a few pixels still line up.
5. Thai blacks are raised (solid black is ~22, not 0). The chapter's black point is measured against the English pages and fixed with a linear levels curve. `--black N` overrides it, `--no-black-fix` turns it off.
6. Both pages are compared at English resolution. Spots that differ strongly are lettering; art matches and is left alone. Google Lens also reads the English page (upscaled 2x) so every English word is taken whole, even small sound effects on screentone that barely differ from the Thai art (`--no-words` turns this off). A Thai line longer than its English one leaves its last glyphs just outside that mask, so small Thai-only ink blocks within 45 px of it are added too (glyph-sized: panel borders and art are skipped). `--no-stray` turns that off and reproduces the plain mask byte for byte.
7. The area around each lettering spot is replaced with English pixels, upscaled by the `mangajanai` model (or Lanczos plus sharpening without it).
8. Safety net: Google Lens OCRs each finished page (`lens_scan.mjs`). Any line still containing Thai script gets the English pixels pasted over it. For a Latin-script source (French, Spanish) script can't tell it from English, so Lens reads the source pages too: a source line read again at the same spot on the finished page, and not also on the English page, counts as left over. Skip with `--no-lens`. `--verify` OCRs the patched pages once more and prints every Thai line that survived (`verify: page NNN: "<text>" at x,y,w,h`); one-glyph boxes under 20 px are counted as `ignored` because they are usually Lens reading an art shape.

`transplant.py EN_DIR TH_DIR OUT_DIR --debug` runs steps 2-8 on folders you already have and writes mask overlays.
`--replace-english` is for a high-resolution English source such as a TCB scan. It keeps the source artwork,
uses the MANGA Plus English folder as the lettering donor, and verifies the replacement as an English-to-English
operation. Keep high-quality volume editions out of the batch.

With `--replace-english --verify`, a framed logo on the final page anchors protection
for the attached chapter number, scheduling note and angled editorial caption.
The compositor restores the surrounding source texture while keeping clear of both
editions' dialogue. Residual OCR still checks that texture. Only the detected print
itself is exempt. For a recognizable sound label that collides with the print, the
original effect stays in place and `source_effects_at_footer` lists the omitted label.
Overlapping dialogue or a pixel mismatch after cleanup triggers English fallback.
Check `source_badge_intact`, `source_footer_pixels` and `reason` in `verification.json`.
A missing detection or an OCR miss can still require visual review.

When upgrading an existing English archive, the Python helper
`verified_source_replacements(report, english, sources, inserts=())` maps source
page indices to verified output indices. Pass ordered image paths for both editions
and the exact bytes of any reviewed donor front matter as `inserts`. Keep unmapped
source color pages and blank spacers in their original slots. It also keeps the
first illustrated cover when a chapter heading, a reader request and production
credits appear in the expected places. A chapter heading alone is insufficient.
The helper rejects
unverified or reordered story pages, duplicate mappings and color replacements.
Normal CLI output follows the donor's reading order as described above.

## Super-resolution models (`--sr`)

For dark dialogue on light paper, the compositor samples letter edges separately from the contrast curve it learns from the artwork. This keeps antialiasing consistent across pages. When running `transplant.py` without a full-page model, it can use locally cached `animevideov3` weights for these strokes and `mangajanai` for tiny angled print. These crops never trigger a download. Without weights, the compositor uses the aligned English pixels. Set `MT_SMALL_PRINT=0` to disable both crop models. The downloader's `--no-sr` option disables them too.

| `--sr` | model | ~s per English page | peak VRAM |
| --- | --- | --- | --- |
| `mangajanai` (default) | 4x_MangaJaNai_1200p_V1_ESRGAN | 3.0 | 1.4 GB |
| `anime6b` | RealESRGAN_x4plus_anime_6B | 1.0 | 1.4 GB |
| `animevideov3` | realesr-animevideov3 | 0.2 | 0.1 GB |
| `animesharp` | 4x-AnimeSharp | 2.9 | 1.4 GB |

Weights download to `~/.cache/mangatransplant/models/` on first use. `mangajanai` is trained on black-and-white manga and redraws halftone dots; the anime models smooth screentone into flat grey, so they only get flat regions (bubbles). Each chapter's Thai screentone is measured first: on a regular halftone grid (most series) the manga model upscales all lettering and every patch's brightness is matched to the Thai print around it (`--no-tone` turns that off); on random stipple (Kagurabachi) it only gets bubbles, because it turns stipple into fine soft dots. The mask always comes from the original English page, so the model only changes the pasted pixels. Upscaled English lines come out thinner and greyer than the high-res print, and its paper a little grey, so a patch over art reads as faded. Outside the patches both editions show the same art at the same spot; each English grey level's median source value there gives a curve that maps the pasted pixels to the source's ink and paper (`--no-curve` turns it off). It also makes the pasted lettering crisper.

Only the English letters are pasted, not the whole lettering block. Where the source had its own lettering over screentone (a translated sound effect the English edition doesn't have), that area is rebuilt from the source's own print: small squares of nearby source screentone, chosen to continue the pixels around them and to match the English page's tone at that spot, so the grain matches the rest of the page instead of the softer upscaled English screentone. Over a regular dot screen the squares are locked to the screen's own dot grid (found from the print round the hole), so every copied dot lands in phase with its neighbours; where that locked fill would hide other art the hole crosses, the plain rebuild stays (`SY_LOCK=0` turns the lock off). With `--donor DIR` (repeatable) other language editions of the same source chapter are used too: they are printed from the same master art with other lettering, so wherever one shows the art the English page shows under the source's lettering, its real pixels go there instead of a rebuild or the softer English paste. Only donors as sharp as the source (fine-detail ratio ≥ 0.9) are used, never on plain paper and never near their own lettering. Where the English page is the odd one out (a removed credit's ghost, a retouch over a removed sound effect) and two other editions, soft ones included, show what a sharp donor shows at 3 px blur, the donor's print is used there too: every edition letters differently, so agreement is never lettering (`DN_CONS=0` turns this off). Soft editions are still aligned as voters unless three sharp editions exist. `MT_SRCMAP=out.png` writes which tier filled each pixel (donor cyan, network magenta, source squares yellow, English blue). On Kagurabachi 139 a Portuguese donor qualifies; on One Piece 1198 Spanish, Portuguese and Thai do. Before the squares, a guided inpainting network (`ginp.py`, weights in `models/ginp.pt`, needs torch; runs on the GPU when there is one) fills each hole from the English page's shapes and the print round it, its grey level pulled onto the English page's at 3 px blur. Each hole takes the first fill that passes the checks, in this order, ranked on real holes where a donor edition shows the true print (held-out pages, median error vs the real print, 1 px blur / 3 px blur / sharpness): donor art; the network 11.0 / 5.6 / 0.98; the dot-grid-locked or plain squares 28.7 / 9.6 / 1.00; the English page 15.7 / 7.5 / 0.77. The checks: at 2.5 px blur a fill must still show the English art's structure, and must not draw lines the English art lacks beyond what the print round the hole shows over the English page. The network (v8) started as v7, trained on synthetic holes and, half of each batch, on about 4,400 real holes from 22 MANGA Plus series where a sharp donor edition shows the print under the source's lettering (loss counted only there). In 4-fold cross-validation by series it beats the synthetic-only network (v5) on every fold (1 px blur error 10.3 / 9.6 / 10.2 / 9.9 vs 11.3 / 11.3 / 11.2 / 11.4), and through the checks on the held-out Kagurabachi 139 / One Piece 1198 holes 12.9 vs 14.5, closer to the print on 16 of 26 holes and 106 of 173 lettering areas; it is a little softer (sharpness 0.87 vs 0.92 of the print). v8 is v7 plus 20k steps at 70% real holes, scored only on art: bubble insides, captions and spots where the donor and English pages letter differently are left out, and the owner's Japanese volume prints serve as extra donors. On 589 art holes from chapters neither network saw it is closer to the print (1 px blur error 9.06 vs 9.21, local spectrum error 5.32 vs 5.46, better on 5 of 8 series); through the whole pipeline on Kagurabachi 139 / One Piece 1198 the pages barely change (5,500 pixels differ by more than 40 grey levels over 29 pages). Known weak spot: where the English edition painted over a removed sound effect, the network sharpens that retouch's soft blobs into clumps. The network also takes the art the English page would otherwise be pasted over (line art, the English edition's retouches over removed sound effects), except bubbles, solid ink or paper and anything within 6 px of an English letter: on real lettering areas scored against donor print it beats the English paste there too (1 px blur error 11.0 vs 17.5). `SY_MODEL_KEEP=` turns only that off. Big areas are filled in tiles of at most 512 px (`SY_MODEL_TILE`) so GPU memory stays bounded. `SY_MODEL=` turns the network off. Plain paper, solid ink and clean line art are pasted from the English page as before, and a source glyph sitting on plain paper (a bubble) just gets the English page. Lens reads the source page too, so its lines join the mask even where they differ little from the art. `--no-rebuild` brings back the old whole-block paste. The English "To be continued!" plate on the last page is left out, unless the source prints its own end line under it (French "À suivre !"), which the plate then still covers.

## Testing

`python3 -P batch_test.py --count 30` downloads chapter 1 of each series (then chapter 2, 3, ...), runs the pipeline and writes `batch_out/report.md` plus a contact sheet of mask overlays per chapter. It never picks recent chapters. Every chapter runs with `--verify`: the report's "Thai left" column counts the Thai lines still on the patched pages, each one is cropped to `<chapter>/verify_NNN_K.png`, and they are listed under "Remaining Thai" with a verdict column. `--sr MODEL` passes a super-resolution model through to `transplant.py`.

## Limits

- Where the English edition left text untranslated (signs, magazines), the result shows the English edition's version of that spot.
- The standard output keeps unmatched English pages and omits source-only inserts.
- Only chapters released in both languages can be transplanted.

### Full-resolution visual verification

The `--verify` option now runs an independent quality pass after compositing and before a CBZ is accepted. For each editable English line it compares final pixels with a frozen, pre-cleanup English warp. It measures connected glyph joins, missing ink and counters, stroke weight, edge sharpness, and the white outline around letters. It also compares the finished page with the aligned source outside lettering, checking protected regions, local artwork shifts, and screentone loss. English OCR reads are compared with a fresh OCR pass on the hybrid page. These checks are independent of the compositor's lettering mask and are recorded in `verification.json` beside the PNG pages.

The verifier also checks spaces between English letters for isolated dark fragments on light paper. It compares each mark with the aligned English image so that original punctuation stays intact. It limits repairs to the lettering mask and leaves protected areas alone.

OCR sometimes reads cropped artwork as a single letter. The verifier records
`edge artwork` when an isolated character lies against the page edge on dense ink
that still matches the source. Words, standalone “I” and “A”, and interior lettering
remain eligible for the normal checks.

The `paper_haze` check looks for gray patches created by the inpainting or
texture pass. A repair requires evidence of light paper in both originals.
It uses the aligned English image within the editable area, protects dark
strokes and runs before the lettering checks. Real screentone and faint
linework can still be hard to distinguish, especially on complex backgrounds.

For same-language replacements, `lost_screen` detects areas where a uniform
field of printed dots became pale and lost contrast. It follows the damaged
area back to intact printing and restores the original pixels. Both editions'
text boxes and newly drawn solid strokes block restoration. The final OCR
pass checks the result again.

For a failed line the verifier tries a mild native-pixel correction and then the original aligned English pixels. It runs the checks again after each repair. If a page still fails, or if source-language text remains after the residue pass, the complete English page replaces that hybrid page. Spread fallbacks are expanded in reading order before the archive is written. A failed OCR pass withholds the CBZ and keeps the PNGs for review. Every source-text fallback is recorded in `verification.json`.

Lines over textured art, retained effects, excluded end plates, and other regions where a reliable reference cannot be isolated are reported as skipped. OCR disagreements are warnings in the JSON report and do not trigger destructive changes by themselves. The verifier is conservative and does not prove that every artistic difference is correct. Keep the source library and review warnings when introducing a new series.
