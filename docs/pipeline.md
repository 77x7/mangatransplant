# How the pipeline works, in detail

Every option, check and report field. The [README](../README.md) has the short version.

## Usage

```bash
npm install                                   # once, for the Google Lens check
python3 src/transplant.py ENGLISH FOREIGN OUT --src-lang pt --keep-sfx --verify   # page folders of one chapter
python3 src/pack_cbz.py OUT chapter.cbz
# Replace MANGA Plus English lettering on an existing English scan
python3 src/transplant.py /path/to/mplus /path/to/tcb /path/to/out --replace-english --verify
```

Get the pages with [mloader-ng](https://pypi.org/project/mloader-ng/) (`--raw --chapter-subdir`), one folder for each edition of the chapter. This program does not download chapters.

The pages are full-resolution PNGs. Copied English pages always stay lossless: PNG inputs are copied directly and JPEG inputs retain their decoded pixels at their original size.

Use a separate output folder, one page worker (`MT_PAGE_WORKERS=1`) on memory-constrained machines, and `--verify`. If OCR fails or detects remaining source lines, the command says so and exits without a verified chapter. OCR can miss visual defects, so keep the originals and spot-check new series before replacing anything.

These foreign editions work best:

| Series | Source | Why |
|---|---|---|
| Ichi the Witch, Akane-banashi, One Piece | French | sharp, true black, keeps the Japanese sound effects with small labels |
| Kagurabachi | Portuguese | Keep the redrawn Portuguese sound effects and use English dialogue and narration. |
| anything else | Thai | |

For Portuguese Kagurabachi, pass `--src-lang pt --keep-sfx --verify`. The compositor pairs local labels even when the editions put them on opposite sides of the drawing. It keeps the Portuguese effect and suppresses the paired English label. It can still use an English effect elsewhere on the page.

Verification checks the protected effect pixels against the level-corrected source, including labels that final OCR missed. Each page records `checked_effect_boxes` and `suppressed_labels` when applicable. An unchanged effect flagged by OCR as leftover text may appear in `retained_effects`. Overlapping OCR tiles can produce several reads of one effect.

Portuguese runs with `--keep-sfx --verify` keep English colour pages. A damaged effect, a detected duplicate, unresolved dialogue, unreliable small print or a non-colour fallback blocks the chapter. The affected PNG moves to `held/` for review. A failed composite retains its source dimensions there. `verification.json` lists zero-based `held_pages` and a `review_file` for each. The numbered output is incomplete until these issues are resolved.

The Thai edition of Ichi, Akane and One Piece erases the Japanese sound effects and draws large Thai ones; Spanish Ichi and Akane are softer than Thai; French Kagurabachi is the softest. These were measured on the latest chapters. Early chapters that came out in a French volume (Ichi and Akane chapter 1) use the volume's lettering, which redraws the big sound effects in French; there the pipeline pastes the English sound effect over a larger area. `--source es` keeps them intact at a softer resolution. `--source fr|es|th|...` overrides the choice. CBZ files go to `./transplanted` (`-o` to change).

### Staging with comic vision

For verified Portuguese Kagurabachi runs, both entry points accept `--comic-vision DIR`. The directory must contain `config.json` and `model.safetensors` from [ogkalu's comic detector](https://huggingface.co/ogkalu/comic-text-and-bubble-detector/tree/16e8a622f91fabc6b5b65c96d32d1183f8843546). Install PyTorch and Transformers with RT-DETRv2 support. The detector uses local weights, batches up to four views on CUDA in FP16, and falls back to CPU in FP32. It caches detections in a writable sibling directory named `vision-cache`. Use a fresh output directory for each experiment.

```bash
MT_PAGE_WORKERS=1 MT_REFINE_WORKERS=1 python3 src/transplant.py en pt staging \
  --src-lang pt --keep-sfx --verify --comic-vision /path/to/detector \
  --sr animevideov3 --donor th --donor es --donor id
```

Supply one `--donor` per available alternate edition of the same chapter. For exposed backgrounds, the compositor matches donor brightness and fine detail to the Portuguese print and requires two registered editions to agree with the English guide. Coarse fills behind shorter captions and gray washes on white paper also trigger a search for matching print. Those signals alone cannot trigger synthetic fills. The paper cleaner preserves corroborated ink. The final audit still checks it. Remaining smooth areas can use a fitted dot grid, local samples for irregular stipple, or the guided image model in `src/models/ginp.pt` when available. Small gaps in irregular stipple can use complete samples from corroborated areas of the same print. Where hatching is still faded, the compositor compares stroke direction in the original English guide and the super-resolved guide, then blends matching strokes outside protected lettering. A contrast pass concentrates softened ink on existing strokes while checking the local tone against the native guide. It can make one more pass over remaining washed-out areas. Missing references reduce the repair options.

Digital volumes, such as the Japanese ones, often print shading as smooth grey. Before such an edition lends its art, `other_editions.py` turns that grey back into dots: it reads the dot grid of the source around each place, and learns from art both editions show what the source prints for each grey. Panels which the volume places elsewhere are moved to where the source has them. Grey without a readable grid, and drawings which fit nowhere, are not borrowed.

What no edition shows comes from the English scan. `english_print.py` first enlarges that scan with the 4x MangaJaNai model, which gives it sharp lines and real dots, so it does not stand out among print. This needs a graphics card, and the model file in `~/.cache/mangatransplant/models` (`--sr mangajanai` fetches it once). Without them the plain scan is used. The enlarged pages are kept in `~/.cache/mangatransplant/enlarged`.

`label_type.py` sets the small English names of effects. They are printed letters too, but tilted, often with a keyline and sometimes white. Each one is turned level, fitted like a line of dialogue and turned back, with its keyline as wide as English has it. A label which no font fits comes from the enlarged scan.

`best_of.py` compares a new version of a finished page with an earlier one, spot by spot, and keeps whichever is closer to English in what it shows and to the foreign print in how it is drawn.

The pre-blend pass builds a grayscale background from locally matched, text-masked editions, including areas already filled by the eraser. It requires agreement on both detail and brightness. Contours from the aligned English print protect counters, punctuation and observed white borders. After background reconstruction, a second comparison checks whether print intruded into those shapes. Reverse lettering on dark fields bypasses this dark-letter recovery. The report records the pre-blend counts in `master` and the final correction count in `recovered_type`. Counts are pixel operations and can include overlapping OCR detections.

On solid black panels, the compositor checks just beyond each recognized outlined caption for partially printed groups that OCR missed. It requires a matching baseline, multiple enclosed shapes, a blank source patch and surviving English strokes. It skips protected pixels, conflicting artwork and wholly absent groups. Recovered groups use the aligned English pixels at output resolution. The final PNG must match the digest in `comic_vision.outlined_extensions` or strict verification holds the page.

For a damaged title with a single continuous white outline, the same black-panel check follows the outline beyond the OCR box. It requires several enclosed letter shapes and rejects conflicts with protected art or previously fitted lettering. A symmetric contrast adjustment keeps each pixel on its original side of the English ink threshold. The final digest is recorded under `comic_vision.outlined_titles`.

For damaged upright balloons, the renderer looks for a closed area of English paper near OCR, even if OCR combined the balloon with an adjacent line. Two distinct registered editions must agree on its shape and the interrupted border. The renderer uses the English scan for the paper and restores Portuguese linework and screentone only where corroborated. It skips protected balloons and does not copy lettering from the other editions. The recovery report counts selected pixels under `balloon_frames`.

The redraw selector considers suppressed English labels paired with retained effects. It requires comparable size, substantial ink, empty paper around both versions, and separation from captions and other effects. An accepted replacement gets an independent pixel digest check on the final image. Integrated effects and small glosses keep their Portuguese redraw. The `redraws` list covers geometrically matched candidates only.

After the initial blend, `print_recovery.py` checks narrow framed lettering and changed print around captions. It uses the source page to locate intact paper and borders. It can reopen a detector margin when a registered alternate print matches the fine pattern in the aligned English guide. It requires local agreement and a nearby valid region. This single-edition path is less conservative than the two-edition pre-blend pass. It carries some risk where multiple editions share lettering. The check preserves sharp strokes and restores the earlier high-resolution composite in areas where the new pass produces substantial measured texture loss. The final PNG audit runs independently with its usual thresholds.

The `comic_vision.recovery` record includes frame coverage, keyline corrections, alternate print, texture and phase candidates, preserved stroke pixels and reverted changes. Counts describe operations at different stages and may overlap. On pages without donors, a measured dot lattice or nearby samples of similar irregular grain can provide detail. Do not treat a lack of warnings as proof that a redraw is faithful.

For a single unmatched title card between well-registered pages, the compositor can also use a native Latin logo from an alternate edition. All three cards must have blank margins. The alternate edition must match both adjacent English pages, pass the resolution requirement and have the same long uppercase title as the English card. The output keeps the Portuguese page dimensions. The report records the donor path and checks the decoded result against a pixel digest.

The source and final OCR passes can split a repeated effect into different words. Matching reads require local evidence and unchanged print. Late OCR repairs skip boxes crossing retained effects so that unresolved conflicts go to verification. A clipped block of small print can be reframed inside corresponding vertical rules when the two editions share a paper boundary. If a larger printing appears elsewhere in the same English chapter, three matching text anchors, a constrained affine fit and local pixel correlations are required before using it. The final check uses the original English pixels and compares OCR against the larger printing where line positions, sizes and prefixes agree. Unreadable small print can still block publication.

The [RT-DETRv2](https://arxiv.org/abs/2407.17140) detector finds text and balloons in overlapping views. Pixel differences isolate individual additions and nearby redraws. The model does not read words or identify matching sounds by meaning. A separate check examines the final pixels for isolated annotations near retained strokes and loss of fine texture outside English line boxes. The texture check also helps select areas to repair. It can mistake legitimate changes in the print for damage and can miss flaws beneath lettering.

The caption pass in `caption_layers.py` starts from the provisional composite. It splits ink and the white keyline from exposed background and uses the native English scan to distinguish dark artwork connected to the margin from outlined type. Registered donor pages are checked for their own text and keylines. The background pass requires two agreeing references before it accepts donor print. It can also restore solid paper, continue a measured screen or bridge a short ink stroke with support at both ends. The guided model only gets unresolved complex gaps after these checks. The final blend preserves the foreground samples. The page report records additional counts under `comic_vision.layers`.

The final inspection includes a patch classifier in `src/models/caption_quality.pt`. It checks changed regions near printed captions in batches on the detector's device. A high score adds a review warning. It cannot clear another check or edit an image. The score is a ranking signal, not a probability of visible damage. In particular, antialiased type, deliberate blur and legitimate changes in halftone can trigger review. Small damaged regions and backgrounds inside a line box can still escape the candidate filter.

For a separate real-print experiment run `python src/real_print.py manifest.json tiles.npz`, then `python tools/calibrate_print.py tiles.npz scores.json`. The manifest contains a detector directory in `detector`, an optional `min_loss` pixel count (48 for the staged experiment), and a `chapters` array. Each entry has a numeric chapter directory in `root` with language subdirectories and a staged render directory in `baseline`. Use a new destination stem when changing the data or thresholds because collection resumes from per-chapter checkpoints. Two registered prints supply weak labels for detail loss and matched repair controls. The ranking head fits chapters 137–139, calibrates on 140 and evaluates 141–143. These crops overlap and some chapters may supply no qualifying examples. The optional `src/models/real_print.json` only annotates classifier warnings. Its sensitivity on this sample is too low for automatic approval.

For a like-for-like comparison of two sets of renders, run `python tools/check_print_pairs.py tiles.npz baseline.json candidate.json`. Each JSON file is a list of objects with numeric `chapter` and render `folder` fields. Supply the same chapters, page order, geometry and pixel coordinates. Use the same donor-labelled archive for both runs. The comparison merges duplicate pixels in overlapping crops, excludes conflicting witnesses, and reports mean absolute differences on the remaining pixels. These estimates measure agreement with the donors and cannot establish visual quality on unseen regions or pages without reference artwork.

To benchmark the detector, run `python tools/benchmark_print.py manifest.json results.json new_weights.pt`. Use a separate output path for experiments. The manifest contains `train` and `test` arrays of chapter directories with JPEG pages. Keep chapters disjoint. Optional `reviewed` entries give a training `chapter`, `file` and `centers` array of [x, y] defect positions. Optional `controls` entries give a training `chapter` and its staging `report` path. The benchmark measures blur, block artifacts and fading on printed tiles. The reconstruction experiment tests the ideal case of two aligned, recompressed references. It does not measure registration failures, missing art or chapter-wide accuracy. Compare native crops and the separate glyph, spacing and outline checks before releasing any chapter.

Inspect each page's `comic_vision` record in `verification.json` for removed annotations, reference count, pixels used by each method, and warnings. Larger unresolved losses and suspected duplicates place the page on hold. Review warnings before promoting a chapter.

The reconstruction design draws on [multi-frame alignment and fusion](https://arxiv.org/abs/1905.03277) and [Fourier convolution for inpainting](https://arxiv.org/abs/2109.07161). The local guided model uses its own weights. The checks measure image structure and local contrast, without a learned perceptual score.

### Experimental dialogue typesetting

Run `python src/font_library.py /path/to/font-library --fetch` to fetch the four public archives for Anime Ace (2001), Back Issues BB, Brendohand and In-House Edition. Keep the original archives for their use terms. Add licensed ZIP, TTF and OTF files under `archives/` and rerun without `--fetch` for offline indexing. The tool validates each face, deduplicates by content and writes `inventory.json` with local paths. No system installation is needed.

Both entry points accept `--vector-fonts FILE` with verified Portuguese comic vision. For a single face, select a TTF or OTF path from the inventory and omit `--type-model`. Use Pillow with libraqm enabled. The renderer shapes whole words with native kerning and ligatures. By default it searches the selected family only.

Add `--font-inventory /path/to/font-library/inventory.json` to enable per-line font selection. The selected archive stays the baseline. Its trained model applies only to that archive. For lines of four or more letters, the renderer compares the aligned English scan with rough templates from the local inventory and fits the first five candidates with full shaping. When one closely matches the scan, it also checks other styles of that family. Only inventory candidates that pass the output checks compete for the winning margin. A rejected candidate records its reason under `search.candidates[].rejected` when it passes the shape check but fails the output checks. It preserves series preferences and only considers faces with lowercase proportions for mixed-case narration. An inventory candidate needs a score of at least 0.965, a lead of 0.008 over another viable fit when present, and ink weight within 10% of the source. The normal component, neighbour, mask and final integrity checks still apply. An unsafe switch falls back to the baseline or leaves the scanned lettering. If neither the baseline nor a strong inventory fit is usable, a second pass tests wider word spacing and, for faces without kerning or shaping tables, positive letter spacing. This pass requires a score of at least 0.975. In both directions, the shape check rejects contiguous missing or invented strokes that could otherwise disappear into the area allowance for several touching letters. It preserves the margin between competing faces and never resolves an existing close tie by changing spacing. Inspect each line’s `search` record for shortlisted fits, scores and rejection reasons. Scores measure pixel similarity and cannot establish the original font’s identity.

A line which passes but scores below 0.985 is fitted again with the other forms of its letters, the other styles of its family and slightly different boxes. A clear gain which passes the same output checks replaces the first fit.

Inventory mode also retries unresolved uppercase dialogue using nearby high-confidence matches. At least two aligned neighbours and two thirds of the votes must agree on a family. The retry compares styles independently for each line. Smaller or tilted asides, separate columns and text across a horizontal rule do not contribute votes. New matches cannot vote in the same pass. A narrow vertical balloon can prompt a separate check for a missing row if the surrounding lines establish the spacing and the OCR contains an intact word. Inspect `block_family`, `block_votes` and `split_from` in the report.

For tilted asides, include the CC Scoundrel Bold OTF in the local font inventory and install SciPy in the rendering environment. The renderer uses the OCR polygon to position each line and fits the full outline against the English scan, estimating stroke thickness and blur separately. It requires another matching row at a compatible angle, at least 0.965 similarity, ink weight within 10% of the guide, and clear space around the lettering. Protected pixels and prior fits are excluded. Look for `search.decision` equal to `tilted`, then check `accepted`, `reason` and `intact`. Overlapping OCR reads of the same printed line can have different outcomes. Set `MT_TEST_SCOUNDREL` to the OTF path to exercise both slants in the test suite.

For mixed emphasis, two to five uppercase words with distinct letter components can be fitted separately within one family. Every word and the assembled line must pass before any pixels change. Inspect `runs` when `search.decision` is `words`. An underweight baseline can also trigger a style retry (`emphasis`) that must improve both shape and ink weight. These retries require at least 0.975 similarity and ink weight within 10% of the scan.

If a horizontal uppercase line still fails, inventory mode can retry individual words at visible gaps within the likely family. Each replacement needs at least 0.97 similarity (0.98 for two letters), clear separation from competing styles, and passing stroke, weight, neighbour and protection checks. Small antialiasing differences are allowed only after checking that components and enclosed spaces survive. The word pass leaves trailing punctuation for a separate outline check. To combine fitted and scanned words, the original line needs at least 0.94 similarity, the selected style must agree with the line, and edge strengths must be comparable. The complete result must pass the lettering checks before any change is applied. Look for `search.decision` equal to `word-retry`. The `runs` list identifies each word as `outline` or `scan`, and `partial` indicates that at least one word stayed in the scan.

For unresolved capitals with a likely face, the cluster retry checks the photographed position of each glyph, including at most one unambiguously wide pair. Every cluster needs at least 0.965 similarity and the assembled run needs 0.975. A leading number with thousands separators also requires a family consensus from nearby lines, a visible gap and an individual fit for each digit and comma. In the report, `search.decision` is `clusters` and `fitted_text` specifies exactly which part was redrawn. The OCR text can include other words that this fit did not change.

With inventory search enabled, unresolved horizontal capitals get a further outline fit. The renderer tries the primary font, styles from the supported dialogue family and faces backed by two distinct neighbouring lines. For words with at least four letters it can also try an inventory face with whole-word similarity of at least 0.96 and a lead of at least 0.008. It tests each proposal on a separate copy and leaves competing fits within 0.008 unresolved. This pass estimates slant, thickness and blur, then adjusts the outlines by up to 0.85 pixel locally. It checks the full rendered line against the English guide and excludes protected pixels. A line may use the style of two agreeing neighbours if its word spacing prevents a confident initial fit. Look for `search.decision` equal to `outline-retry`. `fitted_text` records the letters attempted separately from punctuation. A recognisable mark needs a corresponding visible shape in the guide before the renderer fits it in the selected face. An internal comma, hyphen or ellipsis requires an unambiguous gap between matching letter components. `fitted_marks` records marks added by that step. Punctuation already included in a whole-line fit stays with the original fit.

Check `unfitted_components` and `comic_vision.lettering_coverage.unresolved` separately from the integrity result. A component can be part of the artwork. A zero count covers only detected components in that sample, so it cannot certify a full transcript or prove that every instance of the font was found. Some lines have multiple overlapping reads. For a tall white redraw on black beside translated dialogue, `reverse_effects` records original print restored after detecting an overlapping English label. The verifier compares the protected region against the levelled source in all three channels. The compositor follows connected white strokes across the provisional boundary until they meet the caption rim or reach the distance limit. The report records the added area in `extended_pixels`. A separate check looks one pixel beyond the protected region for bright source strokes lost against a dark English background. Any positive `clipped_effect_pixels` count fails verification. This check cannot detect a disconnected fragment farther away.

When multiple letters touch in the English scan, `type_clusters.py` scores ordered groups of up to three printed capitals per connected component. Repeated short labels can use the local font inventory. The report distinguishes `joined` and `repeated` fits. Narrow mixed-case narration with a matching neighbouring line can use [Alata Regular](https://github.com/google/fonts/tree/main/ofl/alata) under the [SIL Open Font License](src/models/Alata-OFL.txt). The report marks this substitute with `approximate_face` and `search.decision` set to `condensed`. A fitted outline establishes visual similarity only. It cannot establish which font the publisher used.

The Portuguese staging pass checks for repeated vertical redraws and records them under `vertical_redraws`. For a dark end plate it can use a registered edition with unobstructed through-lines, matching edges and no detected type. The verifier checks the final `donor_footer` digest. If no donor qualifies, the existing footer fallback remains active. `print_details` reports restoration of hatching, fitted screen dots and print supported by a second edition. Check these areas visually, especially when several editions cover the same art with text.

`print_mosaic.py` rebuilds the art around English lettering. Outside the letters and their white keyline, each pixel comes from an edition that shows bare art there, and the English page must agree with it at low resolution. Areas and edition counts are recorded under `print_mosaic`. Where every edition has text, the earlier reconstruction stays.

`block_type.py` runs after the letter-by-letter fitters. It fits whole words, so touching or faint letters no longer force a line back to the scan. One face has to explain every line of a dialogue block. It also adds scanned punctuation and dots that OCR missed. Mixed-case narration uses the face named under `captions` in the font inventory (Tw Cen MT Std Medium Cond for Kagurabachi, a commercial font kept out of this repository). Without one it falls back to Alata, an approximate face. Readings are checked against `src/models/words.txt.gz` (ENABLE, public domain) so art in a word gap cannot be typeset as a letter. The printed shape, not OCR, decides between a period and a comma.

`margin_repair.py` works on the wide safety margin around sound effects. It restores clipped English letters, opens leftover source dialogue for repair, clears bare paper and solid black, and finds rows of lettering that OCR missed. A missed row is only typeset when it reads as ordinary words, otherwise the scan stays.

`title_logo.py` finds the English series logo by its shape beside the author's line, prints it, and removes the logo of the source edition. A logo in shades of grey is found as one wide patch of middle tones which the source lacks. It is printed from the English scan, because no dot screen and no other edition shows those shades. `page_audit.py` compares every finished page with the English page, mends spots that disagree from other editions, and holds a page whose remaining difference is large.

`second_reader.py` reads each English line with Tesseract before it can be typeset. If two passes agree on a different, sensible reading, the line stays a scan and is listed as `disputed reading`. This catches some transcription errors, not all: about a third of planted one-letter real-word errors on chapter 137, with no false alarms on 387 lines. Typeset text still needs to be read.

`letter_check.py` compares every typeset letter with the English scan, as part of `page_gate.py`. It reports a letter that another letter would explain better (`wrong letter`) and a line whose shapes do not match its font (`wrong font`). Both count against the page. It found 64 of 76 planted one-letter errors on chapter 143, with no false alarms on the clean pages.

Kagurabachi dialogue uses two similar families, CC Meanwhile and CC Grim N Gritty. `dialogue` in the font inventory lists the families per series, and `block_type.choose_families` picks one per balloon from whole words, before any letter may be adjusted. Commercial fonts stay out of this repository. An inventory family that is only another cut of the primary font is ignored unless it is listed there.

The narration face is set per series under `captions` in the font inventory. Both passes make several pages at once, as many as the free memory allows. In the first one only the main process uses the graphics card, and answers its page workers. The innermost loops are in `native.c`, which `native.py` compiles on first use with `cc`. Without a compiler, or with `MT_NATIVE=0`, the same is done in Python and takes longer. The passes stop when other programs need the memory, and the next run continues with the first unfinished page. `page_gate.py` judges the finished pages.

Each page gets a score from 0 (no visible fault) to 100 (unusable), from `final_check.score`. A fault in the art counts by its size and contrast, so a speck costs about 5 and a cut stroke of a large letter about 20. Missing, foreign or wrong words cost 30 and more. The faults of a page are added as squares, so the worst one decides and many faint ones do not add up to a bad page. From `BAD_PAGE` (20) on, `mending.py` puts the English scan where our print failed, and the page is judged again. The result is kept if it scores better. Only a page which then still has `UNUSABLE` (50) or more stays English in the library, because one soft page between sharp ones stands out more than a small flaw. This is allowed for two pages of a chapter; with more, the chapter is held. Pages the first pass withheld are judged the same way. One which cannot be judged counts as 100.

`mixed_art.py` looks for pictures which the editions print differently, such as one on a screen whose scan lines moved. Cleaned piece by piece, such a picture agrees with neither edition. `retype.py` then takes the whole picture from English, and `page_gate.py` reports what is still mixed as `garbled art`.

For remaining uppercase lines, `comic_vision.scan_contours` lists repairs using aligned English ink. The renderer isolates letter-sized components, restores strokes with a contrast curve that preserves the English threshold mask, and clears intrusions in the adjacent light keyline. These edits do not retype OCR output. `lettering_coverage` counts fits and contour repairs separately. Ten or more attempts without a fit trigger a review warning. Duplicate OCR boxes can generate multiple attempts and missed text can escape the counts. A verified chapter can still have visibly uneven lettering.

If ordinary glyph detection fails on textured art, inventory mode can isolate white-rimmed capitals. It requires at least four capitals and a separate component for each visible character. A failed fit can also retry spacing around a single internal apostrophe if the scan shows a distinct raised mark. Both retries require at least 0.975 similarity and ink weight within 10% of the scan. Look for `isolated_letters` and nonzero `apostrophe_gap` in the line report. Background dots outside the lettering are left in place.

When an ordinary fit fails the component check for a single word of at least five capitals, inventory mode can retry after isolating small disconnected fragments. Accepted lettering takes priority. The retry cannot edit the fragments and must pass the original and isolated masks independently, including the stricter 0.975 similarity and 10% ink weight limits. The report includes `preserved_fragments` and `metrics.original_mask` for these fits. The retry also supports uppercase lines with at least five letters and a single final period. The period must match an isolated dark dot with a white rim near the baseline. Ambiguous trailing marks, including possible ellipses, prevent the retry.

For multi-style fitting and training, use a local CC Meanwhile archive (Regular, Italic and Bold Italic) or CC Wild Words archive (Roman, Italic and Bold Italic) with the original TTF filenames at its root. Any other archive works too if it holds the Regular, Italic and Bold Italic of one family. The Meanwhile Uncial face is excluded. Install Pillow and fonttools. The fonts stay in memory. To train and use the optional PyTorch style estimator, run

```bash
python tools/train_vector_type.py "$FONT_ZIP" /path/to/style.pt
python src/transplant.py en pt fresh-staging --strict-chapter --src-lang pt \
  --keep-sfx --comic-vision /path/to/detector --sr animevideov3 \
  --vector-fonts "$FONT_ZIP" --type-model /path/to/style.pt --type-series Kagurabachi
```

The network predicts font style and blur from synthetic samples. It uses CUDA when available. The weights are tied to the font files. Without weights, the fitter starts with the regular face and a default blur estimate. It uses existing OCR for the wording and compares rendered outlines to the aligned English scan. The baseline supports uppercase lines without digits. Inventory search can also test mixed-case narration with at least three lowercase letters. Both paths require agreement with the original scan. Rejected lines keep the scanned lettering. Near accepted lines, soft glyphs on white paper can receive a symmetric contrast adjustment after checks for protected pixels, stroke weight, merges and missing ink. The adjustment preserves the exact black and white mask at the 128 threshold. Sound effects and protected areas remain excluded. The feature is off by default.

With `--vector-fonts`, the renderer infers the series from the first English page filename. Use `--type-series` to supply the audit title when page names contain only numbers. Profiles in `src/models/letterforms.json` are keyed by normalized series name and the SHA-256 of each individual face. Rebuild with `python tools/build_form_profiles.py /path/to/font-library src/models/letterforms.json` using the same inventory and its matching `usage/form_votes.csv`. A preference needs at least 20 observations with 70% agreement. Counts exclude adjacent repeats and I. These are empirical preferences from sampled editions and may change across releases.

The preferred case selects an outline set while preserving the OCR transcript. In fonts with two capital alphabets the lowercase keys still print capitals. If evidence is insufficient, the fitter can compare both runs for supported archives or all-caps faces with a known series name. It leaves repeated letters to the font and keeps their relative positions fixed during alignment. An individual exception needs a local match improvement of at least 0.035 and a better overall fit. Adjusted spacing is checked against the source before compositing. A wider OCR reading can disqualify a shorter fragment even when the longer text has no matching outline. For example, if the same word is detected twice as `GIY` and `GIYUZ`, neither reading is reliable enough to retype the prefix on its own.

The renderer records scanned dialogue contrast adjustments under `scan_edges` separately from accepted font fits. For mixed-case narration, `pages[].comic_vision.scan_captions` records contrast edits to isolated glyphs with light rims. This pass requires neighbouring lines and excludes protected pixels, sound effects and accepted font crops. Both adjustments leave the original letter positions and threshold mask intact.

Inspect `pages[].comic_vision.vector_type` in `verification.json`. The records cover attempted fits. `text` is the OCR reading and `glyphs` gives the text sent to the shaping engine. `preference` shows the audit support, `override_positions` records zero-based exceptions, and `shaping` identifies the rendering method. A failed fit that includes an ellipsis can still leave a complete word eligible for a separate fit. The dots stay in the scan unless a separate punctuation fit succeeds. Paper cleanup excludes the entire padded crop of each accepted line, including its antialiased edges. Lettering checks still run inside that crop. When a preferred form fails after alignment, the fitter can retry a single alternate letter if the reference and rendering each have one isolated component per character. It compares both forms at the original fit’s measured blur and requires better agreement on the disputed stroke, the whole letter and the complete line. The zero-based `stroke_override` records this retry when selected. It excludes repeated forms, the letter I and ambiguous conflicts. The `intact` flag compares each accepted line’s padded crop to the decoded final PNG after repairs. Any difference fails verification and strict mode holds that page for inspection. A change in a neighbouring line can also affect the padded crop. Neither a successful fit nor chapter verification guarantees correct OCR. Set `MT_TEST_FONT_ZIP` for Wild Words and `MT_TEST_MEANWHILE_ZIP` for Meanwhile to exercise the local archives in `python -m unittest test_vector_type`.

Before blending, the caption pass checks for small holes in the opacity mask inside a selected English line on light paper. These gaps can expose fragments of the other edition through a letter. It requires a closed boundary, aligned English strokes and an unprotected patch. It restores the original English antialiasing across the affected glyph. The `comic_vision.master` entries report the covered area as `sealed`, including the surrounding edge pixels.

For caption backgrounds, inspect `pages[].comic_vision.recovery` in the verification report. The counters describe intermediate decisions and can overlap. They do not certify final pixels. The texture check can revert a patch.

- `native_grain` counts source stipple retained after the ridge check. The English scan must support the local dot pattern and density.
- `native_lines` counts original source pixels retained after a registered alternate edition confirms the same detail in an area clear of its lettering. The English scan must agree at its lower resolution.
- `aligned_detail` counts sharper alternate pixels selected by local pattern correlation and contrast after tone calibration. Candidates must pass the registration and text masks.
- `rules` counts repairs to long horizontal or vertical strokes. A narrow dark path must be visible in the English scan for at least 39 pixels with light paper on both sides and surviving ink nearby in the composite. Only missing portions in exposed background are darkened.

These checks do not recover arbitrary artwork obscured in every edition. Inspect broken hatching, thin diagonals and patches close to white lettering outlines manually.

### Chapters with a single sharp foreign edition

`retype.py` finishes a chapter for which no second sharp edition exists. It takes the pages
made by `transplant.py`, rebuilds the art under the removed foreign lettering from similar
print on the same page, guided by the English scan, and then sets the English lettering in
real type:

```sh
python src/retype.py ENGLISH_FOLDER CHAPTER OUTPUT_FOLDER --source FOREIGN_FOLDER \
  --series Title --vector-fonts FONTS.zip --type-model MODEL.pt --font-inventory INVENTORY.json
```

Where nothing on the page matches, the sharpened English scan is used. `retype.json` lists
the result for each page. A caption font in the inventory can have an `ascender` value, the
printed height of letters such as `h` relative to capitals.

### Requirements

- The pages of both editions, for example from **mloader-ng** (not the old `mloader` package)
- Python with `opencv-python` and `numpy`
- Node.js (for the Google Lens check)
- Optional, recommended: `pip install --user spandrel` for AI-upscaled lettering. A CUDA build of `torch` makes it fast (~1 s per page); without one it runs on the CPU. `--sr mangajanai` turns it on.

## Any series with one command

`src/letter_chapter.py ENGLISH OUT fr=DIR th=DIR ... --series NAME --fonts LIBRARY` does everything below by itself. Its steps can also be run alone:

1. **`edition_choice.py ENGLISH fr=DIR ...`** compares the fine detail of all editions at the same height, so an enlarged scan gains nothing. The best one must hold twice the detail of the English edition, or English stays. In practice it is 5 to 50 times as much, or about the same. Between editions of similar sharpness the one wins which covers the least art with its lettering. The others lend their art. A Japanese edition (`ja=DIR`) only ever lends: its lines are used where the others cover them, but not its shading if that was smoothed to grey.
2. **`series_fonts.py ENGLISH LIBRARY OUT --series NAME`** takes the clearest lines of the chapter and tries every font file below `LIBRARY/fonts` on them, first roughly, then the best ones as rigid outlines. It names the main font, further ones with at least two lines of their own, and the lines which none fits. Two cuts of one design count as one until the choice between them. The main font needs a regular, an italic and a bold italic face; if it lacks one, the next best complete family becomes the base and the right font joins as another voice. Then it trains the small style model, which takes seconds. The result is kept in `LIBRARY/series/NAME`. A later chapter is checked against it in about 10 seconds, and searched again only if the known fonts explain too few of its lines.
3. The two passes and the check, as described below. A page which scores 50 or more is replaced by its English original, and its rejected version stays beside it as `.rejected`.

Tested on Kagurabachi, One Piece, Ichi the Witch and Akane-banashi, it arrives at the editions and fonts which had been chosen by hand before.

## How reliable the check is

`tools/plant_damage.py ENGLISH SOURCE FIRST_PASS FINISHED WORK` plants known damage in good pages: a lost line, letter or dot, a swapped letter, a shifted line, a hole, a smear, displaced art, shading gone grey, and foreign words left standing. Then it counts what `page_gate.py` finds. `--show DIR` saves a picture of each miss. Run it after every change of the checks, and look at what it reports for the undamaged pages too.

## How it works

1. The page folders of both editions are read.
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

For dark dialogue on light paper, the compositor samples letter edges separately from the contrast curve it learns from the artwork. This keeps antialiasing consistent across pages. When running `transplant.py` without a full-page model, it can use locally cached `animevideov3` weights for these strokes and `mangajanai` for tiny angled print. These crops never trigger a download. Without weights, the compositor uses the aligned English pixels. Set `MT_SMALL_PRINT=0` to disable both crop models.

| `--sr` | model | ~s per English page | peak VRAM |
| --- | --- | --- | --- |
| `mangajanai` (default) | 4x_MangaJaNai_1200p_V1_ESRGAN | 3.0 | 1.4 GB |
| `anime6b` | RealESRGAN_x4plus_anime_6B | 1.0 | 1.4 GB |
| `animevideov3` | realesr-animevideov3 | 0.2 | 0.1 GB |
| `animesharp` | 4x-AnimeSharp | 2.9 | 1.4 GB |

Weights download to `~/.cache/mangatransplant/models/` on first use. `mangajanai` is trained on black-and-white manga and redraws halftone dots; the anime models smooth screentone into flat grey, so they only get flat regions (bubbles). Each chapter's Thai screentone is measured first: on a regular halftone grid (most series) the manga model upscales all lettering and every patch's brightness is matched to the Thai print around it (`--no-tone` turns that off); on random stipple (Kagurabachi) it only gets bubbles, because it turns stipple into fine soft dots. The mask always comes from the original English page, so the model only changes the pasted pixels. Upscaled English lines come out thinner and greyer than the high-res print, and its paper a little grey, so a patch over art reads as faded. Outside the patches both editions show the same art at the same spot; each English grey level's median source value there gives a curve that maps the pasted pixels to the source's ink and paper (`--no-curve` turns it off). It also makes the pasted lettering crisper.

Only the English letters are pasted, not the whole lettering block. Where the source had its own lettering over screentone (a translated sound effect the English edition doesn't have), that area is rebuilt from the source's own print: small squares of nearby source screentone, chosen to continue the pixels around them and to match the English page's tone at that spot, so the grain matches the rest of the page instead of the softer upscaled English screentone. Over a regular dot screen the squares are locked to the screen's own dot grid (found from the print round the hole), so every copied dot lands in phase with its neighbours; where that locked fill would hide other art the hole crosses, the plain rebuild stays (`SY_LOCK=0` turns the lock off). With `--donor DIR` (repeatable) other language editions of the same source chapter are used too: they are printed from the same master art with other lettering, so wherever one shows the art the English page shows under the source's lettering, its real pixels go there instead of a rebuild or the softer English paste. Only donors as sharp as the source (fine-detail ratio ≥ 0.9) are used, never on plain paper and never near their own lettering. Where the English page is the odd one out (a removed credit's ghost, a retouch over a removed sound effect) and two other editions, soft ones included, show what a sharp donor shows at 3 px blur, the donor's print is used there too: every edition letters differently, so agreement is never lettering (`DN_CONS=0` turns this off). Soft editions are still aligned as voters unless three sharp editions exist. `MT_SRCMAP=out.png` writes which tier filled each pixel (donor cyan, network magenta, source squares yellow, English blue). On Kagurabachi 139 a Portuguese donor qualifies; on One Piece 1198 Spanish, Portuguese and Thai do. Before the squares, a guided inpainting network (`ginp.py`, weights in `src/models/ginp.pt`, needs torch; runs on the GPU when there is one) fills each hole from the English page's shapes and the print round it, its grey level pulled onto the English page's at 3 px blur. Each hole takes the first fill that passes the checks, in this order, ranked on real holes where a donor edition shows the true print (held-out pages, median error vs the real print, 1 px blur / 3 px blur / sharpness): donor art; the network 11.0 / 5.6 / 0.98; the dot-grid-locked or plain squares 28.7 / 9.6 / 1.00; the English page 15.7 / 7.5 / 0.77. The checks: at 2.5 px blur a fill must still show the English art's structure, and must not draw lines the English art lacks beyond what the print round the hole shows over the English page. The network (v8) started as v7, trained on synthetic holes and, half of each batch, on about 4,400 real holes from 22 MANGA Plus series where a sharp donor edition shows the print under the source's lettering (loss counted only there). In 4-fold cross-validation by series it beats the synthetic-only network (v5) on every fold (1 px blur error 10.3 / 9.6 / 10.2 / 9.9 vs 11.3 / 11.3 / 11.2 / 11.4), and through the checks on the held-out Kagurabachi 139 / One Piece 1198 holes 12.9 vs 14.5, closer to the print on 16 of 26 holes and 106 of 173 lettering areas; it is a little softer (sharpness 0.87 vs 0.92 of the print). v8 is v7 plus 20k steps at 70% real holes, scored only on art: bubble insides, captions and spots where the donor and English pages letter differently are left out, and the owner's Japanese volume prints serve as extra donors. On 589 art holes from chapters neither network saw it is closer to the print (1 px blur error 9.06 vs 9.21, local spectrum error 5.32 vs 5.46, better on 5 of 8 series); through the whole pipeline on Kagurabachi 139 / One Piece 1198 the pages barely change (5,500 pixels differ by more than 40 grey levels over 29 pages). Known weak spot: where the English edition painted over a removed sound effect, the network sharpens that retouch's soft blobs into clumps. The network also takes the art the English page would otherwise be pasted over (line art, the English edition's retouches over removed sound effects), except bubbles, solid ink or paper and anything within 6 px of an English letter: on real lettering areas scored against donor print it beats the English paste there too (1 px blur error 11.0 vs 17.5). `SY_MODEL_KEEP=` turns only that off. Big areas are filled in tiles of at most 512 px (`SY_MODEL_TILE`) so GPU memory stays bounded. `SY_MODEL=` turns the network off. Plain paper, solid ink and clean line art are pasted from the English page as before, and a source glyph sitting on plain paper (a bubble) just gets the English page. Lens reads the source page too, so its lines join the mask even where they differ little from the art. `--no-rebuild` brings back the old whole-block paste. The English "To be continued!" plate on the last page is left out, unless the source prints its own end line under it (French "À suivre !"), which the plate then still covers.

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

For a failed line the verifier tries a mild native-pixel correction and then the original aligned English pixels. It runs the checks again after each repair. Use `transplant.py --strict-chapter` for staging full chapters. This enables verification and holds grayscale fallback pages, including grayscale leaves paired with a coloured foreign spread. Verified Portuguese effect-preserving runs enable this automatically. Without strict mode a rejected spread expands back into its original English pages in reading order. A failed OCR pass withholds the CBZ.

For strict foreign-language runs without SFX retention, an isolated logo page between two strong matches can keep its full-resolution source print. Both pages must have an otherwise empty margin, a matching frame and the same Latin title confirmed by OCR. The report records `shared_title` and checks the PNG against the source pixels. A recognised final notice can be cleared when it sits alone on white paper and the English chapter also has an end notice.

Lines over textured art, retained effects, excluded end plates, and other regions where a reliable reference cannot be isolated are reported as skipped. OCR disagreements are warnings in the JSON report and do not trigger destructive changes by themselves. The verifier is conservative and does not prove that every artistic difference is correct. Keep the source library and review warnings when introducing a new series.
