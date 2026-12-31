"""Compare the finished page with the English page everywhere, and mend what disagrees.

Other checks look at known lines of lettering or at areas nobody should have touched.
Leftovers and damage between the two were only found by eye. Here every spot counts:
ours may differ from English only where it is an untouched piece of the source's own art,
such as a redrawn sound effect.
"""

import hashlib
import re

import cv2
import numpy as np

import visual_qa as qa

TOLERANCE = 30
_span = {}  # The last few whole pages seen by excess().
_soft = {}  # The last few whole pages blurred at sigma=1.8.


def soft(a, sigma=1.8):
    return cv2.GaussianBlur(np.asarray(a, "f"), (0, 0), sigma)


def _whole_key(a):
    return a.shape, a.dtype.str, hashlib.sha1(np.ascontiguousarray(a)).digest()


def _soft_cached(a, *, key=None):
    if a.size <= 500_000:
        return soft(a)
    if key is None:
        key = _whole_key(a)
    if key in _soft:
        return _soft[key]
    out = soft(a)
    if len(_soft) >= 4:
        _soft.pop(next(iter(_soft)))
    _soft[key] = out
    return out


def excess(art, guide):
    """How much darker (positive) or lighter (negative) art is than English within 3 pixels."""
    # One page is compared many times. Patches are small, and differ.
    whole = guide.size > 500_000
    key = _whole_key(guide) if whole else None
    if whole and key in _span:
        low, high = _span[key]
    else:
        g, kernel = _soft_cached(guide, key=key), np.ones((7, 7), "uint8")
        low, high = cv2.erode(g, kernel), cv2.dilate(g, kernel)
        if whole:
            if len(_span) >= 4:
                _span.pop(next(iter(_span)))
            _span[key] = low, high
    a = _soft_cached(art)
    return np.maximum(0, low - a) - np.maximum(0, a - high)


def plate_on_black(guide, source, box, height):
    """The closing plate with its frame, if the page is black under it. Otherwise None.

    English also prints a black plate over a white drawing. The source edition shows which it is.
    """
    x, y, u, v = box
    m = round(2.2 * height)
    plate = np.zeros(guide.shape, bool)
    plate[max(0, y - m) : v + m, max(0, x - m) : u + m] = True
    if np.median(guide[plate]) > 40 or np.median(source[plate]) > 40:
        return None
    return plate


def beside_plate(guide, plate):
    """Bright drawing on black at the English closing plate, without the plate's own words and frame.

    A balloon or panel which reaches into the plate's surroundings goes on outside of them.
    """
    bright = (guide > 110).astype("uint8")
    thick = cv2.morphologyEx(bright, cv2.MORPH_OPEN, np.ones((5, 5), "uint8"))
    n, labels = cv2.connectedComponents(thick)
    outside = np.bincount(labels[~plate], minlength=n) > 0
    outside[0] = False
    return cv2.dilate(((bright > 0) & ~plate | outside[labels]).astype("uint8"), np.ones((7, 7), "uint8")) > 0


def dropped_strokes(source, guide, image, text_src=None, effects=()):
    """English ink the source edition left out as a whole, such as Japanese effects it redrew.

    Damage takes a piece out of a stroke. The rest of the stroke still stands on our page.
    Returns the places of dark strokes and of white strokes on black.
    """
    n, labels, stats, _ = cv2.connectedComponentsWithStats((guide < 110).astype("uint8"))
    here = qa.grow(image < 150, 2)
    present = np.bincount(labels[here], minlength=n) / np.maximum(1, stats[:, 4])
    gone = (present < 0.45) & (stats[:, 4] >= 60)
    gone[0] = False
    mask = qa.grow(gone[labels], 6)
    # The same for white lettering on black, where the source page is plain black.
    n, labels, stats, _ = cv2.connectedComponentsWithStats((guide > 120).astype("uint8"))
    plain = cv2.dilate(source, np.ones((9, 9), "uint8")) < 40
    if text_src is not None:
        plain &= ~qa.grow(text_src, 4)
    present = np.bincount(labels[qa.grow(image > 110, 2)], minlength=n) / np.maximum(1, stats[:, 4])
    never = np.bincount(labels[plain], minlength=n) / np.maximum(1, stats[:, 4])
    gone = (present < 0.45) & (never > 0.3) & (stats[:, 4] >= 40)
    gone[0] = False
    white = qa.grow(gone[labels], 6)
    if text_src is not None:
        # Solid black which never held source text is right as it is, also where an
        # effect runs from it into lighter art.
        white |= qa.grow(plain, 5)
    if text_src is not None:
        # The source page is clean here and shows no such ink. It was never ours to lose.
        mask |= (excess(source, guide) < -TOLERANCE) & ~qa.grow(text_src, 4)
        # Brush strokes beside a redrawn effect belong to the Japanese one, even where
        # they run into dark art.
        near = np.zeros_like(mask)
        for _, cx, cy, w, h, *_ in effects:
            reach = max(w, h)
            near[max(0, int(cy - reach)) : int(cy + reach), max(0, int(cx - reach)) : int(cx + reach)] = True
        missing = (guide < 110) & ~qa.grow(image < 150, 1)
        thick = cv2.distanceTransform(missing.astype("uint8"), cv2.DIST_L2, 5) > 3.5
        mask |= qa.grow(thick & near, 14)
    return mask, white


def lines_zone(guide, image, lines):
    """(damaged, required): lettering of lines which stand on our page, and all real dialogue.

    A lone word which is no dictionary word is a sound label. The page may leave it out.
    """
    from block_type import vocabulary
    from print_mosaic import lettering_zone

    damaged, required = np.zeros(guide.shape, bool), np.zeros(guide.shape, bool)
    ours, page = soft(image, 1.5), soft(guide, 1.5)
    for line in lines:
        zone = lettering_zone(guide, [line])
        ink = zone & (guide < 90)
        if not ink.any():
            continue
        words = re.findall(r"[A-Za-z]+", line[0])
        if not words:
            # Nobody could read this row. It may hold a Japanese effect.
            continue
        # OCR reads the Japanese strokes beside a label as single letters, RMB J.
        spoken = [w for w in words if len(w) > 1 and w.lower() in vocabulary()]
        label = not spoken and (len(words) == 1 or min(map(len, words)) == 1)
        # Compare shapes. Screen dots and dark art would pass as ink.
        a, b = ours[zone] - ours[zone].mean(), page[zone] - page[zone].mean()
        present = float((a * b).sum() / (np.sqrt((a * a).sum() * (b * b).sum()) + 1e-3))
        if present >= (0.85 if label else 0.5):
            damaged |= zone
        if words and not label:
            required |= zone
    return damaged, required


def cut_lines(source, guide, image, text_src):
    """Thin drawn lines which end in blank paper where source lettering was removed.

    Blurring hides a hairline from the general comparison, but on bare paper even a
    faint difference proves that something is missing.
    """
    blank = cv2.erode(image, np.ones((3, 3), "uint8")) > 236
    line = cv2.morphologyEx(guide, cv2.MORPH_BLACKHAT, np.ones((11, 11), "uint8")) > 45
    paper = cv2.dilate(guide, np.ones((11, 11), "uint8")) > 235
    lost = (excess(image, guide) < -6) & blank & line & paper & qa.grow(text_src, 6)
    # A line goes on beyond the gap. Print the source page never had does not.
    n, labels, stats, _ = cv2.connectedComponentsWithStats((guide < 190).astype("uint8"))
    ours = qa.grow(image < 150, 2)
    kept = np.bincount(labels[ours], minlength=n) / np.maximum(1, stats[:, 4])
    known = kept > 0.25
    known[0] = False
    return lost & qa.grow(known[labels], 1)


def scope(source, image, keep, valid, blocks):
    """Where a difference counts: what we changed, and source dialogue still standing."""
    changed = qa.grow(cv2.absdiff(source, image) > 12, 2)
    return valid & ~keep & (changed | blocks)


def issues(source, guide, image, keep, valid, blocks, least=30, letters=None,
           text_src=None, effects=()):
    """Every disagreeing spot, strongest first."""
    diff = excess(image, guide)
    area = scope(source, image, keep, valid, blocks)
    dropped, white = dropped_strokes(source, guide, image, text_src, effects)
    if letters is not None:
        # A missing English letter is always a defect.
        dropped &= ~letters
        white &= ~letters
    diff[((diff < 0) & dropped) | ((diff > 0) & white)] = 0
    found = []
    for kind, mask in (("extra", diff > TOLERANCE), ("lost", diff < -TOLERANCE)):
        mask &= area
        n, labels, stats, _ = cv2.connectedComponentsWithStats(
            cv2.dilate(mask.astype("uint8"), np.ones((9, 9), "uint8")))
        for k in range(1, n):
            x, y, w, h = (int(v) for v in stats[k][:4])
            sl = np.s_[y : y + h, x : x + w]
            own = mask[sl] & (labels[sl] == k)
            size = int(own.sum())
            if size >= least:
                found.append(dict(kind=kind, box=[x, y, x + w, y + h], pixels=size,
                                  weight=int(np.abs(diff[sl][own]).sum())))
    return sorted(found, key=lambda f: -f["weight"])


def sharpened(guide, source, bare):
    """The English scan with the contrast of the source print."""
    g = np.asarray(guide, "f")
    crisp = np.clip(g + 1.3 * (g - cv2.GaussianBlur(g, (0, 0), 1.6)), 0, 255)
    if bare.sum() < 2000:
        return np.clip((crisp - 60) * 1.55, 0, 255)
    q = np.linspace(1, 99, 16)
    knots = np.maximum.accumulate(np.percentile(crisp[bare], q) + np.arange(16) * 1e-3)
    return np.interp(crisp, knots, np.percentile(source[bare], q)).astype("f")


def borrow(image, guide, soft_area, real, limit=11, reach=110):
    """Fill small soft patches with print from a place nearby which looks the same in English.

    Stairs, walls and screens repeat. Copying real dots keeps the print's texture, and the
    English page decides both that the tone matches and where edges run.
    """
    g = soft(guide, 1.5)
    height, width = image.shape
    done = np.zeros_like(soft_area)
    ys, xs = np.nonzero(soft_area)
    if not len(ys):
        return done
    whole = cv2.integral((~real).astype("uint8"))
    for y0 in range(ys.min(), ys.max() + 1, 14):
        for x0 in range(xs.min(), xs.max() + 1, 42):
            cell = np.s_[y0 : y0 + 14, x0 : x0 + 42]
            part = soft_area[cell]
            if part.sum() < 12:
                continue
            m = 3
            t, l = max(0, y0 - m), max(0, x0 - m)
            want = g[t : y0 + part.shape[0] + m, l : x0 + part.shape[1] + m]
            h, w = want.shape
            a, b = max(0, t - reach), max(0, l - reach)
            field = g[a : min(height, t + h + reach), b : min(width, l + w + reach)]
            if min(field.shape[0] - h, field.shape[1] - w) < 1:
                continue
            cost = cv2.matchTemplate(field, want, cv2.TM_SQDIFF) / want.size
            rows, cols = np.indices(cost.shape)
            top, left = rows + a, cols + b
            unusable = (whole[top + h, left + w] - whole[top, left + w]
                        - whole[top + h, left] + whole[top, left]) > 0
            cost[unusable] = np.inf
            k = int(np.argmin(cost))
            i, j = divmod(k, cost.shape[1])
            if not np.isfinite(cost[i, j]) or np.sqrt(cost[i, j]) > limit:
                continue
            dy, dx = a + i - t, b + j - l
            py, px = np.nonzero(part)
            py, px = py + y0, px + x0
            image[py, px] = image[py + dy, px + dx]
            done[py, px] = True
    return done


def grain_of(art):
    return np.abs(np.asarray(art, "f") - soft(art))


def mend(source, guide, image, prints, keep, valid, blocks, zone, fit, allowed=None,
         text_src=None, effects=()):
    """Repair every disagreeing spot. Returns the mask and one record per spot."""
    from print_mosaic import levels

    used = np.zeros(image.shape, bool)
    records = []
    found = issues(source, guide, image, keep, valid, blocks, text_src=text_src, effects=effects)
    cut = np.zeros_like(used) if text_src is None else cut_lines(source, guide, image, text_src)
    if not found and not cut.any():
        return used, records
    diff = excess(image, guide)
    dropped, white = dropped_strokes(source, guide, image, text_src, effects)
    diff = np.where(((diff < 0) & dropped) | ((diff > 0) & white), 0, np.abs(diff))
    area = scope(source, image, keep, valid, blocks)
    bad = (diff > TOLERANCE) & area
    cut = cut & valid & ~keep & ~dropped & ~zone
    n, labels, stats, _ = cv2.connectedComponentsWithStats(qa.grow(bad | cut, 9).astype("uint8"))
    lawful = valid & ~keep & ~zone & ~(dropped & (guide < 200)) & ~(white & (guide > 60))
    if allowed is not None:
        lawful &= allowed
    for k in range(1, n):
        x, y, w, h = (int(v) for v in stats[k][:4])
        own = labels[y : y + h, x : x + w] == k
        if (bad[y : y + h, x : x + w] & own).sum() < 30 and (cut[y : y + h, x : x + w] & own).sum() < 10:
            continue
        m = 80
        a, b = max(0, x - m), max(0, y - m)
        sl = np.s_[b : y + h + m, a : x + w + m]
        spot = np.zeros(image[sl].shape, bool)
        spot[y - b : y - b + h, x - a : x - a + w] = own
        spot &= lawful[sl]
        if not spot.any():
            continue
        s, g, o = source[sl].astype("f"), guide[sl].astype("f"), image[sl].astype("f")
        ring = ~spot & valid[sl] & (np.abs(excess(source[sl], guide[sl])) == 0)
        before = float(np.abs(excess(o, g))[spot].sum())
        options = [("source", s, spot)]
        for index, (print_, _, ok) in enumerate(prints):
            d = print_[sl].astype("f")
            shared = ring & ok[sl]
            if shared.sum() < 1500:
                continue
            matched = fit(d, s, shared)
            if matched is not None and matched[1] > 0.55:
                options.append((index, levels(matched[0], s, shared), spot & ok[sl]))
        # The tolerant measure forgives a missing thin line beside white. No repair may
        # move the plain average difference away from English either.
        page = soft(g)
        plain = lambda art: float(np.abs(soft(art) - page)[spot].mean())
        ceiling = plain(o) + 0.5
        choice, best = None, before
        severe = (bad[y : y + h, x : x + w] & own).sum() >= 30
        for name, art, ok in options:
            trial = o.copy()
            trial[ok] = art[ok]
            left = float(np.abs(excess(trial, g))[spot].sum())
            if left < 0.6 * best and plain(trial) <= ceiling:
                choice, best, result = name, left, trial
        if choice is None or best > 0.25 * before:
            # No edition is bare here. English always shows the right content.
            trial = o.copy()
            trial[spot] = sharpened(g, s, ring)[spot]
            left = float(np.abs(excess(trial, g))[spot].sum())
            # It is soft. On textured art that shows, so it must settle the matter.
            clear = left < 0.18 * before or grain_of(o)[spot].mean() < 12 or not severe
            if left < 0.6 * best and plain(trial) <= ceiling and clear:
                choice, best, result = "english", left, trial
        if choice is None or best > 0.3 * before:
            # A half matching repair brings in something else, such as another
            # edition's lettering. What stands there now is the smaller evil.
            continue
        if (bad[y : y + h, x : x + w] & own).sum() < 30:
            # Joining a cut line only ever extends ink which is there. A separate
            # speck is a fragment of something the page leaves out.
            m_, parts, box, _ = cv2.connectedComponentsWithStats((result < 170).astype("uint8"))
            old = np.bincount(parts[(o < 170) | ~spot], minlength=m_)
            lone = (old == 0) & (box[:, 4] < 60)
            lone[0] = False
            speck = qa.grow(lone[parts], 2) & spot
            result = np.where(speck, o, result)
        image[sl] = np.where(spot, np.rint(result).clip(0, 255), image[sl]).astype("uint8")
        if choice == "english":
            view = image[sl]
            borrow(view, guide[sl], spot, ~spot & valid[sl] & ~zone[sl])
            image[sl] = view
        used[sl] |= spot
        records.append(dict(box=[x, y, x + w, y + h], pixels=int(spot.sum()), print=str(choice),
                            before=int(before), after=int(best)))
    return used, records


def uneven(image, guide):
    """How much lighter flat, screened areas are than English, apart from a general offset."""
    tone = soft(guide, 2)
    edge = cv2.morphologyEx(tone, cv2.MORPH_GRADIENT, np.ones((9, 9), "uint8"))
    flat = (soft(guide, 4) > 130) & (soft(guide, 4) < 240) & (edge < 26)
    diff = soft(image, 4) - soft(guide, 4)
    size = (121, 121)
    # A logo or its glow nearby must not shift what counts as the usual offset.
    usual = flat & (np.abs(diff) < 25)
    share = cv2.blur(usual.astype("f"), size) + 1e-3
    return np.where(flat, diff - cv2.blur(np.where(usual, diff, 0).astype("f"), size) / share, 0)


def even_tone(source, guide, image, prints, keep, valid, zone, fit):
    """Replace pale streaks, left by the glow of removed lettering, with another print.

    An edition is rarely bare everywhere. Each one supplies the part where it shows
    the same even tone as English.
    """
    from print_mosaic import levels

    used = np.zeros(image.shape, bool)
    changed = qa.grow(cv2.absdiff(source, image) > 12, 4) & valid & ~keep & ~zone
    streak = uneven(image, guide)
    pale = (streak > 5) & changed
    if (pale & (streak > 9)).sum() < 40:
        return used
    clean = []
    for print_, _, ok in prints:
        off = np.maximum(np.abs(uneven(print_, guide)) / 6, np.abs(excess(print_, guide)) / TOLERANCE)
        clean.append(ok & (cv2.dilate(off.astype("f"), np.ones((9, 9), "uint8")) < 1))
    n, labels, stats, _ = cv2.connectedComponentsWithStats(qa.grow(pale, 14).astype("uint8"))
    for k in range(1, n):
        x, y, w, h = (int(v) for v in stats[k][:4])
        own = labels[y : y + h, x : x + w] == k
        if ((streak > 9) & pale)[y : y + h, x : x + w][own].sum() < 40:
            continue
        a, b = max(0, x - 90), max(0, y - 90)
        sl = np.s_[b : y + h + 90, a : x + w + 90]
        spot = np.zeros(image[sl].shape, bool)
        spot[y - b : y - b + h, x - a : x - a + w] = own
        spot &= changed[sl]
        s = source[sl].astype("f")
        ring = ~spot & valid[sl] & (np.abs(excess(source[sl], guide[sl])) < 8)
        # Texture of the same tone around the streak shows what belongs here.
        tone = soft(guide[sl], 4)
        around = ring & (np.abs(tone - np.median(tone[spot])) < 14) if spot.any() else ring
        if around.sum() < 800:
            continue
        usual = float(grain_of(s)[around].mean())
        rest = spot.copy()
        order = sorted(range(len(prints)), key=lambda i: -int((clean[i][sl] & spot).sum()))
        for i in order:
            part = cv2.morphologyEx((clean[i][sl] & rest).astype("uint8"), cv2.MORPH_OPEN,
                                    np.ones((5, 5), "uint8")) > 0
            shared = ring & prints[i][2][sl] & clean[i][sl]
            bad = part & pale[sl]
            if bad.sum() < 80 or shared.sum() < 1500:
                continue
            matched = fit(prints[i][0][sl].astype("f"), s, shared)
            if matched is None or matched[1] < 0.55:
                continue
            o = image[sl].astype("f")
            trial = o.copy()
            trial[part] = levels(matched[0], s, shared)[part]
            off = [np.abs(uneven(p, guide[sl])) for p in (o, trial)]
            error = [float(p[bad].mean()) for p in off]
            whole = [float(p[part].mean()) for p in off]
            harm = [float(np.abs(excess(p, guide[sl]))[part].sum()) for p in (o, trial)]
            # A retouched edition can be dull here. Dull is worse than pale.
            if (error[1] > 0.7 * error[0] or whole[1] > whole[0] + 1 or harm[1] > harm[0] + 200
                    or grain_of(trial)[part].mean() < 0.8 * usual):
                continue
            image[sl] = np.where(part, np.rint(trial).clip(0, 255), image[sl]).astype("uint8")
            used[sl] |= part
            rest &= ~part
    return used


def mend_type(source, guide, image, keep, valid, zone):
    """Return damaged lettering to the English print, before it is typeset.

    Only strokes which gained or lost ink are touched, so sharp type stays as it is.
    """
    bad = (np.abs(excess(image, guide)) > TOLERANCE) & zone & valid & ~keep
    n, labels, stats, _ = cv2.connectedComponentsWithStats(qa.grow(bad, 6).astype("uint8"))
    used = np.zeros_like(zone)
    for k in range(1, n):
        x, y, w, h = (int(v) for v in stats[k][:4])
        sl = np.s_[y : y + h, x : x + w]
        own = labels[sl] == k
        if (bad[sl] & own).sum() >= 30:
            used[sl] |= own & zone[sl] & valid[sl] & ~keep[sl]
    crisp = np.clip((guide.astype("f") - 128) * 1.1 + 128, 0, 255)
    image[used] = np.rint(crisp[used]).astype("uint8")
    return used


def faint_traces(source, image):
    """Erase dim outlines of removed captions inside solid black."""
    around = cv2.medianBlur(image, 15)
    trace = (around < 8) & (image > 0) & (image <= 90) & (cv2.absdiff(source, image) > 0)
    image[trace] = 0
    return trace


def beyond_english(image, text_src, valid):
    """Erase specks of source lettering where the English page has already ended."""
    area = qa.grow(text_src, 6) & ~valid
    if not area.any():
        return area
    n, labels, stats, _ = cv2.connectedComponentsWithStats((image < 200).astype("uint8"))
    inside = np.bincount(labels[area], minlength=n)
    small = (np.maximum(stats[:, 2], stats[:, 3]) <= 30) & (np.minimum(stats[:, 2], stats[:, 3]) <= 5)
    small &= inside > 0.8 * stats[:, 4]
    small[0] = False
    # A dot screen consists of such marks. Scraps stand on almost empty paper.
    ink = cv2.blur((image < 200).astype("f"), (41, 41), borderType=cv2.BORDER_REPLICATE)
    speck = qa.grow(small[labels] & (ink < 0.08), 1) & area
    image[speck] = 255
    return speck


def cut_slivers(source, guide, image):
    """Erase slivers of source lettering past the last printed row of the English page.

    The aligned English page can end a little before ours. Its blank border looks like
    paper, so a sign which was relettered up to there keeps a row of dashes.
    """
    used = np.zeros(image.shape, bool)
    blank = (guide >= 250).mean(1) > 0.995
    end = len(guide)
    while end > 0 and blank[end - 1]:
        end -= 1
    if not 2 <= len(guide) - end <= 60:
        return used
    removed = (source < 110) & (image > 200)
    n, labels, stats, _ = cv2.connectedComponentsWithStats((image[end:] < 200).astype("uint8"))
    for x, y, w, h, area in stats[1:]:
        if h > 4 or w > 40:
            continue
        a, b = max(0, x - 3), end + max(0, y - 4)
        around = np.s_[b : end + y + h + 4, a : x + w + 3]
        # The rest of the letter it belonged to was erased right here.
        if removed[around].mean() > 0.12:
            spot = np.s_[end + y : end + y + h, x : x + w]
            used[spot] |= image[spot] < 250
    used = qa.grow(used, 1) & (np.arange(len(image))[:, None] >= end)
    image[used] = 255
    return used
