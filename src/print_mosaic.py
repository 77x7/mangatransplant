"""Rebuild the art around English lettering from real prints instead of the soft scan.

Every edition hides a different part of the drawing. Outside the English letters and
their white keyline, each pixel comes from an edition which shows bare art there, starting
with the source itself. The English page only has to confirm the picture at low resolution.
"""

import cv2
import numpy as np

import native
import visual_qa as qa


def blur(a, sigma):
    return cv2.GaussianBlur(a, (0, 0), sigma)


def mean(a, n):
    return cv2.blur(a, (n, n))


def lettering_zone(guide, lines):
    """The exact shape of the English letters with their white outline."""
    zone = np.zeros_like(guide, bool)
    for _, (x, y, u, v), poly, h in lines:
        m = max(4, round(0.35 * h))
        a, b = max(0, x - m), max(0, y - m)
        sl = np.s_[b : min(len(guide), v + m), a : min(guide.shape[1], u + m)]
        g = guide[sl]
        inner = g[max(0, y - b) : v - b, max(0, x - a) : u - a]
        if inner.size and np.median(inner) < 90:
            # White captions on black are lettering as well.
            g = 255 - g
        line = np.zeros_like(g)
        cv2.fillConvexPoly(line, np.asarray(poly, "int32") + (x - a, y - b), 1)
        n, labels, stats, _ = cv2.connectedComponentsWithStats((g < 140).astype("uint8"))
        inside = np.bincount(labels[line > 0], minlength=n)
        size = np.maximum(stats[:, 2], stats[:, 3])
        ok = (inside > 0.5 * stats[:, 4]) & (size < 2.5 * h) & (stats[:, 4] >= 3)
        ok[0] = False
        letters = ok & (size > 0.35 * h)
        if letters.sum() >= 3:
            # Specks of the drawing also fall inside the box. A real dot or
            # comma sits in the same clean white as the letters.
            big = letters[labels]
            for k in np.flatnonzero(ok & ~letters):
                a0, b0 = max(0, stats[k, 0] - 4), max(0, stats[k, 1] - 4)
                spot = np.s_[b0 : stats[k, 1] + stats[k, 3] + 4, a0 : stats[k, 0] + stats[k, 2] + 4]
                own = labels[spot] == k
                ring = qa.grow(own, 3) & ~qa.grow(own, 1) & ~qa.grow(big[spot], 1)
                if ring.any() and (g[spot][ring] > 205).mean() < 0.75:
                    ok[k] = False
        ink = ok[labels]
        width = max(1, int(line.any(0).sum()))
        if (ink & (line > 0)).any(0).sum() < 0.45 * width:
            # Letters fused with the artwork cannot be told apart. Keep the scan.
            ink |= (line > 0) & (g < 140)
        ink |= unread_marks(g, labels, stats, line, h)
        rim = qa.grow(ink, 2)
        reach = qa.grow(ink, outline_width(g, ink, max(4, round(0.26 * h))))
        paper = (g > 196) & reach
        # Follow only paper connected to the letter edge.
        _, ids = cv2.connectedComponents((paper | rim).astype("uint8"))
        touching = np.unique(ids[rim])
        zone[sl] |= rim | (np.isin(ids, touching[touching > 0]) & reach)
    return cv2.morphologyEx(zone.astype("uint8"), cv2.MORPH_CLOSE, np.ones((3, 3), "uint8")) > 0


def outline_width(guide, ink, limit):
    """Measure the white outline around letters, up to a limit.

    On light, textured paper a fixed width would also reserve the drawing.
    """
    far = cv2.distanceTransform((~ink).astype("uint8"), cv2.DIST_L2, 5)
    for k in range(4, limit + 1):
        ring = (far > k - 1) & (far <= k)
        if ring.any() and (guide[ring] > 225).mean() < 0.72:
            return max(4, k - 1)
    return limit


def unread_marks(guide, labels, stats, line, h):
    """Dots and dashes beside a line which OCR left out, each inside white paper."""
    ys, xs = np.nonzero(line)
    result = np.zeros_like(guide, bool)
    if not len(ys):
        return result
    left, right, top, bottom = xs.min(), xs.max(), ys.min(), ys.max()
    x, y, w, d, area = stats.T
    small = (area >= 5) & (np.maximum(w, d) < 0.6 * h) & (y > top - 0.1 * h)
    small &= (y + d < bottom + 0.35 * h) & (x + w > left - 1.5 * h) & (x < right + 1.5 * h)
    small[0] = False
    for k in np.flatnonzero(small):
        a, b = max(0, x[k] - 4), max(0, y[k] - 4)
        sl = np.s_[b : y[k] + d[k] + 4, a : x[k] + w[k] + 4]
        own = labels[sl] == k
        rim = qa.grow(own, 3) & ~qa.grow(own, 1)
        # Halftone and hatching never leave a clean white ring around one island.
        if guide[sl][own].min() < 95 and (guide[sl][rim] > 200).mean() > 0.8:
            result[sl] |= own
    # Three even dots are an ellipsis even when art shows through the white.
    from block_type import ellipsis, islands

    letters = (y >= top - 2) & (y + d <= bottom + 0.3 * h) & (d > 0.5 * h) & (d < 1.4 * h)
    letters &= (x > left - 0.3 * h) & (x + w < right + 0.3 * h)
    letters[0] = False
    if letters.any():
        cap = float(np.median(d[letters]))
        base = float(np.median((y + d)[letters]))
        first, last = x[letters].min(), (x + w)[letters].max()
        for flip in (False, True):
            view = guide[:, ::-1] if flip else guide
            end = guide.shape[1] - first if flip else last
            ids, st, centers, keep = islands(view, np.zeros_like(result))
            for slope in (0.0, 0.08, -0.08):
                dots = ellipsis(st, centers, keep, end, base, slope, cap, view.shape[1])
                if dots:
                    found = np.isin(ids, dots)
                    result |= found[:, ::-1] if flip else found
                    break
    return result


def regions(source, image, allowed, letters, lines, stale=None):
    """Areas near dialogue whose pixels no longer match the source print."""
    changed = mean(cv2.absdiff(source, image).astype("f"), 7) > 9
    if stale is not None:
        # Print of the removed dialogue which is still there, unchanged.
        changed |= stale
    near = np.zeros_like(allowed)
    for _, (x, y, u, v), _, h in lines:
        m = round(1.5 * h)
        near[max(0, y - m) : v + m, max(0, x - m) : u + m] = True
    if stale is not None:
        # Leftovers count wherever they are, also far from any English line.
        near |= stale
    free = changed & allowed & ~letters
    n, labels, stats, _ = cv2.connectedComponentsWithStats(
        cv2.dilate((free & near).astype("uint8"), np.ones((9, 9), "uint8"))
    )
    # Include the whole of a removed caption, even where it leaves the line boxes.
    _, wide, _, _ = cv2.connectedComponentsWithStats(
        cv2.dilate(free.astype("uint8"), np.ones((5, 5), "uint8"))
    )
    hit = np.unique(wide[free & near])
    full = free & np.isin(wide, hit[hit > 0])
    n, labels, stats, _ = cv2.connectedComponentsWithStats(
        cv2.dilate(full.astype("uint8"), np.ones((25, 25), "uint8"))
    )
    for j in range(1, n):
        x, y, w, h, _ = stats[j]
        part = full[y : y + h, x : x + w] & (labels[y : y + h, x : x + w] == j)
        if part.sum() >= 150:
            yield (x, y, x + w, y + h), part


def register(donor, source, sample):
    """Correct the residual shift of one edition near a caption, in subpixels."""
    if sample.sum() < 1500:
        return None
    warp = np.eye(2, 3, dtype="f")
    try:
        score, warp = native.align(
            blur(source, 0.8), blur(donor, 0.8), warp, cv2.MOTION_TRANSLATION,
            (cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 40, 1e-6),
            sample.astype("uint8"), 3,
        )
    except cv2.error:
        return None
    if np.abs(warp[:, 2]).max() > 2.5:
        return None
    return cv2.warpAffine(
        donor, warp, donor.shape[::-1], flags=cv2.INTER_CUBIC | cv2.WARP_INVERSE_MAP,
        borderMode=cv2.BORDER_REPLICATE,
    ).clip(0, 255), warp[:, 2]


def levels(art, source, shared):
    """Match solid black and bare paper, which a tone curve leaves slightly grey."""
    dark, light = shared & (source < 14), shared & (source > 243)
    low = float(np.median(art[dark])) if dark.sum() > 60 else 0.0
    high = float(np.median(art[light])) if light.sum() > 60 else 255.0
    if high - low < 120:
        return art
    return ((art - low) * 255 / (high - low)).clip(0, 255)


def disagreement(art, guide):
    """How far art leaves the tones English shows within a pixel or two, 0 where it fits."""
    kernel = np.ones((5, 5), "uint8")
    soft, page = blur(np.asarray(art, "f"), 1.6), blur(np.asarray(guide, "f"), 1.6)
    low, high = cv2.erode(page, kernel), cv2.dilate(page, kernel)
    return np.maximum(0, np.maximum(low - soft, soft - high) - 30)


def restore(source, guide, image, allowed, lines, source_safe, references, fit, stale=None):
    """Returns the mask of replaced pixels and one record per rebuilt area."""
    used = np.zeros_like(allowed)
    records = []
    letters = lettering_zone(guide, lines)
    prints = None
    for (x, y, u, v), part in regions(source, image, allowed, letters, lines, stale):
        if prints is None:
            prints = references()
        m = 90
        a, b = max(0, x - m), max(0, y - m)
        sl = np.s_[b : v + m, a : u + m]
        free = np.zeros(image[sl].shape, bool)
        free[y - b : v - b, x - a : u - a] = part
        s, g, o = (im[sl].astype("f") for im in (source, guide, image))
        zone = letters[sl]
        clean = source_safe[sl]
        gs = blur(g, 2.2)
        flat = blur(s, 2.2)
        # Bring the soft scan to the tone of the sharp print, on art both share.
        same = clean & ~zone & ~free
        if same.sum() > 1500 and gs[same].std() > 4:
            slope, level = np.polyfit(gs[same], flat[same], 1)
            if 0.7 < slope < 1.4:
                gs = (slope * gs + level).clip(0, 255)
                g = (slope * g + level).clip(0, 255)
        fine = blur(g, 1.4)
        # Halftone dots disappear at this scale, but lettering and contours do not.
        truth = ~qa.grow(zone, 2)
        options = [("source", s, clean, np.ones_like(clean), 0.0)]
        for index, (raw, safe, valid) in enumerate(prints):
            d = raw[sl].astype("f")
            usable = safe[sl] & valid[sl]
            shared = usable & clean & ~free & ~zone
            shared &= abs(blur(d, 2.2) - flat) < 26
            if shared.sum() < 1500 or min(d[shared].std(), s[shared].std()) < 4:
                continue
            moved = register(d, s, shared)
            if moved is None:
                continue
            d, shift = moved
            matched = fit(d, s, shared)
            if matched is None or matched[1] < 0.6:
                continue
            art = levels(matched[0], s, shared)
            safe_here = cv2.erode(usable.astype("uint8"), np.ones((3, 3), "uint8")) > 0
            options.append((index, art, safe_here, valid[sl], 25 * (1 - matched[1])))
        cost = np.full((len(options) + 1, *g.shape), 60.0, "f")
        weight = mean(truth.astype("f"), 13) + 1e-3
        offs = []
        for i, (_, art, safe, valid, penalty) in enumerate(options):
            off = abs(flat - gs) if i == 0 else abs(blur(art, 2.2) - gs)
            offs.append(off)
            # Near a letter the scan holds keyline, not art. Judge from its other side.
            local = mean(off * truth, 13) / weight
            # The text detector blocks whole captions. Where the English page shows
            # the same bare art, the space between foreign letters is usable too.
            sharp = blur(art, 1.4) - fine
            foreign = truth & ((off > 24) | (abs(sharp) > 48))
            foreign = cv2.morphologyEx(foreign.astype("uint8"), cv2.MORPH_OPEN, np.ones((3, 3), "uint8"))
            foreign = qa.grow(foreign > 0, 4)
            confirmed = truth & (local < 13)
            cost[i] = np.where(valid & ~foreign & (safe | confirmed), local + penalty, 1e3)
        # Prefer coherent patches over a per-pixel mixture.
        smooth = np.stack([np.minimum(mean(np.minimum(c, 200), 9), 1e3) + (c >= 1e3) * 1e3 for c in cost])
        choice = smooth.argmin(0)
        kept = choice == len(options)
        take = free & ~kept
        # A flat grey patch is a failed repair. Any registered print of the same
        # drawing is better there, even one too soft to pass the detail test.
        flat_o = np.sqrt(np.maximum(0, mean(o * o, 5) - mean(o, 5) ** 2)) < 13
        flat_o &= (o > 55) & (o < 215)
        lively = np.sqrt(np.maximum(0, mean(g * g, 9) - mean(g, 9) ** 2)) > 9
        smudge = cv2.morphologyEx((flat_o & lively & free & kept).astype("uint8"),
                                  cv2.MORPH_OPEN, np.ones((3, 3), "uint8"))
        smudge = qa.grow(smudge > 0, 3) & free & kept
        if smudge.any():
            spare = np.stack([
                np.where(valid & (offs[i] < 48), mean(offs[i], 9) + penalty, 1e3)
                for i, (_, _, _, valid, penalty) in enumerate(options)
            ])
            found = smudge & (spare.min(0) < 60)
            choice = np.where(found, spare.argmin(0), choice)
            take |= found
        if take.sum() < 100:
            continue
        result = o.copy()
        for i, (_, art, *_) in enumerate(options):
            pick = take & (choice == i)
            result[pick] = art[pick]
        # Last check of the patchwork against the English page. A spot which is
        # clearly too light or too dark takes the edition agreeing best there.
        excess = disagreement(result, g) * truth
        wrong = cv2.morphologyEx(((excess > 0) & free).astype("uint8"), cv2.MORPH_OPEN,
                                 np.ones((2, 2), "uint8"))
        wrong = qa.grow(wrong > 0, 6) & free
        if wrong.any():
            rivals = np.stack([
                np.where(valid, mean(disagreement(art, g) * truth, 13) + 0.1 * penalty, 1e3)
                for _, art, _, valid, penalty in options
            ])
            mean_excess = mean(excess, 13)
            # One edition per spot keeps strokes continuous.
            _, spots = cv2.connectedComponents(qa.grow(wrong, 2).astype("uint8"))
            for k in np.unique(spots[wrong]):
                spot = wrong & (spots == k)
                scores = [float(q[spot].mean()) for q in rivals]
                i = int(np.argmin(scores))
                if scores[i] < 0.5 * float(mean_excess[spot].mean()):
                    result[spot] = options[i][1][spot]
                    choice[spot] = i
                    take |= spot
        image[sl][take] = np.rint(result[take]).clip(0, 255)
        used[sl] |= take
        records.append(dict(
            box=[int(x), int(y), int(u), int(v)], pixels=int(free.sum()),
            restored=int(take.sum()),
            editions={str(name): int((take & (choice == i)).sum()) for i, (name, *_) in enumerate(options)},
        ))
    return used, records
