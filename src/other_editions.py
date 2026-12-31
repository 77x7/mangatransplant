"""Real drawing from other language editions for art the main edition covers with lettering.

Every edition carries its lettering somewhere else. Where another one shows the drawing
itself, its print is better than anything put together from similar places of the page.
"""

import cv2
import numpy as np

import print_quilt
import visual_qa as qa

REACH = 3
SURE = 0.22  # Agreement of the dots around a place from which they tell where its own dots stand.


def matched(print_, source, shared):
    """Another edition's print, filtered so that art both show looks like the source.

    Aligning resamples it, which softens its dots. The filter is fitted on this very page.
    Returns the print and its mean remaining difference, or None without enough shared art.
    """
    ys, xs = np.nonzero(shared)
    if len(ys) < 5000:
        return None
    pick = np.random.default_rng(0).choice(len(ys), min(len(ys), 60000), replace=False)
    ys, xs = ys[pick], xs[pick]
    wide = cv2.copyMakeBorder(print_.astype("f"), *[REACH] * 4, cv2.BORDER_REPLICATE)
    size = 2 * REACH + 1
    rows = np.stack([wide[ys + a, xs + b] for a in range(size) for b in range(size)] + [np.full(len(ys), 255.0)], 1)
    want = source[ys, xs].astype("f")
    weights = np.linalg.solve(rows.T @ rows + 30.0 * len(ys) * np.eye(size * size + 1) * 0.1, rows.T @ want)
    out = cv2.filter2D(print_.astype("f"), -1, weights[:-1].reshape(size, size).astype("f"),
                       delta=float(255 * weights[-1]), borderType=cv2.BORDER_REPLICATE)
    # Print is black or white almost everywhere. A linear filter alone leaves it grey.
    crisp = lambda image, gain: np.clip((image - 128) * gain + 128, 0, 255)
    best = None
    for gain in (1.0, 1.2, 1.45, 1.75):
        error = float(np.abs(crisp(out[ys, xs], gain) - want).mean())
        if best is None or error < best[1] + 0.4:
            best = gain, error
    out = cv2.addWeighted(out, best[0], out, 0, 128 - 128 * best[0], dtype=cv2.CV_8U)  # crisp(), rounded
    return out, best[1]


def plain_screen(guide, *, guide_soft3=None):
    """Even screentone. Print from beside it keeps the dots in step, which a resampled page cannot."""
    level = cv2.GaussianBlur(guide.astype("f"), (0, 0), 3) if guide_soft3 is None else guide_soft3
    mean = cv2.blur(level, (25, 25))
    spread = np.sqrt(np.maximum(0, cv2.blur(level * level, (25, 25)) - mean * mean))
    return (spread < 7) & (mean > 25) & (mean < 243)


def flat_tone(print_):
    """Pixels of smooth grey, also in slivers between drawn lines."""
    ones = np.ones((3, 3), "uint8")
    low, high = cv2.erode(print_, ones), cv2.dilate(print_, ones)
    flat = ((low > 60) & (high < 246) & (high - low < 26)).astype("uint8")
    return cv2.morphologyEx(flat, cv2.MORPH_OPEN, np.ones((3, 3), "uint8")) > 0


def screens(source, flat):
    """Frequencies of the regular dot screens which the source has where the other print is flat."""
    import transplant

    side, found = 128, []
    share = cv2.boxFilter(flat.astype("f"), -1, (side, side), anchor=(0, 0), borderType=cv2.BORDER_CONSTANT)
    share = share[: source.shape[0] - side + 1 : side // 2, : source.shape[1] - side + 1 : side // 2]
    for k in np.argsort(-share, axis=None)[:14]:
        i, j = divmod(int(k), share.shape[1])
        if share[i, j] < 0.08:
            break
        cell = np.s_[i * side // 2 : i * side // 2 + side, j * side // 2 : j * side // 2 + side]
        here = source[cell].astype("f")
        lattice = transplant.screen_lattice(here - cv2.GaussianBlur(here, (0, 0), 2.5), flat[cell])
        if lattice is None:
            continue
        pair = np.linalg.inv(np.column_stack(lattice))
        # The same screen can come with its two directions swapped or turned round.
        same = lambda f, g: min(np.hypot(*(f - g)), np.hypot(*(f + g))) < 0.006
        if not any(all(any(same(f, g) for g in other) for f in pair) for other in found):
            found.append(pair)
    return found[:3]


def refined(pair, fine, learn):
    """The frequencies measured over the whole page, so that they stay in step over a wide gap."""
    ys, xs = np.nonzero(learn)
    pick = np.random.default_rng(0).choice(len(ys), min(len(ys), 40000), replace=False)
    place, value = np.stack([ys[pick], xs[pick]], 1).astype("f"), fine[ys[pick], xs[pick]]
    # Dots of one panel are in step, but not always those of the next. So blocks are added up by size.
    block = (ys[pick] // 256) * 64 + xs[pick] // 256
    offsets = np.array([(a, b) for a in (-1, 0, 1) for b in (-1, 0, 1)])
    out = []
    for f in pair:
        for step in (1 / 1024, 1 / 2048, 1 / 4096, 1 / 8192):
            power = []
            for trial in f + step * offsets:
                angle = 2 * np.pi * (place @ trial.astype("f"))
                power.append(np.hypot(np.bincount(block, value * np.cos(angle)),
                                      np.bincount(block, value * np.sin(angle))).sum())
            f = f + step * offsets[int(np.argmax(power))]
        out.append(f)
    return out


def with_dots(print_, valid, source, clean):
    """Turn the smooth grey of a digital edition into dots in step with those of the source.

    clean marks art both show. It teaches where the dots stand around each place, and what the
    source prints for each grey at each place between the dots. Returns the print and the
    places whose grey found no screen to follow.
    """
    flat = flat_tone(print_) & valid
    # Where the source is as smooth there is nothing to translate.
    learn = flat & clean & ~flat_tone(source)
    # Beside such grey, slivers of it between drawn lines are never flat, but no pen line either.
    middle, near = cv2.medianBlur(print_, 5), cv2.dilate(flat.astype("uint8"), np.ones((41, 41), "uint8")) > 0
    sliver = near & (middle > 50) & (middle < 244) & valid
    area = cv2.dilate((flat | sliver).astype("uint8"), np.ones((5, 5), "uint8")) > 0
    if learn.sum() < 3000:
        return print_, area
    height, width = source.shape
    # The mean of the screen alone. A drawn line beside it would tip the balance of its dots.
    share = cv2.GaussianBlur(learn.astype("f"), (0, 0), 2.5) + 1e-3
    fine = (source - cv2.GaussianBlur(source.astype("f") * learn, (0, 0), 2.5) / share) * learn
    rows, cols = np.arange(height)[:, None], np.arange(width)[None]
    best, waves = np.zeros(source.shape, "f"), np.zeros((2, *source.shape), "f")
    # Sums over a neighbourhood vary slowly, so a quarter of the size is enough for them.
    quarter = lambda a: cv2.resize(a.astype("f"), (width // 4, height // 4), interpolation=cv2.INTER_AREA)
    full = lambda a: cv2.resize(a, (width, height), interpolation=cv2.INTER_LINEAR)

    def around(a):
        """Nearby dots count most. Wide surroundings only help where there are none."""
        small = quarter(a)
        return sum(w * cv2.GaussianBlur(small, (0, 0), r / 4) for r, w in ((14, 1.0), (45, 0.1), (110, 0.01)))

    power, mass = around(learn), around(fine * fine)
    for pair in screens(source, learn):
        parts, trust = [], np.ones(source.shape, "f")
        for f in refined(pair, fine, learn):
            carrier = 2 * np.pi * ((f[0] * rows + f[1] * cols) % 1.0).astype("f")
            real, imag = around(fine * np.cos(carrier)), around(-fine * np.sin(carrier))
            trust = np.minimum(trust, full(np.hypot(real, imag) / np.sqrt(mass * power + 1e-6)))
            parts.append(((carrier + np.arctan2(full(imag), full(real))) / (2 * np.pi)) % 1.0)
        better = trust > best
        best[better] = trust[better]
        for wave, part in zip(waves, parts):
            wave[better] = part[better]
    sure = best > SURE
    steps = 8
    u, v = (np.minimum((w * steps).astype(int), steps - 1) for w in waves)
    grey = np.minimum(print_.astype(int) // 8, 31)
    index = (grey * steps + u) * steps + v
    pick = cv2.dilate(learn.astype("uint8"), np.ones((5, 5), "uint8")).astype(bool) & clean & valid & sure
    count = np.bincount(index[pick], minlength=32 * steps * steps).reshape(32, steps, steps).astype("f")
    ink = np.bincount(index[pick], source[pick].astype("f"), minlength=32 * steps * steps).reshape(32, steps, steps).astype("f")
    # Greys seen too seldom are filled in from their neighbours.
    for a in (count, ink):
        smooth = cv2.GaussianBlur(a.reshape(32, -1), (1, 5), 0.8, borderType=cv2.BORDER_CONSTANT).reshape(a.shape)
        a += 0.05 * smooth
    table = np.where(count > 2, ink / np.maximum(count, 1e-3), np.nan).ravel()
    drawn = table[index]
    middle = (print_ > 48) & (print_ < 246)  # Paper and solid ink are right as they are.
    area &= middle
    use = area & sure & np.isfinite(drawn)
    out = np.where(use, np.nan_to_num(drawn), print_).clip(0, 255).astype("uint8")
    return out, area & ~use


def panels_in_place(print_, valid, source, side=160, reach=36, *, source_soft15=None, source_small15=None):
    """Move panels which another edition prints a little elsewhere, and drop what fits nowhere near.

    One edition can be cut anew for its book, so a page which fits as a whole can hold a panel
    which is off by a few letters' height.
    """
    height, width = source.shape
    soft = lambda image: cv2.GaussianBlur(image.astype("f"), (0, 0), 1.5)
    a = soft(source) if source_soft15 is None else source_soft15
    b = soft(print_ if print_.dtype == np.uint8 else np.clip(print_, 0, 255))
    halved = lambda image: cv2.resize(image, (width // 2, height // 2), interpolation=cv2.INTER_AREA)
    small = halved(a) if source_small15 is None else source_small15
    near, half, far = halved(b), side // 2, reach // 2
    near = cv2.copyMakeBorder(near, *[far] * 4, cv2.BORDER_REPLICATE)
    tops, lefts = range(0, height - side + 1, half), range(0, width - side + 1, half)
    moves, moved = np.zeros((len(tops), len(lefts), 2), "f"), np.zeros((len(tops), len(lefts)), bool)
    v_int = cv2.integral(valid.astype("uint8"))
    v_min = 0.9 * side * side
    for i, top in enumerate(tops):
        y = top // 2
        v_t, v_b = v_int[top], v_int[top + side]
        for j, left in enumerate(lefts):
            if v_b[left + side] - v_t[left + side] - v_b[left] + v_t[left] < v_min:
                continue
            x = left // 2
            cell = small[y : y + half, x : x + half]
            if cell.std() < 25:
                continue
            here = float(cv2.matchTemplate(near[y + far : y + far + half, x + far : x + far + half], cell,
                                           cv2.TM_CCOEFF_NORMED)[0, 0])
            if here > 0.85:
                continue
            found = cv2.matchTemplate(near[y : y + half + 2 * far, x : x + half + 2 * far], cell, cv2.TM_CCOEFF_NORMED)
            _, best, _, (u, v) = cv2.minMaxLoc(found)
            if best > max(0.45, here + 0.1):
                moves[i, j], moved[i, j] = (2 * (u - far), 2 * (v - far)), True
    # Neighbours in one panel move together. A single place can look alike by chance.
    alike = np.zeros(moved.shape, int)
    for i, j in zip(*np.nonzero(moved)):
        near = np.s_[max(0, i - 1) : i + 2, max(0, j - 1) : j + 2]
        alike[i, j] = (moved[near] & (np.abs(moves[near] - moves[i, j]).max(2) <= 3)).sum()
    crowd = cv2.boxFilter(moved.astype("f"), -1, (3, 3), normalize=False, borderType=cv2.BORDER_CONSTANT)
    lost = moved & (alike < 3) & (crowd > 3.5)
    moved &= alike >= 3
    if not moved.any():
        # Where no panel stands elsewhere, the edition has the same layout, and what does not fit is
        # its own lettering, such as a closing strip. Others see that by themselves.
        return print_, valid
    out, sure = print_.copy(), valid.copy()
    for i, j in zip(*np.nonzero(lost)):  # Drawn anew at another size, or bent. It fits nowhere as a whole.
        sure[tops[i] : tops[i] + side, lefts[j] : lefts[j] + side] = False
    error = cv2.blur(np.abs(a - b), (41, 41))
    room = reach + 4
    wide = cv2.copyMakeBorder(b, *[room] * 4, cv2.BORDER_REPLICATE)
    for i, j in zip(*np.nonzero(moved)):  # To the pixel, which half the size does not tell.
        x, y = (int(m) + room - 2 for m in moves[i, j])
        around = wide[tops[i] + y : tops[i] + y + side + 4, lefts[j] + x : lefts[j] + x + side + 4]
        cell = a[tops[i] : tops[i] + side, lefts[j] : lefts[j] + side]
        *_, (u, v) = cv2.minMaxLoc(cv2.matchTemplate(around, cell, cv2.TM_CCOEFF_NORMED))
        moves[i, j] = x + u - room, y + v - room
    done = np.unique(moves[moved].astype(int), axis=0)
    for x, y in done:
        zone = np.zeros(source.shape, bool)
        for i, j in zip(*np.nonzero(moved & (np.abs(moves - (x, y)).max(2) <= 3))):
            zone[max(0, tops[i] - 40) : tops[i] + side + 40, max(0, lefts[j] - 40) : lefts[j] + side + 40] = True
        shift = np.float32([[1, 0, -x], [0, 1, -y]])
        other = cv2.warpAffine(print_, shift, (width, height), borderValue=0)
        there = cv2.warpAffine(valid.astype("uint8"), shift, (width, height), flags=cv2.INTER_NEAREST) > 0
        miss = cv2.blur(np.abs(a - soft(np.clip(other, 0, 255))), (41, 41))
        take = zone & (miss < error)
        out[take], sure[take], error[take] = other[take], there[take], miss[take]
    return out, sure


def as_print(print_, valid, source, *, source_soft15=None, source_small15=None, source_flat=None, source_soft3=None):
    """An aligned edition ready to lend its art: smoothed shading becomes dots again, or is left out."""
    print_, valid = panels_in_place(print_, valid, source, source_soft15=source_soft15, source_small15=source_small15)
    grey = print_ if print_.dtype == np.uint8 else np.clip(print_, 0, 255).astype("uint8")
    src_f = flat_tone(source) if source_flat is None else source_flat
    own, other = float((src_f & valid).mean()), float((flat_tone(grey) & valid).mean())
    if other < 0.003 or other < 3 * own:
        return print_, valid
    soft = lambda image: cv2.GaussianBlur(image.astype("f"), (0, 0), 3)
    src_s3 = soft(source) if source_soft3 is None else source_soft3
    clean = cv2.erode(((np.abs(soft(grey) - src_s3) < 22) & valid).astype("uint8"), np.ones((9, 9), "uint8")) > 0
    out, lost = with_dots(grey, valid, source, clean)
    lost = cv2.morphologyEx(lost.astype("uint8"), cv2.MORPH_OPEN, np.ones((3, 3), "uint8"))
    return out.astype(print_.dtype), valid & ~(cv2.dilate(lost, np.ones((9, 9), "uint8")) > 0)


def fill(source, guide, image, hole, letters, donors, worst=26.0, least=60, lines=None, last=None, *,
         guide_soft3=None):
    """Put the drawing of other editions into the hole. Returns the image and what is filled.

    lines marks thin drawn lines. One edition has to show such a line as a whole.
    last is an enlarged scan and where it holds. It draws what no edition shows.
    """
    clean = print_quilt.bare_art(source, guide, letters)
    ready = []
    for donor in donors:
        if donor is None:
            continue
        print_, valid = np.clip(donor[0], 0, 255).astype("uint8"), donor[1]
        bare = print_quilt.bare_art(print_, guide, letters) & valid
        shared = bare & clean
        if not (found := matched(print_, source, shared)) or found[1] > worst:
            continue
        # A page can fit as a whole and still be off in one corner.
        both = shared.astype("f")
        off = cv2.blur(np.abs(found[0].astype("f") - source) * both, (91, 91))
        off /= cv2.blur(both, (91, 91)) + 1e-3
        ready.append((found[1], found[0], bare & (off < 1.5 * worst)))
    out, filled = image.copy(), np.zeros(hole.shape, bool)
    plain_scr = plain_screen(guide, guide_soft3=guide_soft3)
    wanted = hole & ~plain_scr
    if lines is not None:
        count, strokes, sizes, _ = cv2.connectedComponentsWithStats((lines & ~hole).astype("uint8"))
    ready.sort(key=lambda r: r[0])
    if last is not None:
        ready.append((np.inf, last[0], print_quilt.bare_art(last[0], guide, letters) & last[1]))
    for _, print_, bare in ready:
        # Crumbs of print between other fill would break up thin lines.
        part = wanted & bare & ~filled
        solid = cv2.morphologyEx(part.astype("uint8"), cv2.MORPH_OPEN, np.ones((9, 9), "uint8"))
        part &= cv2.dilate(solid, np.ones((5, 5), "uint8")) > 0
        if lines is not None:
            free = bare & ~filled
            whole = np.bincount(strokes[free], minlength=count) > 0.97 * sizes[:, 4]
            whole[0] = False
            part |= whole[strokes] & free
        n, labels, stats, _ = cv2.connectedComponentsWithStats(part.astype("uint8"))
        part &= (stats[:, 4] >= least)[labels]
        out[part] = print_[part]
        filled |= part
    if filled.any():
        # Crumbs of the old fill between good print show as specks.
        old = qa.grow(cv2.absdiff(image, source) > 24, 3) & ~qa.grow(letters, 2) & ~filled & ~plain_scr
        old &= cv2.dilate(filled.astype("uint8"), np.ones((25, 25), "uint8")) > 0
        if old.any():
            soft = lambda a: cv2.GaussianBlur(a.astype("f"), (0, 0), 1.2)
            soft_guide = soft(guide)
            off = lambda a: cv2.blur(np.abs(soft(a) - soft_guide), (5, 5))
            off_out = None
            for _, print_, bare in ready:
                # Bare art keeps away from every small difference. Here it only has to be no worse.
                valid = cv2.morphologyEx(bare.astype("uint8"), cv2.MORPH_CLOSE, np.ones((21, 21), "uint8")) > 0
                cand = old & valid & ~filled
                if not cand.any():
                    continue
                if off_out is None:
                    off_out = off(out)
                part = cand & (off(print_) <= off_out + 2)
                if part.any():
                    out[part] = print_[part]
                    filled |= part
                    off_out = None
    return out, filled
