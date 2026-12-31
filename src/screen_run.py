"""Continue a dot screen into a hole with real print whose dots stand in step with those around it.

A screen repeats. Moved by one of its periods it lies on itself, so print from further away can be copied by such a
shift and no dot is out of place at the edge of the hole. The shifts are measured on the page, not computed.
"""

import cv2
import numpy as np

import native
import visual_qa as qa

FAR = 176  # Pixels. A shift can be measured well so far, and holes of a line of text are not wider.
ALIKE = 0.62  # Share of its own variation in which a moved screen has to agree with itself,
BEST = 0.94  # and this share of the best agreement: a period of 4.05 pixels fits only some whole numbers of them.
TONE = 11  # Greys by which the copied print may differ from what belongs there.


def soft(image, sigma):
    return cv2.GaussianBlur(image.astype("f"), (0, 0), sigma)


def shifts(print_, clean, far=FAR):
    """[(dy, dx)] by which the screen of the clean print lies on itself, the shortest first."""
    a = (print_.astype("f") - soft(print_, 5)) * clean
    m = clean.astype("f")
    size = [cv2.getOptimalDFTSize(n + far + 1) for n in a.shape]
    fa, fm, fs = (np.fft.rfft2(x, size) for x in (a, m, a * a))
    back = lambda f: np.fft.irfft2(f, size)
    count = back(fm * np.conj(fm))
    sm = back(fs * np.conj(fm))
    # irfft2(fm * conj(fs)) is the time-reverse of irfft2(fs * conj(fm)) mod (H, W).
    ms = np.empty_like(sm)
    ms[0, 0] = sm[0, 0]
    ms[0, 1:] = sm[0, -1:0:-1]
    ms[1:, 0] = sm[-1:0:-1, 0]
    ms[1:, 1:] = sm[-1:0:-1, -1:0:-1]
    agree = back(fa * np.conj(fa)) / np.sqrt(np.maximum(1, sm * ms))
    agree = np.where(count > 1200, agree, 0)
    # Extract the centred [-far..far] wrap-around window directly without copying all of agree via fftshift.
    ah, aw = agree.shape
    cy, cx = ah // 2, aw // 2
    y0, x0 = max(0, cy - far), max(0, cx - far)
    y1, x1 = min(ah, cy + far + 1), min(aw, cx + far + 1)
    rows = np.arange(y0 - cy, y1 - cy) % ah
    cols = np.arange(x0 - cx, x1 - cx) % aw
    near = agree[np.ix_(rows, cols)].astype("f")
    peak = (near >= cv2.dilate(near, np.ones((3, 3), "uint8"))) & (near > ALIKE)
    ys, xs = np.nonzero(peak)
    found = [(int(y) + y0 - cy, int(x) + x0 - cx, float(near[y, x])) for y, x in zip(ys, xs)]
    found = [v for v in found if 6 <= np.hypot(*v[:2])]
    top = max((v[2] for v in found), default=0)
    found = [v for v in found if v[2] >= BEST * top]
    return [v[:2] for v in sorted(found, key=lambda v: np.hypot(*v[:2]))[:400]]


def even(guide, size=11, most=10.0):
    """Where the scan shows one tone or a slow gradient, so nothing but the screen is drawn."""
    level = soft(guide, 2)
    mean = cv2.blur(level, (size, size))
    return np.sqrt(np.maximum(0, cv2.blur(level * level, (size, size)) - mean * mean)) < most


def own_tone(source, aim, letters, *, source_soft=None, letters_g4=None):
    """(how much lighter the print is around each place than the scan says, where it shows the same art without words)."""
    gap = (soft(source, 2.5) if source_soft is None else source_soft) - aim
    words = qa.grow(np.abs(gap) > 45, 9) | (qa.grow(letters, 4) if letters_g4 is None else letters_g4)
    weight = (~words).astype("f")
    share = cv2.blur(weight, (71, 71))
    offset = np.where(share > 0.08, cv2.blur(gap * weight, (71, 71)) / (share + 1e-4), 0)
    return offset, ~words & (np.abs(gap - offset) < 14)


def toned(enlarged, source, guide, letters, tones, *, source_soft=None, letters_g4=None, guide_soft=None):
    """The enlarged scan as light as the print around each place. One edition can print a dark tile lighter."""
    aim = native.interp_256(soft(guide, 2.5) if guide_soft is None else guide_soft, tones)
    offset, _ = own_tone(source, aim, letters, source_soft=source_soft, letters_g4=letters_g4)
    offset = np.where((np.abs(offset) > 6) & (aim > 25) & (aim < 235), np.clip(offset, -40, 40), 0)
    offset = soft(offset, 6)
    share = np.clip((255 - aim - offset) / np.maximum(8, 255 - aim), 0.5, 1.4)
    return np.clip(255 - (255 - enlarged.astype("f")) * share, 0, 255).astype("uint8")


def prepare_fill(source, guide, letters, tones, *, source_soft=None, letters_g4=None):
    """Precompute shared page-level screen fields across repeated fill() calls on the same guide."""
    aim = native.interp_256(soft(guide, 2.5), tones)
    offset, same = own_tone(source, aim, letters, source_soft=source_soft, letters_g4=letters_g4)
    aim = aim + offset
    calm = even(guide)
    return aim, same, calm


def fill(source, guide, page, hole, letters, tones, *, prepared=None, source_soft=None, letters_g4=None):
    """(page with what could be continued of the hole, what that is).

    guide is the scan without thin lines, letters the English lettering, and tones the grey of the print for every
    grey of the scan.
    """
    out, done = page.copy(), np.zeros(hole.shape, bool)
    if not hole.any():
        return out, done
    if prepared is None:
        aim, same, calm = prepare_fill(source, guide, letters, tones,
                                       source_soft=source_soft, letters_g4=letters_g4)
    else:
        aim, same, calm = prepared
    want = hole & calm & ~letters & (aim > 28) & (aim < 246)
    n, labels, stats, _ = cv2.connectedComponentsWithStats(qa.grow(want, 6).astype("uint8"))
    k3 = np.ones((3, 3), "uint8")
    for k in range(1, n):
        x, y, w, h = (int(c) for c in stats[k][:4])
        if (want[y : y + h, x : x + w] & (labels[y : y + h, x : x + w] == k)).sum() < 60:
            continue
        # Tiles of a large hole each with the print around them, since a screen can change along the way.
        for top in range(y, y + h, 160):
            for left in range(x, x + w, 160):
                t, l = max(0, top - FAR), max(0, left - FAR)
                b, r = min(len(page), min(y + h, top + 160) + FAR), min(page.shape[1], min(x + w, left + 160) + FAR)
                box = np.s_[t:b, l:r]
                todo = np.zeros((b - t, r - l), bool)
                ty0, ty1 = top - t, min(y + h, top + 160) - t
                tx0, tx1 = left - l, min(x + w, left + 160) - l
                todo[ty0:ty1, tx0:tx1] = True
                todo &= want[box] & (labels[box] == k) & ~done[box]
                clean = same[box] & ~hole[box] & calm[box]
                if todo.sum() < 20 or clean.sum() < 3000:
                    continue
                print_, level, aim_box = source[box], soft(source[box], 2.5), aim[box]
                rough = cv2.absdiff(print_, cv2.blur(print_, (7, 7)))[clean].mean()
                if rough < 6:
                    continue  # No screen, only paper or black.
                height, width = todo.shape
                ys, xs = np.nonzero(todo)
                # Pad by 1 pixel so MORPH_OPEN sees exact False border pixels instead of OpenCV's +inf border.
                ty0, ty1 = max(0, int(ys.min()) - 1), min(height, int(ys.max()) + 2)
                tx0, tx1 = max(0, int(xs.min()) - 1), min(width, int(xs.max()) + 2)
                out_box, done_box = out[box], done[box]
                for dy, dx in shifts(print_, clean):
                    if not todo[ty0:ty1, tx0:tx1].any():
                        break
                    a, c = max(ty0, -dy), min(ty1, height - dy)
                    e, f = max(tx0, -dx), min(tx1, width - dx)
                    if a >= c or e >= f:
                        continue
                    here, there = np.s_[a:c, e:f], np.s_[a + dy : c + dy, e + dx : f + dx]
                    fits = todo[here] & clean[there] & (np.abs(level[there] - aim_box[here]) < TONE)
                    if fits.sum() < 12:
                        continue
                    # Crumbs of another place would make the screen restless.
                    fits &= cv2.morphologyEx(fits.astype("uint8"), cv2.MORPH_OPEN, k3) > 0
                    out_box[here][fits] = print_[there][fits]
                    done_box[here][fits] = True
                    todo[here][fits] = False
    return out, done
