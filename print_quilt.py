"""Rebuild art under removed lettering from the same page, guided by the English scan.

Without a second sharp edition nobody shows the hidden art sharply. The soft English scan
does show what belongs there. Places which look alike in that scan carry alike print, so
small pieces of real print are copied from them and joined where they agree best.
"""

import cv2
import numpy as np

import native
import visual_qa as qa

SIZE, LAP, REACH = 26, 9, 300


def toned(guide, source, clean):
    """The English scan with the contrast of the sharp print, for places without a match."""
    from page_audit import sharpened

    return sharpened(guide, source, clean)


def seam(cost, side):
    """Weights of the new piece across one overlap, cut where both pieces agree best."""
    c = cost if side == "top" else cost.T
    rows, cols = c.shape
    total = c.copy()
    for j in range(1, cols):
        previous = np.pad(total[:, j - 1], 1, constant_values=np.inf)
        total[:, j] += np.minimum(np.minimum(previous[:-2], previous[1:-1]), previous[2:])
    path = np.zeros(cols, int)
    path[-1] = int(np.argmin(total[:, -1]))
    for j in range(cols - 2, -1, -1):
        a, b = max(0, path[j + 1] - 1), min(rows, path[j + 1] + 2)
        path[j] = a + int(np.argmin(total[a:b, j]))
    weight = (np.arange(rows)[:, None] >= path[None]).astype("f")
    return weight if side == "top" else weight.T


def misses(piece, here, guide, hole, top, left):
    """Whether a piece contradicts the English scan where it would be placed."""
    from page_audit import excess

    m = 5
    a, b = max(0, top - m), max(0, left - m)
    window = np.s_[a : top + SIZE + m, b : left + SIZE + m]
    view = guide[window].astype("f").copy()
    inner = np.s_[top - a : top - a + SIZE, left - b : left - b + SIZE]
    view[inner] = np.where(hole[top : top + SIZE, left : left + SIZE], piece, here)
    off = np.abs(excess(view, guide[window])) > 34
    return off[inner].sum() > 14


def rebuild(source, guide, image, hole, clean, limit=20.0, lines=None):
    """Fill the hole. Returns the image and the area which got real print.

    clean marks pixels where the source shows bare art and English shows the same.
    lines marks drawn lines which only the English scan shows. They get no copied pieces.
    """
    height, width = image.shape
    out = image.astype("f")
    soft = hole if lines is None else hole | lines
    out[soft] = toned(guide, source, clean)[soft]
    page = cv2.GaussianBlur(guide.astype("f"), (0, 0), 1.0)
    level = cv2.GaussianBlur(guide.astype("f"), (0, 0), 2.5)
    print_ = source.astype("f")
    done = ~hole
    real = np.zeros(hole.shape, bool)
    dirty = cv2.integral((~clean).astype("uint8"))
    step = SIZE - LAP
    n, labels, stats, _ = cv2.connectedComponentsWithStats(qa.grow(hole, 6).astype("uint8"))
    for k in range(1, n):
        x0, y0, w, h = (int(v) for v in stats[k][:4])
        for top in range(y0 - LAP, y0 + h, step):
            for left in range(x0 - LAP, x0 + w, step):
                t, l = min(max(0, top), height - SIZE), min(max(0, left), width - SIZE)
                cell = np.s_[t : t + SIZE, l : l + SIZE]
                want = hole[cell] & (labels[cell] == k) & ~real[cell]
                if want.sum() < 4:
                    continue
                if lines is not None and lines[cell].mean() > 0.2:
                    continue  # Mixed sources would show inside one drawn stroke.
                a, b = max(0, t - REACH), max(0, l - REACH)
                c, d = min(height, t + SIZE + REACH), min(width, l + SIZE + REACH)
                # Real print which stands around the piece must continue in it.
                known = (done[cell] & (clean[cell] | real[cell])).astype("f")
                rows, cols = c - a - SIZE + 1, d - b - SIZE + 1
                free = (dirty[a + SIZE : a + SIZE + rows, b + SIZE : b + SIZE + cols] - dirty[a : a + rows, b + SIZE : b + SIZE + cols]
                        - dirty[a + SIZE : a + SIZE + rows, b : b + cols] + dirty[a : a + rows, b : b + cols]) == 0
                if native.library():
                    weight = 0.12 * known / max(1.0, known.sum()) if known.mean() > 0.05 else np.zeros_like(known)
                    found = native.best_patch(
                        (page[a:c, b:d], page[cell], np.full_like(known, 1 / SIZE ** 2)),
                        (print_[a:c, b:d], out[cell], weight), free)
                    if found is None:
                        continue
                    i, j, _, look = found
                else:
                    look = cv2.matchTemplate(page[a:c, b:d], page[cell], cv2.TM_SQDIFF) / SIZE ** 2
                    cost = look.copy()
                    if known.mean() > 0.05:
                        edge = cv2.matchTemplate(print_[a:c, b:d], out[cell], cv2.TM_SQDIFF, mask=known)
                        cost += 0.12 * edge / max(1.0, known.sum())
                    cost[~free] = np.inf
                    i, j = divmod(int(np.argmin(cost)), cost.shape[1])
                    if not np.isfinite(cost[i, j]):
                        continue
                    look = look[i, j]
                # Foliage or rock never repeats exactly. There a piece may differ more, as long
                # as it is much closer than chance.
                if np.sqrt(look) > max(limit, 0.62 * page[cell].std()):
                    continue
                tone = np.abs(level[a + i : a + i + SIZE, b + j : b + j + SIZE] - level[cell])
                if tone[want].max() > 40:
                    continue  # Flat black or paper can score well beside a strong edge.
                piece = print_[a + i : a + i + SIZE, b + j : b + j + SIZE]
                here = out[cell]
                if misses(piece, here, guide, hole, t, l):
                    # It lacks a stroke which English shows, or brings one of its own.
                    continue
                gap = np.square(piece - here) + 1
                weight = np.ones((SIZE, SIZE), "f")
                if real[t : t + LAP, l : l + SIZE].mean() > 0.3:
                    weight[:LAP] = np.minimum(weight[:LAP], seam(gap[:LAP], "top"))
                if real[t : t + SIZE, l : l + LAP].mean() > 0.3:
                    weight[:, :LAP] = np.minimum(weight[:, :LAP], seam(gap[:, :LAP], "left"))
                take = hole[cell] & (labels[cell] == k) & (weight > 0.5)
                here[take] = piece[take]
                real[cell] |= take
                done[cell] |= take
    return np.rint(out).clip(0, 255).astype("uint8"), real


def damaged_texture(source, guide, image, letters):
    """Where lettering was removed from textured art, and from drawn lines beside it.

    Balloons and plain paper stay as they are.
    Marks such as ...! which OCR did not report stand on white and must not be redrawn.
    """
    from page_audit import excess

    kernel = np.ones((9, 9), "uint8")
    replaced = qa.grow(cv2.absdiff(image, source) > 24, 3) & ~letters
    plain = (cv2.dilate(guide, kernel) < 14) | (cv2.erode(guide, kernel) > 243)
    middle = ((guide > 22) & (guide < 232) & ~qa.grow(letters, 3)).astype("f")
    room = (~qa.grow(letters, 3)).astype("f")
    texture = cv2.blur(middle, (45, 45)) / (cv2.blur(room, (45, 45)) + 1e-3)
    gap = np.abs(excess(image, guide))
    wrong = qa.grow(gap > 30, 6)
    hole = replaced & ~plain & ((texture > 0.42) | (wrong & (texture > 0.2)))
    # The old fill can stop short of a stroke which English shows beside it.
    short = qa.grow(gap > 34, 5) & qa.grow(replaced, 26) & ~letters
    # Panel borders, balloon outlines, effects and logos were crossed by the same lettering.
    # No other place on the page shows those, so they come from the English scan.
    paper = cv2.blur((guide > 240).astype("f"), (45, 45))
    drawn = replaced & ~plain & (paper < 0.8)
    return hole | short, drawn & ~hole & ~short


def clear_plain(source, guide, image, letters):
    """Remove faint remains of the fill where English shows plain paper or solid black."""
    kernel = np.ones((9, 9), "uint8")
    replaced = qa.grow(cv2.absdiff(image, source) > 24, 3) & ~letters
    out = image.copy()
    out[replaced & (cv2.erode(guide, kernel) > 243)] = 255
    out[replaced & (cv2.dilate(guide, kernel) < 14)] = 0
    return out


def bare_art(source, guide, letters):
    """Source print which shows the same art as English and carries no lettering."""
    from page_audit import excess

    same = (np.abs(excess(source, guide)) < 14) & ~qa.grow(letters, 2)
    return cv2.erode(same.astype("uint8"), np.ones((5, 5), "uint8")) > 0
