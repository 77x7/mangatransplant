"""Local comic lettering detection, independent of the transcription engine."""
import hashlib
import json
import os
from pathlib import Path
import threading
import time

import cv2
import numpy as np


class Detector:
    """Batch full-page views and cache detections by pixels, model and precision."""

    def __init__(self, weights, cache, device=None):
        import torch
        import english_print
        english_print._enable_blocking_cuda_sync(torch)
        from transformers import RTDetrV2ForObjectDetection

        self.device = device or ('cuda' if torch.cuda.is_available() else 'cpu')
        self.dtype = torch.float16 if self.device == 'cuda' else torch.float32
        self.cache = Path(cache)
        self.cache.mkdir(exist_ok=True, parents=True)
        self.lock = threading.Lock()
        self.model = RTDetrV2ForObjectDetection.from_pretrained(
            str(weights), local_files_only=True, use_safetensors=True).eval().to(self.device, self.dtype)
        key = hashlib.sha256(f'v1:{self.device}:{self.dtype}'.encode())
        for filename in ['config.json', 'model.safetensors']:
            with (Path(weights) / filename).open('rb') as f:
                for block in iter(lambda: f.read(1 << 20), b''):
                    key.update(block)
        self.prefix = key.digest()
        self.seconds = self.inferred = self.hits = 0

    def detect(self, images):
        import torch

        views = [cv2.resize(im, (640, 640), interpolation=cv2.INTER_AREA) for im in images]
        with self.lock, torch.inference_mode():
            paths = [self.cache / (hashlib.sha256(self.prefix + v.tobytes()).hexdigest() + '.json')
                     for v in views]
            missing = [i for i, p in enumerate(paths) if not p.is_file()]
            self.hits += len(views) - len(missing)
            for start in range(0, len(missing), 4):
                ids = missing[start:start+4]
                t0 = time.perf_counter()
                batch = torch.from_numpy(np.stack([views[i] for i in ids])).to(self.device, self.dtype)
                inputs = batch[:, None].expand(-1, 3, -1, -1).contiguous() / 255
                result = self.model(pixel_values=inputs)
                scores, kinds = result.logits.float().sigmoid().max(-1)
                rows = torch.cat((result.pred_boxes.float(), scores[..., None], kinds[..., None]), -1)
                rows = rows.cpu().numpy()
                if not np.isfinite(rows).all():
                    raise ValueError('Non-finite comic detector predictions')
                self.seconds += time.perf_counter() - t0
                self.inferred += len(ids)
                for i, values in zip(ids, rows):
                    tmp = paths[i].with_suffix(f'.{os.getpid()}.tmp')
                    tmp.write_text(json.dumps(values[values[:, 4] >= .12].tolist()))
                    tmp.replace(paths[i])
            detections = []
            for im, path in zip(images, paths):
                h, w = im.shape
                detections.append([(round(x*w), round(y*h), round(a*w), round(b*h), round(s, 3), int(k))
                                   for x, y, a, b, s, k in json.loads(path.read_text())])
            return detections

    def page(self, image):
        """Overlapping local views prevent small tilted notes disappearing on spreads."""
        h, w = image.shape
        side = min(w, round(h * .42))
        xs = np.linspace(0, w-side, 1 + int(np.ceil((w-side)/(.78*side))), dtype=int)
        ys = np.linspace(0, h-side, 1 + int(np.ceil((h-side)/(.78*side))), dtype=int)
        offsets = [(0, 0)] + [(int(x), int(y)) for y in ys for x in xs]
        views = [image] + [image[y:y+side, x:x+side] for x, y in offsets[1:]]
        candidates = []
        for (x, y), rows in zip(offsets, self.detect(views)):
            for u, v, a, b, s, k in rows:
                if min(a, b) < 6:
                    continue
                candidates.append((u+x, v+y, a, b, s, k))
        return candidates


def effects(source, english, hybrid, detections, protected=None):
    """Segment source-only strokes, then pair them with isolated added lettering.

    A second tile can put the same label in a slightly different box. Require
    agreement on the *changed component*, never erase an entire detector box.
    """
    original, output, donor = detections
    scale = len(source) / 2100
    changed = cv2.absdiff(source, hybrid)
    close = max(2, round(5*scale))
    joined = cv2.dilate((changed > 30).astype('uint8'), np.ones((2*close+1,)*2, 'uint8'))
    _, groups, stats, _ = cv2.connectedComponentsWithStats(joined)
    mask = np.zeros_like(source, bool)
    pairs = []
    for x, y, w, h, score, kind in sorted(output, key=lambda r: -r[4]):
        if (kind != 2 or score < .18 or not 30*scale < w < 155*scale or not 14*scale < h < 102*scale
                or not (0 <= x < source.shape[1] and 0 <= y < len(source))):
            continue
        if not any(k == 2 and abs(x-u) < .28*w and abs(y-v) < .4*h
                   for u, v, a, b, _, k in donor):
            continue
        # A confirmed source paragraph at this location needs translation.
        # Restoring it would put the Portuguese words back into the page.
        if any(s >= .7 and abs(x-u) < a/2 and abs(y-v) < b/2
               for u, v, a, b, s, k in original):
            continue
        # A speech balloon or a paragraph may include a small detection.
        if any(s > (.78 if k == 2 else .55) and abs(x-u) < a/2 and abs(y-v) < b/2 and
               (k != 2 or (a*b > 3*w*h and b > 1.6*h)) for u, v, a, b, s, k in output):
            continue
        index = groups[y, x]
        if not index or mask[y, x]:
            continue
        left, top, width, height, _ = map(int, stats[index])
        if width > 1.45*w or height > 1.55*h or width < .6*w or height < .5*h:
            continue
        sl = np.s_[top:top+height, left:left+width]
        add = groups[sl] == index
        # An annotation over solid black can create a false source-only silhouette.
        if (source[sl][add] < 40).mean() > .85:
            continue
        if (protected is not None and protected[sl][add].any()) or (changed[sl][add] > 45).sum() < .08*w*h:
            continue
        # A redraw has a group of substantial, closely spaced ink strokes
        # present in both the Portuguese print and the current composite.
        radius = round(.15*len(source))
        x0, y0 = max(0, x-radius), max(0, y-radius)
        zone = np.s_[y0:y+radius, x0:x+radius]
        ink = (source[zone] < 95) & (english[zone] > 155) & (changed[zone] < 10)
        ink = cv2.morphologyEx(ink.astype('uint8'), cv2.MORPH_OPEN, np.ones((3, 3), 'uint8'))
        _, parts, boxes, _ = cv2.connectedComponentsWithStats(cv2.dilate(ink, np.ones((21, 21), 'uint8')))
        counts = np.bincount(parts[ink > 0], minlength=len(boxes))
        for j in np.argsort(-counts):
            if counts[j] < max(800*scale**2, .19*w*h):
                break
            a, b, rw, rh, _ = map(int, boxes[j])
            if a+x0 <= x <= a+x0+rw and b+y0 <= y <= b+y0+rh:
                continue
            if min(rw, rh) < 62*scale or max(rw, rh) > 4*min(rw, rh):
                continue
            if max(rw, rh) < .8*w or max(rw, rh) > .19*len(source):
                continue
            mask[sl] |= add
            pairs.append(dict(box=[left, top, left+width, top+height],
                              redraw=[x0+a, y0+b, x0+a+rw, y0+b+rh],
                              ink=int(counts[j]), confidence=score))
            break
    return mask, pairs


def restore_art(source, english, image, donors, patches, letters, fit, protected=None, *, target_mask=None, preblend=False):
    """Reconstruct exposed print from two agreeing editions and the English reference."""
    done = np.zeros_like(source, bool)
    if len(donors) < 2 or not patches:
        return done
    avoid = np.zeros_like(done) if protected is None else protected.copy()
    for x, y, u, v in letters:
        avoid[max(0,y-3):v+3, max(0,x-3):u+3] = True
    for x, y, w, h, count in patches:
        left, top = max(0, x-90), max(0, y-90)
        sl = np.s_[top:y+h+90, left:x+w+90]
        s, g, o = [a[sl].astype(np.float32) for a in (source, english, image)]
        blur = lambda a: cv2.GaussianBlur(a, (0, 0), 1.8)
        avg = lambda a: cv2.blur(a, (9, 9))
        target = np.zeros_like(s, bool)
        target[max(0,y-top-16):y+h-top+16, max(0,x-left-16):x+w-left+16] = True
        target &= ~avoid[sl] & ~done[sl]
        if not preblend:
            target &= avg(np.abs(o-s)) > 8
        if target_mask is not None:
            target &= target_mask[sl]
        if not target.any():
            continue
        ref = blur(g)
        blur_s = blur(s)
        sample = (np.abs(blur_s-ref) < 22) & (s == o) & ~avoid[sl]
        if preblend:
            sample &= ~target
        candidates = []
        for donor, valid in donors:
            shared = sample & valid[sl]
            if shared.sum() < 2500 or s[shared].std() < 22:
                continue
            matched = fit(donor[sl].astype(np.float32), s, shared)
            if matched is None:
                continue
            art, corr = matched
            # Calibrate the paper white separately. The tone fit on ink and
            # midtones can leave a grey rectangle on the exposed margin.
            paper = (blur_s >= 250) & shared & (s >= 250) & (art > 225)
            if paper.sum() >= 500 and np.mean(np.abs(art[shared]-s[shared])) > 1:
                white = np.median(art[paper])
                art = np.minimum(255, art * (np.median(s[paper])/white))
                detail = art - cv2.GaussianBlur(art, (0, 0), .8)
                art = np.clip(art + .65*detail, 0, 255)
            candidates.append((corr, art, blur(art), valid[sl]))
        current_error = np.abs(blur(o)-ref)
        for quality, art, tone, valid in sorted(candidates, key=lambda row: -row[0]):
            if quality < .78:
                break
            agree = np.zeros_like(target)
            for _, other, mean, ok in candidates:
                if other is not art:
                    agree |= ok & ((avg(np.abs(art-other)) < 24) if preblend else True) & (avg(np.abs(tone-mean)) < 14) & (np.abs(tone-mean) < 33)
            # Reject a donor's own lettering and the fringe of its outline.
            error = np.abs(tone-ref)
            safe = agree & valid & (avg(error) < 24) & (error < 52)
            safe = cv2.erode(safe.astype(np.uint8), np.ones((3, 3), np.uint8)) > 0
            take = target & safe & (error <= current_error + 20)
            # Keep solid black areas solid even if the neighbouring dots
            # required a small brightness offset in the fitted reference.
            take &= ~((o < 8) & (art < 25))
            image[sl][take] = np.rint(art[take]).astype(np.uint8)
            done[sl] |= take
            target &= ~take
    return done


def clean_background(source, guide, image, valid, patches, api, *, grid_only=False):
    """Try a measured grid first. Accept model texture only on smooth, supported tones."""
    counts = {'grid': 0, 'stipple': 0, 'model': 0}
    for x, y, w, h, _ in patches:
        x0, y0 = max(0, x-85), max(0, y-85)
        sl = np.s_[y0:y+h+85, x0:x+w+85]
        s, g, o = [a[sl].astype(np.float32) for a in (source, guide, image)]
        tone = cv2.GaussianBlur(g, (0, 0), 2.5)
        flat = cv2.morphologyEx(tone, cv2.MORPH_GRADIENT, np.ones((9, 9), np.uint8)) < 26
        target = np.zeros_like(s, bool)
        target[y-y0:y+h-y0, x-x0:x+w-x0] = True
        target &= valid[sl] & flat & (tone > 110) & (tone < 240)
        target &= cv2.blur(np.abs(s-o), (9, 9)) > 13
        if target.sum() < 150:
            continue
        avoid = (s != o) | ~valid[sl]
        screen, used = api.phase_screens(s, g, target, avoid)
        used &= target
        image[sl][used] = np.rint(screen[used]).clip(0, 255).astype(np.uint8)
        counts['grid'] += int(used.sum())
        if grid_only:
            continue
        target &= ~used
        # Random stipple has no phase. Sample only from flat, unlettered
        # patches of real dots, excluding hatching and connected strokes.
        if not used.any() and target.sum() >= 350:
            smooth = cv2.GaussianBlur(s, (0, 0), 3)
            variation = cv2.morphologyEx(smooth, cv2.MORPH_GRADIENT, np.ones((9, 9), np.uint8))
            _, dots, stats, _ = cv2.connectedComponentsWithStats((s < 140).astype(np.uint8))
            marks = stats[dots, cv2.CC_STAT_AREA]
            sample = ~avoid & (variation < 33) & (smooth > 145) & (smooth < 239)
            sample &= ((dots == 0) | (marks < 24)) & (np.abs(smooth-tone) < 30)
            sample &= cv2.blur(np.abs(s-smooth), (11, 11)) > 24
            if sample.sum() >= 1500 and api.screen_lattice(s, sample) is None:
                bias = np.median(smooth[sample] - tone[sample])
                near = cv2.distanceTransform((~sample).astype(np.uint8), cv2.DIST_L2, 5)
                wanted = target & (near <= 64) & (np.abs(tone+bias-np.median(smooth[sample])) < 18)
                if wanted.sum() > 250:
                    base = cv2.cvtColor(s, cv2.COLOR_GRAY2BGR)
                    patch, taken = api.fill_patches(base, s, tone+bias, wanted, ~sample, occluded=avoid)
                    image[sl][taken] = patch[..., 0][taken].astype(np.uint8)
                    counts['stipple'] += int(taken.sum())
                    target &= ~taken
        # An isolated fleck is too little evidence to generate texture.
        target = cv2.morphologyEx(target.astype(np.uint8), cv2.MORPH_OPEN, np.ones((5, 5), np.uint8)) > 0
        if target.sum() < 300:
            continue
        fill = api.model_fill(image[sl].astype(np.float32), g, target)
        if fill is None:
            continue
        ok = api.rebuild_ok(fill, g, s, target, avoid | target)
        # Reject dark invented contours, brightness drift and new blur.
        smoothed = cv2.GaussianBlur(fill, (0, 0), 2.5)
        texture = cv2.blur(np.abs(fill-smoothed), (13, 13))
        ok &= target & (np.abs(smoothed-tone) < 24) & (texture > 22)
        ok &= texture > cv2.blur(np.abs(o-cv2.GaussianBlur(o, (0, 0), 2.5)), (13, 13))
        image[sl][ok] = fill[ok].round().clip(0, 255).astype(np.uint8)
        counts['model'] += int(ok.sum())
    return counts


def continue_stipple(source, guide, image, patches, valid, confirmed, api):
    """Bridge short gaps between registered dots with equally light printed patches."""
    total = 0
    for x, y, w, h, _ in patches:
        sl = np.s_[max(0, y-65):y+h+65, max(0, x-65):x+w+65]
        if confirmed[sl].sum() < 800:
            continue
        tone = cv2.GaussianBlur(guide[sl].astype(np.float32), (0, 0), 3)
        light = (tone > 195) & (tone < 239)
        flat = cv2.morphologyEx(tone, cv2.MORPH_GRADIENT, np.ones((7, 7), np.uint8)) < 29
        out = image[sl].astype(np.float32)
        _, ids, stats, _ = cv2.connectedComponentsWithStats((out < 155).astype(np.uint8))
        clean = confirmed[sl] & light & ((ids == 0) | (stats[ids, 4] <= 17))
        missing = flat & light & valid[sl] & ~confirmed[sl]
        missing &= cv2.blur(clean.astype(np.float32), (43, 43)) > .12
        missing &= cv2.blur(cv2.absdiff(source[sl], image[sl]), (9, 9)) > 15
        if missing.sum() < 300 or clean.sum() < 1500 or api.screen_lattice(out, clean) is not None:
            continue
        # Entire 7px samples must belong to confirmed art. A regular grid
        # needs a phase fit instead. Keep the search local in space and tone.
        mean = cv2.blur(out, (7, 7))
        variance = cv2.blur(out*out, (7, 7)) - mean*mean
        sample = cv2.erode(clean.astype(np.uint8), np.ones((7, 7), np.uint8), borderValue=0)
        cy, cx = np.where((sample > 0) & (variance > 38**2) & (mean > 183))
        if len(cy) < 20:
            continue
        levels = mean[cy, cx]
        for top, left in np.unique(np.argwhere(missing)//7, axis=0)*7:
            if top+7 > len(out) or left+7 > out.shape[1]:
                continue
            dst = np.s_[top:top+7, left:left+7]
            cost = (cy-top-3)**2 + (cx-left-3)**2 + 9*(levels-tone[top+3, left+3])**2
            # Match the distribution across the seam, including the
            # part of this tile that has already been reconstructed.
            shortlist = np.argsort(cost)[:16]
            local = tone[dst]
            known = ~missing[dst]
            for idx in shortlist:
                sample = out[cy[idx]-3:cy[idx]+4, cx[idx]-3:cx[idx]+4]
                if known.any():
                    delta = sample[known] - image[sl][dst][known]
                    cost[idx] += .12*np.mean(delta**2)
                cost[idx] += 4*(sample.mean()-local.mean())**2
            j = shortlist[cost[shortlist].argmin()]
            if cost[j] > 65**2:
                continue
            patch = out[cy[j]-3:cy[j]+4, cx[j]-3:cx[j]+4]
            take = missing[dst]
            image[sl][dst][take] = patch[take].astype(np.uint8)
            total += int(take.sum())
    return total


def restore_strokes(source, guide, image, enhanced, patches, valid):
    """Restore faded hatching only where the native guide confirms stroke direction."""
    count = 0
    for x, y, w, h, _ in patches:
        sl = np.s_[max(0, y-70):y+h+70, max(0, x-70):x+w+70]
        s, g, o, sr = [a[sl].astype(np.float32) for a in (source, guide, image, enhanced)]
        avg = lambda a: cv2.blur(a, (15, 15))
        blur = lambda a: cv2.GaussianBlur(a, (0, 0), 1.2)

        def direction(a):
            dx = cv2.Sobel(a, -1, 1, 0)
            dy = cv2.Sobel(a, -1, 0, 1)
            power = avg(dx*dx + dy*dy) + 1
            return avg(dx*dx - dy*dy)/power, avg(2*dx*dy)/power

        gx, gy = direction(g)
        sx, sy = direction(blur(sr))
        # Structure tensors ignore polarity, so opposite edges of one thin
        # stroke reinforce each other. Isotropic screens have no reliable axis.
        aligned = gx*sx + gy*sy > .22
        # Cross-hatching has no dominant direction. Accept it only if its
        # actual edges, including polarity, coincide in the native scan.
        a, b = g - blur(g), blur(sr) - blur(blur(sr))
        power = avg(a*a)
        correlated = (power > 36) & (avg(a*b) > .86*np.sqrt(power*avg(b*b) + 1))
        aligned |= correlated
        aligned = cv2.morphologyEx(aligned.astype(np.uint8), cv2.MORPH_CLOSE,
                                   np.ones((9, 9), np.uint8)) > 0
        paper = cv2.dilate(sr, np.ones((9, 9), np.uint8)) > 210
        target = valid[sl] & aligned & paper & (avg(np.abs(s-o)) > 5)
        target &= (avg(np.abs(o-blur(o))) < 35) & (avg(g) > 105)
        ink = np.clip(sr + 1.9*(sr - cv2.GaussianBlur(sr, (0, 0), .85)), 0, 255)
        # Check local tone and reject invented dark strokes on blank paper.
        target &= (avg(np.abs(blur(ink)-g)) < 25) & (np.abs(blur(ink)-g) < 62)
        target &= (g < 235) | (ink > 200)
        confidence = cv2.GaussianBlur(target.astype(np.float32), (0, 0), 3)
        alpha = np.minimum(1, confidence*1.32)
        # Taper across the outer margin so the repair has no rectangular edge.
        yy, xx = np.ogrid[:len(o), :o.shape[1]]
        margin = np.minimum(np.minimum(yy, len(o)-1-yy), np.minimum(xx, o.shape[1]-1-xx))
        alpha *= np.minimum(1, margin/28)
        new = o + (ink-o)*alpha
        image[sl][target] = new[target].round().astype(np.uint8)
        count += int(target.sum())
    return count


def restore_effect_contours(image, source, labels, dialogue, letters):
    """Recover long source contours cut by clearing a pair of donor sounds."""
    for token, cx, cy, w, h, _, _ in labels:
        if not (len(token) >= 6 and token == token[:len(token)//2]*2
                and h > .025*len(source) and w > 3*h):
            continue
        x0, y0 = max(0, round(cx-w)), max(0, round(cy-3*h))
        sl = np.s_[y0:round(cy+3*h),x0:round(cx+w)]
        s, o = source[sl], image[sl]
        # Balloon interiors include their ink rim in the broad speech
        # mask. Use actual source and English type bounds instead.
        free = np.ones_like(o, bool)
        for line in dialogue:
            x,y,a,b = (line[k] for k in ("x","y","w","h"))
            rect = ((x+a/2-x0, y+b/2-y0), (a+8,b+8), float(np.degrees(line.get("r",0))))
            cv2.fillConvexPoly(free.view(np.uint8), cv2.boxPoints(rect).astype(np.int32), 0)
        for x,y,u,v in letters:
            if u > x0 and v > y0:
                free[max(y-y0,0):v-y0, max(x-x0,0):u-x0] = False
        # A panel border or balloon outline extends well beyond the
        # lettering. Do not reinstate isolated strokes from another word.
        _, ids, stats, _ = cv2.connectedComponentsWithStats((s < 100).astype(np.uint8))
        contour = np.maximum(stats[:,2], stats[:,3]) > 1.35*h
        contour[0] = False
        yy, xx = np.ogrid[:len(s), :s.shape[1]]
        near = (np.abs(xx+x0-cx) < .7*w) & (np.abs(yy+y0-cy) < 1.35*h)
        selected = contour[ids] & near & (o > s)
        take = cv2.dilate(selected.astype(np.uint8), np.ones((5,5), np.uint8)) > 0
        o[take & free] = s[take & free]


def edge_fragments(source, guide, image, letters, labels, suppressed):
    """Remove a clipped second glyph at a page edge beside a confirmed redraw."""
    import visual_qa
    scale = len(source)/2100
    records = []
    if not labels or not suppressed:
        return records
    for issue in visual_qa.displaced_annotations(source, guide, image):
        x, y, u, v = issue["box"]
        if min(x, y, source.shape[1]-u, len(source)-v) > 15*scale:
            continue
        if any(a < u and b < v and c > x and d > y for a,b,c,d in letters):
            continue
        # Both the retained display label and its suppressed counterpart
        # must belong to this corner of the panel.
        near = [r for r in labels if min(r[3:5]) > 40*scale and
                np.hypot(r[1]-(x+u)/2, r[2]-(y+v)/2) < 260*scale]
        if not any(np.hypot(cx-a, cy-b) < 130*scale and len(text) >= 3
                   for _,cx,cy,*_ in near for a,b,_,_,text in suppressed):
            continue
        sl = np.s_[y:v,x:u]
        s, g, o = source[sl], guide[sl], image[sl]
        new = (o < 110) & (s > 220)
        if (s > 240).mean() < .9 or new.sum() < 100*scale**2 or (g[new] < 170).mean() < .85:
            continue
        if ((s < 120) & (o > 180)).sum() > .05*new.sum():
            continue
        image[sl] = s
        records.append(dict(box=[x,y,u,v], mode="edge fragment"))
    return records


def exposed_print(source, guide, image, letters, avoid):
    """Find printed art exposed by shorter captions, including coarse dark fills."""
    import visual_qa

    # Texture energy alone misses blocky fills that have plenty of contrast.
    # Only request registered print here, never synthesize from these boxes.
    if not letters:
        return []
    # The paper cleaner can identify a wash where the English thumbnail
    # has only a blurred trace of hatching. Recover the corroborated strokes
    # before the cleaner has to resort to that thumbnail.
    exposed = visual_qa.paper_haze(source, image, guide, ~avoid).astype(np.uint8)
    pad = max(12, round(len(source)*.023))
    for x, y, u, v in letters:
        sl = np.s_[max(y-pad, 0):v+pad, max(x-pad, 0):u+pad]
        s, g, o = (a[sl] for a in (source, guide, image))
        if s.size == 0 or s.std() < 25:
            continue
        tone = cv2.blur(g, (9, 9))
        changed = cv2.blur(cv2.absdiff(s, o), (9, 9)) > 42
        revealed = cv2.absdiff(cv2.blur(s, (9, 9)), tone) > 38
        exposed[sl] |= changed & revealed & (tone > 14) & (tone < 228) & ~avoid[sl]
    _, groups, stats, _ = cv2.connectedComponentsWithStats(
        cv2.dilate(exposed, np.ones((13, 13), np.uint8)))
    counts = np.bincount(groups[exposed > 0], minlength=len(stats))
    return [(*map(int, stats[i, :4]), int(counts[i]))
            for i in np.flatnonzero(counts >= max(200, 420*(len(source)/2100)**2))]


def compose(source, guide, image, letters, protected, detections, get_donors, api,
            enhanced_guide=None, *, proof=None):
    """Refine a grayscale composite in place before final verification."""
    import visual_qa

    mask, pairs = effects(source, guide, image, detections, protected)
    image[mask] = source[mask]
    avoid = protected | mask
    for x, y, u, v in letters:
        avoid[max(0, y-3):v+3, max(0, x-3):u+3] = True
    # Keep OCR and retained effects immutable. Detector boxes are much
    # wider than their glyphs, particularly around centered final lines.
    type_mask = avoid.copy()
    # Protect missed English lettering as well as the OCR rectangles.
    for x, y, w, h, score, kind in detections[1]:
        if score >= .65 and kind in (1, 2):
            avoid[max(y-h//2, 0):y+h//2+1, max(x-w//2, 0):x+w//2+1] = True
    losses = visual_qa.texture_losses(source, guide, image, letters)
    scale = (len(source)/2100)**2
    # A white outline can split a washed-out area into several small
    # fragments. Try corroborated print before considering synthetic fills.
    patches = [r for r in losses if r[-1] >= 1000*scale]
    # Small fragments on featureless paper cannot calibrate a donor.
    def has_print(region):
        x, y, w, h, pixels = region
        return pixels >= 700*scale or source[max(0,y-90):y+h+90, max(0,x-90):x+w+90].std() >= 22

    import caption_layers
    layers = caption_layers.caption_zones(source, guide, image, letters, protected | mask)
    zones = layers[3] if layers else []
    regions = losses + exposed_print(source, guide, image, letters, avoid)
    donors = get_donors() if zones or any(map(has_print, regions)) else []
    if zones:
        # Keep the antialiased rim immutable even where it extends beyond
        # an OCR line. Only switch to pixel masks within measured zones.
        avoid |= layers[0] | layers[1]
    used = restore_art(source, guide, image, donors, regions, (), api.match_caption_print, avoid)
    layer_stats = {}
    if zones:
        ink, rim, target, _ = layers
        # Detector-only text has no reliable line segmentation. Keep the
        # whole box unless supported by an OCR line or clear guide paper.
        unknown = avoid & ~caption_layers.grow(type_mask, 9)
        target &= ~(unknown & (cv2.erode(guide, np.ones((9,9), np.uint8)) < 160))
        background = image.copy()
        foreground = ink | rim
        original_type = image[foreground].copy()
        confirmed = restore_art(source, guide, background, donors, zones, (), api.match_caption_print,
                                protected | mask | ink | rim | used, target_mask=target)
        used |= confirmed
        layer_stats = caption_layers.finish_background(source, guide, background, target, zones, used, api)
        layer_stats.update(ink=int(ink.sum()), outline=int(rim.sum()), zones=len(zones),
                           recovered=int(confirmed.sum()))
        # Place the type back as the last layer without resampling it.
        changed = target & (background != image)
        image[changed] = background[changed]
        image[foreground] = original_type
        avoid |= changed | ink | rim
        type_mask |= changed | ink | rim
    if proof is not None:
        # Only the paper cleaner needs this provenance. The independent
        # final texture audit still examines every restored pixel.
        proof.mark_reference_art(used)
    counts = clean_background(source, guide, image, ~(avoid | used), patches, api)
    # Small fragments can still carry a measurable dot grid. Require
    # held-out phase agreement and never invoke generation on these.
    fragments = [r for r in losses if r[-1] < 1000*scale]
    if fragments:
        counts['grid'] += clean_background(source, guide, image, ~(avoid | used),
                                          fragments, api, grid_only=True)['grid']
    if used.any():
        counts['stipple'] += continue_stipple(source, guide, image, losses, ~avoid, used, api)
    if enhanced_guide and losses:
        residual = visual_qa.texture_losses(source, guide, image, letters)
        if residual:
            counts['strokes'] = restore_strokes(source, guide, image, enhanced_guide(),
                                                residual, ~(avoid | used))
    if losses:
        residual = visual_qa.texture_losses(source, guide, image, letters)
        # For contrast recovery only, protect detector ink and its
        # surrounding keyline rather than the box's empty corners. The
        # reconstruction stages still exclude the complete detector box.
        ink = cv2.erode(guide, np.ones((11,11), np.uint8)) < 160
        refocus = ~type_mask & ~(avoid & ink)
        counts['refocused'] = recover_ink(source, guide, image, residual, refocus)
        if residual:
            residual = visual_qa.texture_losses(source, guide, image, letters)
            counts['grid'] += extend_grid(source, guide, image, residual, ~(avoid | used), api)
            # Wide washes sometimes leave a weaker halo after the main
            # ridge has recovered. Re-evaluate the actual print once;
            # only reprocess remaining low-contrast, guide-supported ink.
            if residual and counts['refocused']:
                remaining = visual_qa.texture_losses(source, guide, image, letters)
                counts['halo_pixels'] = recover_ink(source, guide, image, remaining, refocus)
    return dict(removed_annotations=pairs, art_references=len(donors), layers=layer_stats,
                reference_pixels=int(used.sum()), **counts)


def recover_ink(source, guide, image, patches, valid):
    """Refocus low-contrast strokes without transferring letters from another edition."""
    if not patches:
        return 0
    # Evaluate overlapping crops on the same print. Each pixel gets at
    # most one pass, with the weight of the nearest patch interior.
    original = image.copy()
    best = np.zeros_like(image)
    for x, y, w, h, _ in sorted(patches):
        sl = np.s_[max(0,y-32):y+h+32, max(0,x-32):x+w+32]
        s, g, o = (a[sl].astype(np.float32) for a in (source, guide, original))
        if s.std() < 12:
            continue
        blur = lambda a: cv2.GaussianBlur(a, (0, 0), 1.3)
        avg = lambda a: cv2.blur(a, (13, 13))
        detail = o - blur(o)
        # Median-size ink dots and hairlines get spread onto the paper
        # by resampling. Concentrate their existing ink back on the ridge.
        active = (avg(np.abs(s-o)) > 12) & (avg(np.abs(detail)) < 30)
        active &= (avg(np.abs(detail)) > 3) & (avg(o) > 105)
        dark = cv2.erode(o, np.ones((5,5),np.uint8))
        light = cv2.dilate(o, np.ones((5,5),np.uint8))
        contrast = light-dark
        active &= (contrast > 24) & (light > 185)
        candidate = np.clip(o + detail*1.7, 0, 255)
        # Reject strokes on blank paper and changes to the tone pattern.
        active &= (g < 245) | (candidate >= o)
        active &= avg(np.abs(blur(candidate)-g)) < 25
        active &= np.abs(avg(candidate-o)) < 12
        weights = cv2.GaussianBlur(active.astype(np.float32), (0, 0), 1.7)
        weight = np.minimum(1, weights*1.5)
        yy, xx = np.ogrid[:len(o), :o.shape[1]]
        edge = np.minimum(np.minimum(yy,len(o)-1-yy), np.minimum(xx,o.shape[1]-1-xx))
        weight *= np.minimum(1, edge/24)
        strength = np.rint(weight*255).astype(np.uint8)
        use = active & valid[sl] & (o != s) & (strength > best[sl])
        best[sl][use] = strength[use]
        image[sl][use] = np.rint(o + weight*(candidate-o))[use].astype(np.uint8)
    return int(np.count_nonzero(image != original))


def extend_grid(source, guide, image, patches, valid, api):
    """Continue a measured screen behind long captions with little nearby print."""
    total = 0
    for x, y, w, h, _ in patches:
        left, top = max(x-170,0), max(y-170,0)
        sl = np.s_[top:y+h+170, left:x+w+170]
        s, g, o = (a[sl].astype(np.float32) for a in (source, guide, image))

        def smooth(a):
            return cv2.GaussianBlur(a, (0, 0), 2.5)

        def variation(a):
            return cv2.morphologyEx(a, cv2.MORPH_GRADIENT, np.ones((9,9), np.uint8))

        # Use original flat printed areas for calibration, including dots
        # between letters. Never use a generated pixel as phase evidence.
        tone = smooth(g)
        wanted = np.zeros_like(s, bool)
        wanted[max(y-top-35,0):y-top+h+35, max(x-left-35,0):x-left+w+35] = True
        wanted &= valid[sl] & (variation(tone) < 26) & (tone > 110) & (tone < 240)
        wanted &= cv2.blur(np.abs(o-s), (9,9)) > 13
        if wanted.sum() < 150 or s.std() < 16:
            continue
        flat = variation(smooth(s))
        for limit in (12, 22):
            screen, used = api.phase_screens(s, g, wanted, flat > limit, radius=120)
            if not used.any():
                continue
            # Preserve already crisp hatching and small lettering missed
            # by OCR. A white keyline on the donor is outside the target.
            energy = cv2.blur(np.abs(o-cv2.GaussianBlur(o,(0,0),1.2)), (11,11))
            take = used & wanted & (energy < 32) & (g > 130)
            image[sl][take] = np.rint(screen[take]).clip(0,255).astype(np.uint8)
            total += int(take.sum())
            break
    return total
