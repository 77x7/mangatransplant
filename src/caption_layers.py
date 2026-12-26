"""Rebuild exposed print on a separate plane, then place the English ink and keyline."""
import cv2
import numpy as np


def grow(mask, radius):
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2*radius+1,)*2)
    return cv2.dilate(mask.astype(np.uint8), kernel) != 0


def split_type(guide, rendered, bounds):
    """Preserve native antialiasing and the actual light rim, including counters."""
    # Use both prints. A thin original stroke may only survive in one.
    ink = bounds & ((guide < 159) | (rendered < 135))
    # A caption box on black art includes the dark field outside its
    # white keyline. Flood that field from beyond the box in the native
    # guide, keeping every pixel within two pixels of a light contour.
    count, components = cv2.connectedComponents((guide < 162).astype(np.uint8))
    outside = np.bincount(components[~bounds], minlength=count) > 100
    outside[0] = False
    field = outside[components] & (cv2.dilate(guide, np.ones((5,5),np.uint8)) < 196)
    ink &= ~field
    ink = grow(ink, 1) & ((guide < 221) | (rendered < 215))
    # Measure the white outline locally. Stop growing when we reach art.
    white = (guide > 231) & (rendered > 213)
    outline = grow(ink, 2) & ~ink
    for _ in range(4):
        outline |= grow(outline, 1) & white & ~ink
    return ink, outline


def unlettered(donor, valid, detections):
    """Exclude text and keylines in the registered edition's own coordinates."""
    safe = valid.copy()
    for x,y,w,h,score,kind in detections:
        if kind not in (1, 2) or score < .32:
            continue
        sl = np.s_[max(0,y-h//2-5):y+h//2+6, max(0,x-w//2-5):x+w//2+6]
        a = donor[sl]
        if a.size:
            # Reverse type and balloon paper cannot supply texture either.
            if kind == 1 or np.median(a) < 75:
                safe[sl] = False
            else:
                safe[sl] &= ~grow(a < 172, 5)
    return donor, safe


def caption_zones(source, guide, image, letters, locked):
    """Select changed printed backgrounds, independent of the final defect check."""
    bounds = np.zeros_like(source, bool)
    scale = len(source)/2100
    for x,y,u,v in letters:
        if 10*scale <= v-y <= 100*scale and u-x > 20*scale:
            bounds[max(0,y-3):v+3, max(0,x-3):u+3] = True
    if not bounds.any():
        return None
    ink, rim = split_type(guide, image, bounds)
    near = cv2.dilate(bounds.view(np.uint8), np.ones((101,101), np.uint8)) > 0
    tone = cv2.blur(guide, (9,9))
    changed = cv2.blur(cv2.absdiff(source, image), (9,9)) > 15
    # Only exposed midtone print can reopen an OCR box. Leave uncertain
    # lettering, speech, protected sounds and undisturbed pixels alone.
    target = near & changed & ~locked & ~(ink | rim) & (tone > 6) & (tone < 245)
    target &= (cv2.blur(cv2.absdiff(source, guide), (13,13)) > 26)
    target &= (cv2.blur((guide < 233).astype('f'), (11,11)) > .27)
    # Also consider small off-white or off-black seams on solid paper.
    solid = ((tone == 255) & (image > 235)) | ((tone == 0) & (image < 20))
    target |= near & changed & ~locked & ~(ink | rim) & solid & (image != tone)
    _, groups, stats, _ = cv2.connectedComponentsWithStats(
        cv2.dilate(target.view(np.uint8), np.ones((15,15), np.uint8)))
    counts = np.bincount(groups[target], minlength=len(stats))
    regions = []
    for i in np.flatnonzero(counts >= max(180, 290*scale*scale)):
        x,y,w,h = map(int, stats[i,:4])
        if w > 760*scale or h > 620*scale:
            continue
        sl = np.s_[y:y+h,x:x+w]
        if source[sl].std() > 25 and (bounds[sl].any() or counts[i] > 600):
            regions.append((x,y,w,h,int(counts[i])))
    return ink, rim, target, regions


def continue_lines(source, guide, background, hole):
    """Trace both ends of a thin straight stroke through a short occlusion."""
    if hole.sum() < 8:
        return 0
    known = ~hole & (source == background)
    dark = (source < 76) & known
    support = cv2.boxFilter(dark.astype('f'), -1, (13,13))
    # Avoid the dense dots of halftones. Fit paths only through guide ink.
    eligible = hole & (guide < 155) & (background > 90) & (support < .46)
    y,x = np.where(eligible)
    if not len(x):
        return 0
    pad = 24
    d = np.pad(dark, pad)
    g = np.pad(guide, pad, constant_values=255)
    restored = np.zeros(len(x), bool)
    # Thin diagonals can drift by two pixels over 21px with 16 angles.
    # Evaluate each direction independently so crossings survive.
    for angle in np.arange(48)*np.pi/48:
        dx,dy = np.cos(angle),np.sin(angle)
        def end(sign):
            found = np.zeros(len(x), bool)
            path = np.ones(len(x), bool)
            run = np.zeros(len(x), np.uint8)
            for k in range(1, 22):
                loc = (y+pad+round(sign*k*dy), x+pad+round(sign*k*dx))
                path &= g[loc] < 202
                run = (run+1)*d[loc]
                found |= path & (run >= 4)
            return found
        restored |= end(1) & end(-1)
    background[y[restored],x[restored]] = np.minimum(
        background[y[restored],x[restored]],guide[y[restored],x[restored]]//3)
    return int(restored.sum())


def finish_background(source, guide, background, allowed, regions, used, api):
    """Prefer exact solids, phase-locked dots and traced ink over sampled texture."""
    stats = dict(solid=0, traced=0, phase=0, guided=0)
    allowed = allowed.copy()
    for x,y,w,h,_ in regions:
        sl = np.s_[max(0,y-100):y+h+100, max(0,x-100):x+w+100]
        g,s,b = (a[sl] for a in (guide,source,background))
        free = np.zeros_like(g, bool)
        free[y-sl[0].start:y-sl[0].start+h,x-sl[1].start:x-sl[1].start+w] = True
        free &= allowed[sl] & ~used[sl]
        if not free.any():
            continue
        kernel = np.ones((7,7),np.uint8)
        for value,flat in ((0, cv2.dilate(g,kernel)<4), (255, cv2.erode(g,kernel)>251)):
            take = free & flat & (cv2.absdiff(b, np.full_like(b,value)) < 20)
            b[take] = value
            stats['solid'] += int(take.sum())
            free &= ~take
        tone = cv2.GaussianBlur(g, (0,0), 2.5)
        flat = cv2.morphologyEx(tone, cv2.MORPH_GRADIENT, kernel) < 23
        # A smooth ramp can have strong slope but little curvature.
        ramp = (cv2.absdiff(tone,cv2.GaussianBlur(tone,(0,0),5)) < 4)
        ramp &= cv2.erode(ramp.view(np.uint8),kernel) > 0
        grid = free & (flat | ramp) & (tone > 110) & (tone < 240)
        if grid.sum() > 140:
            screen, fit = api.phase_screens(s.astype('f'),g.astype('f'),grid,
                                             (s != b) | free, radius=112)
            take = fit & grid
            b[take] = screen[take].round().clip(0,255).astype(np.uint8)
            stats['phase'] += int(take.sum())
            free &= ~take
        stats['traced'] += continue_lines(s, g, b, free)
        # Complicated residual art with no measured screen or line path.
        # Require low existing detail and guide evidence before invoking
        # the neural fill. Reject drift, invention and softer predictions.
        def energy(a):
            return cv2.blur(cv2.absdiff(a,cv2.GaussianBlur(a,(0,0),1.2)),(11,11))
        old = energy(b)
        complex_art = free & ~flat & (old < 19) & (g > 50) & (g < 226) & (b > 40)
        complex_art = cv2.morphologyEx(complex_art.view(np.uint8), cv2.MORPH_OPEN,
                                       np.ones((5,5),np.uint8)) > 0
        if complex_art.sum() > 420:
            ref = g.astype('f')
            fill = api.model_fill(b.astype('f'), ref, complex_art)
            if fill is not None:
                take = api.rebuild_ok(fill,ref,s.astype('f'),complex_art,(s!=b) | free)
                take &= complex_art & (energy(fill) > old+3)
                take &= np.abs(cv2.GaussianBlur(fill,(0,0),1.7)-cv2.GaussianBlur(ref,(0,0),1.7)) < 17
                # Reject hallucinated variation on a second, coarser scale.
                take &= abs(cv2.blur(fill,(17,17))-cv2.blur(ref,(17,17))) < 10
                take &= (fill > 48) | (g < 108)
                b[take] = fill[take].clip(0,255).round().astype(np.uint8)
                stats['guided'] += int(take.sum())
        allowed[y:y+h, x:x+w] = False
    return stats


def type_contours(guide, polygon, height):
    """Trace complete glyphs and enclosed counters, retaining native edge coverage."""
    import visual_qa
    found = visual_qa.glyphs(guide, polygon, height)
    if found is None:
        return None
    ink, labels, ids, areas = found
    if len(ids) < 2 or areas[ids].max() < .055*height**2:
        return None
    # A punctuation mark disjoint from the rest of the line can be
    # smaller than the normal glyph threshold. Require clean paper.
    line = np.zeros_like(guide)
    cv2.fillConvexPoly(line, polygon, 1)
    dots = (areas[labels] >= 2) & (areas[labels] < .025*height**2) & (labels > 0)
    dots &= (line > 0) & grow(ink, max(3, int(height*.6)))
    if dots.any():
        bad = np.unique(labels[(line == 0) | (guide > 120)])
        dots &= ~np.isin(labels,bad)
        if dots.any() and np.mean(guide[grow(dots,2) & ~dots] > 220) > .8:
            ink |= dots
    contours, _ = cv2.findContours(ink.view(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    filled = np.zeros_like(guide)
    cv2.drawContours(filled, contours, -1, 1, -1)
    # Only include the white keyline observed in the original. No
    # global dilation of black strokes or smoothing between glyphs.
    plane = filled > 0
    for _ in range(max(2,min(5,round(height*.12)))):
        plane |= grow(plane,1) & (guide > 128)
    return ink, plane


def seal_letter_gaps(guide, color, alpha, lines, blocked):
    """Keep enclosed gaps in the background mask from perforating English type."""
    sealed = np.zeros_like(blocked, dtype=bool)
    for (x, y, u, v), poly, height in lines:
        if not 12 <= height <= 72 or u-x < 2*height:
            continue
        line = np.s_[y:v, x:u]
        opacity = alpha[line]
        if opacity.min() >= .98 or (opacity >= .98).mean() < .7:
            continue
        # Look beyond the OCR box so an open feather is never mistaken for
        # an isolated hole. Require a complete ring of selected English print.
        pad = round(height)
        sl = np.s_[max(0,y-pad):v+pad, max(0,x-pad):u+pad]
        a, g, dst = alpha[sl], guide[sl], color[sl]
        _, labels, regions, _ = cv2.connectedComponentsWithStats((a < .98).astype('uint8'))
        left, top, width, h, area = regions.T
        small = (left > 1) & (top > 1) & (left+width < a.shape[1]-1) & (top+h < len(a)-1)
        small &= (width <= 2.5*height) & (h <= 1.5*height) & (area <= height**2)
        small[0] = False
        if not small.any():
            continue
        inside = np.zeros_like(g)
        cv2.fillConvexPoly(inside, poly + (x-sl[1].start,y-sl[0].start), 1)
        ink = (g < 145) & (inside > 0)
        if ink.sum() < 12 or (guide[line] > 225).mean() < .5:
            continue
        for i in np.unique(labels[ink & small[labels]]):
            gap = labels == i
            if (gap & ink).sum() < 3:
                continue
            # Preserve consistent antialiasing across an affected glyph.
            # Restrict the extension to components contained in this line.
            _, glyphs, boxes, _ = cv2.connectedComponentsWithStats((g < 155).astype('uint8'))
            ids = np.unique(glyphs[gap & ink])
            ids = ids[(boxes[ids, 2] <= 2*height) & (boxes[ids, 3] <= 1.4*height)]
            patch = grow(gap | np.isin(glyphs, ids), 2)
            if (patch & ~gap & (a < .98) & ~small[labels]).any():
                continue
            if blocked[sl][patch].any() or (g[patch] > 220).mean() < .18:
                continue
            # Require the same underlying shapes. A shifted or intentionally
            # moved caption must never be reset to its old location.
            diff = cv2.absdiff(dst[:,:,0], g)
            if diff[patch].mean() > 24 or (diff[patch] > 75).mean() > .06:
                continue
            dst[patch] = g[patch, None]
            a[patch] = 1
            sealed[sl] |= patch
    return sealed


def master(source, guide, color, alpha, lines, blocked, references, api, holes=None):
    """Build confirmed background separately and recover incomplete English shapes."""
    import comic_vision
    stats = dict(strokes=0, rim=0, background=0)
    plane = np.zeros_like(source, bool)
    near = np.zeros_like(plane)
    for box, poly, height in lines:
        if not 12 <= height <= 98:
            continue
        x,y,u,v = box
        sl = np.s_[y:v,x:u]
        g = guide[sl]
        # Reverse captions have white glyphs, and their black counters
        # can look like isolated dark lettering. Keep the whole line.
        if (g < 45).mean() > .42 and (g > 210).mean() > .025:
            plane[sl] = True
            continue
        if not (alpha[sl] > .6).any() or (source[sl] == g).all():
            continue
        layers = type_contours(g,poly,height)
        if layers is None:
            plane[sl] = True
            continue
        ink, contour = layers
        # Reserve incomplete and oversized components as well. An
        # OCR line may include display type joined to the artwork.
        plane[sl] |= contour | grow(g < 195,2)
        near[sl] = True
        # Require the line to have been selected and protect entire
        # components crossing an ownership boundary.
        if blocked[sl][contour].any() or (alpha[sl][ink] > .7).mean() < .60:
            continue
        dst = color[sl]
        a = alpha[sl]
        projected = a*dst[:,:,0] + (1-a)*source[sl]
        missing = ink & (g < 105) & (projected > 158)
        rim = contour & ~ink & (g > 237) & (projected < 151)
        if missing.any() or rim.any():
            # Restore coverage at the native contour including thin
            # antialiasing without replacing intact upscaled letters.
            repair = grow(missing|rim,1) & contour & ((a < .98) | (abs(projected-g)>68))
            dst[repair] = g[repair,None]
            a[repair] = 1
            stats['strokes'] += int(missing.sum())
            stats['rim'] += int(rim.sum())
    # Repair missing contour pixels first. They can split an apparently
    # oversized hole into the individual gaps inside the selected text.
    sealed = seal_letter_gaps(guide, color, alpha, lines, blocked)
    stats["sealed"] = int(sealed.sum())
    plane |= sealed
    used = np.zeros_like(plane)
    if not near.any():
        return source,used,stats
    tone = cv2.blur(guide,(9,9))
    editable = alpha > .12
    if holes is not None:
        editable |= holes > .25
    target = editable & ~blocked & ~grow(plane,1) & (tone > 10) & (tone < 243)
    target &= cv2.dilate(near.view(np.uint8),np.ones((87,87),np.uint8)) > 0
    target &= cv2.blur(cv2.absdiff(source,guide),(9,9)) > 19
    _, ids, boxes, _ = cv2.connectedComponentsWithStats(grow(target,7).view(np.uint8))
    counts = np.bincount(ids[target],minlength=len(boxes))
    zones = [(*map(int,boxes[i,:4]),int(counts[i])) for i in np.flatnonzero(counts>=215)
             if boxes[i,2] < 800 and boxes[i,3] < 680]
    if not zones:
        return source,used,stats
    clean = source.copy()
    used = comic_vision.restore_art(source,guide,clean,references(),zones,(),api.match_caption_print,
                                    blocked|plane,target_mask=target,preblend=True)
    stats['background'] = int(used.sum())
    return clean,used,stats


def prefer_redraws(source, english, image, labels, suppressed, dialogue, lines):
    """Transfer a single matched redraw only when both prints expose an empty moat."""
    import hashlib
    import re
    choices = []
    for item in list(suppressed):
        x,y,w,h,text = item
        if not re.fullmatch(r'[A-Z][A-Z-]{2,12}[!.]?', text):
            continue
        matches = [row for row in labels if abs(row[1]-x)<.35*row[3] and abs(row[2]-y)<.4*row[4]]
        if len(matches) != 1:
            continue
        row = matches[0]
        name,cx,cy,rw,rh,_,_ = row
        choice = dict(english=text, source=name, decision='keep', reason='scale or orientation')
        choices.append(choice)
        if not (max(24,.8*rh)<=h<=1.32*rh and .78*rw<=w<=1.34*rw and w>=h):
            continue
        a,b = int(min(cx-rw/2,x-w/2))-9,int(min(cy-rh/2,y-h/2))-9
        u,v = int(max(cx+rw/2,x+w/2))+10,int(max(cy+rh/2,y+h/2))+10
        choice.update(box=[a,b,u,v],reason='overlap')
        sl = np.s_[b:v,a:u]
        if a<0 or b<0 or u>source.shape[1] or v>len(source) or dialogue[sl].any():
            continue
        if any(a<r and b<d and l<u and t<v for l,t,r,d in lines):
            continue
        if any(other is not row and a<xx+ww/2 and u>xx-ww/2 and b<yy+hh/2 and v>yy-hh/2
               for other in labels for _,xx,yy,ww,hh,*_ in [other]):
            continue
        choice['reason'] = 'inseparable art or annotation'
        def isolated(tile):
            border = np.ones_like(tile,bool)
            border[5:-5,5:-5] = False
            if tile[border].min()<241:
                return False
            n,ids,stats,_ = cv2.connectedComponentsWithStats((tile<145).astype('uint8'))
            large = stats[1:,4] >= .03*w*h/len(text)
            if not large.any() or (tile<90).mean()<.06:
                return False
            ink = np.isin(ids,np.flatnonzero(large)+1)
            _,_,iw,ih = cv2.boundingRect(ink.view(np.uint8))
            return iw>=.7*w and ih>=.65*h and (tile[~grow(ink,3)]>235).mean()>.993
        if not all(isolated(arr[sl]) for arr in (source,english)):
            continue
        patch = english[sl]
        if (patch<48).sum()<.58*(source[sl]<48).sum():
            continue
        image[sl] = patch
        labels[:] = [r for r in labels if r is not row]
        suppressed.remove(item)
        choice.update(decision='english',reason='isolated redraw',
                      digest=hashlib.sha256(patch.tobytes()).hexdigest())
    return choices


def finish_type(image, guide, lines, allowed):
    """Catch texture painted back through a letter after the initial blend."""
    total = 0
    for text,(x,y,u,v),polygon,height in lines:
        if not 12 <= height <= 90 or len(text.strip()) < 3:
            continue
        sl = np.s_[y:v,x:u]
        g,o = guide[sl],image[sl]
        if (g < 45).mean() > .42:
            total += reverse_type(o,g,polygon,height,allowed[sl])
            continue
        layers = type_contours(g,polygon,height)
        if layers is None:
            continue
        ink,plane = layers
        valid = allowed[sl]
        if not valid[ink].all() or (o[ink]<150).mean() < .55:
            continue
        # An isolated missed dot matters. Reject minor disagreement on
        # resampled edges and require strong evidence inside the glyph
        # or a dark print intrusion in the original light contour.
        missing = (g < 95) & ink & (o > 167)
        intrusion = (g > 222) & plane & (o < 93)
        # The screen restyler can flatten antialiasing to one grey
        # level across an entire line. Return those components to the
        # measured English coverage, keeping counters and white edges.
        hist = np.bincount(o[ink],minlength=256)
        level = 35 + int(hist[35:115].argmax())
        if hist[level] > .23*ink.sum() and (g[ink] < level-24).mean() > .15:
            _,labels = cv2.connectedComponents(ink.view(np.uint8))
            ids = np.unique(labels[ink & (o == level)])
            flat = grow(np.isin(labels,ids),1) & plane & valid
            total += int((o[flat]!=g[flat]).sum())
            o[flat] = g[flat]
        # Vertical lettering can have a narrow strip of white paper
        # with hatching immediately outside it. Only recover solid
        # paper supported by the English pixels on every side.
        if v-y > 2*(u-x):
            paper = cv2.erode(g,np.ones((3,3),np.uint8)) > 242
            intrusion |= paper & grow(ink,max(3,round(.45*height))) & (o < 120)
            plane |= paper & grow(ink,max(3,round(.45*height)))
        problem = (missing | intrusion) & valid
        if problem.sum() < 3:
            continue
        repair = grow(problem,1) & plane & valid & (cv2.absdiff(g,o)>48)
        o[repair] = g[repair]
        total += int(repair.sum())
    return total


def reverse_type(image, guide, polygon, height, allowed):
    """Restore dropped centres of white strokes on solid black caption panels."""
    if (guide < 15).mean() < .57 or (image < 20).mean() < .48:
        return 0
    line = np.zeros_like(guide)
    cv2.fillConvexPoly(line,polygon,1)
    n,labels,stats,_ = cv2.connectedComponentsWithStats((guide>135).astype(np.uint8))
    x,y,w,h,area = stats.T
    inside = np.bincount(labels[line>0],minlength=n)
    fit = (inside>.75*area) & (x>0) & (y>0) & (x+w<guide.shape[1]) & (y+h<len(guide))
    fit &= (h>.18*height) & (h<1.4*height) & (w<1.4*height) & (area>6)
    fit[0] = False
    if fit.sum()<3:
        return 0
    ink = fit[labels]
    if ink.sum() < .20*height**2 or (image[ink]>115).mean()<.70:
        return 0
    # Do not flatten normal edge antialiasing. Require a severe deficit
    # inside the original white stroke with intact bright neighbours.
    missing = ink & (guide>182) & (image<98)
    missing &= cv2.dilate(image,np.ones((7,7),np.uint8))>190
    _,ids = cv2.connectedComponents(ink.view(np.uint8))
    clipped = np.unique(ids[~allowed])
    fix = grow(missing,1) & ink & ~np.isin(ids,clipped) & (image < guide)
    image[fix] = guide[fix]
    return int(fix.sum())


def outlined_extensions(source, guide, image, lines, allowed):
    """Recover clipped groups beyond OCR on otherwise empty black caption strips."""
    import hashlib

    records = []
    for text, (x, y, u, v), poly, height in lines:
        if not (14 <= height <= 70 and u-x >= 4*height and
                sum(ch.isalpha() for ch in text) >= 5):
            continue
        anchor = guide[y:v, x:u]
        bright = anchor > 170
        if bright.mean() < .12 or (anchor < 40).mean() < .36:
            continue
        if (image[y:v, x:u][bright] > 125).mean() < .73:
            continue
        # A horizontal outlined title has a joined light rim spanning most
        # of the read. A nearby panel rule or ordinary white type does not.
        _, _, stats, _ = cv2.connectedComponentsWithStats((anchor > 135).astype('uint8'))
        if not any(w > .60*(u-x) and .7*height < h < 1.4*height and
                   area > .24*w*h for _, _, w, h, area in stats[1:]):
            continue
        cy = y + float(np.mean(poly[:, 1]))
        reach = round(6*height)
        for left, right in ((max(0, x-reach), x), (u, min(u+reach, guide.shape[1]))):
            if right-left < height:
                continue
            patch = guide[y:v, left:right]
            _, _, groups, _ = cv2.connectedComponentsWithStats((patch > 135).astype('uint8'))
            for i, j, w, h, area in groups[1:].tolist():
                gap = i if left == u else right-left-i-w
                if not (3 <= gap <= 2*height and .72*height <= h <= 1.35*height
                        and 1.1*h <= w <= 4*h and .28*w*h < area < .78*w*h
                        and abs(y+j+h/2-cy) < .23*height):
                    continue
                # Measure the black surround beyond the antialiasing fringe,
                # which grows with magnification of the English scan.
                pad = max(3, round(h/10))
                if min(i, j, gap) < pad or i+w+pad > right-left or j+h+pad > v-y:
                    continue
                box = [left+i-pad, y+j-pad, left+i+w+pad, y+j+h+pad]
                a, b, c, d = box
                sl = np.s_[b:d, a:c]
                if not allowed[sl].all() or source[sl].max() > 32:
                    continue
                g, out = guide[sl], image[sl]
                if max(g[:2].max(), g[-2:].max(), g[:, :2].max(), g[:, -2:].max()) > 65:
                    continue
                # Require multiple enclosed letter bodies, not a panel edge,
                # a single speech mark, or a solid decorative shape.
                _, _, dark, _ = cv2.connectedComponentsWithStats((g < 135).astype('uint8'))
                if sum(dx > 0 and dy > 0 and dh >= .4*h and size >= .03*h*h
                       for dx, dy, dw, dh, size in dark[1:]) < 2:
                    continue
                # A partially printed group must coincide with the guide.
                # Never introduce wholly absent annotations or erase other ink.
                white = g > 185
                if not white.any() or not .20 <= (out[white] > 120).mean() <= .80:
                    continue
                if np.any((out > 140) & ~grow(g > 90, 1)):
                    continue
                out[:] = g
                records.append(dict(box=box, digest=hashlib.sha256(g.tobytes()).hexdigest()))
    return records


def outlined_titles(source, guide, image, lines, allowed):
    """Recover a damaged joined keyline and its enclosed lettering as one unit."""
    import hashlib

    records = []
    for text, (x, y, u, v), poly, height in lines:
        if not (14 <= height <= 70 and u-x >= 4*height
                and sum(ch.isalpha() for ch in text) >= 5):
            continue
        # OCR can clip the first or last stroke. Follow the complete rim
        # beyond the read, rejecting fragments that run out of the window.
        margin = round(height)
        left, right = max(0, x-margin), min(guide.shape[1], u+margin)
        patch = guide[y:v, left:right]
        if (patch < 40).mean() < .36:
            continue
        _, _, stats, _ = cv2.connectedComponentsWithStats((patch > 135).astype('uint8'))
        cy = float(np.mean(poly[:, 1]))
        for i, j, w, h, area in stats[1:].tolist():
            pad = max(3, round(h/10))
            if (min(i, j, patch.shape[1]-i-w, v-y-j-h) < pad
                    or not .72*height <= h <= 1.35*height
                    or abs(j+h/2-cy) > .23*height
                    or min(u, left+i+w)-max(x, left+i) < .85*(u-x)
                    or not .28*w*h < area < .78*w*h):
                continue
            box = [left+i-pad, y+j-pad, left+i+w+pad, y+j+h+pad]
            a, b, c, d = box
            sl = np.s_[b:d, a:c]
            if not allowed[sl].all() or source[sl].max() > 32:
                continue
            g, out = guide[sl], image[sl]
            if max(g[:2].max(), g[-2:].max(), g[:, :2].max(), g[:, -2:].max()) > 65:
                continue
            white = g > 185
            lost = white & (out < 96)
            if lost.sum() < max(5, .005*white.sum()) or (out[white] > 120).mean() < .75:
                continue
            if np.any((out > 140) & ~grow(g > 90, 1)):
                continue
            # Require several enclosed dark letter bodies. Exclude rules,
            # empty frames, and unrelated shapes beside the lettering.
            contours, _ = cv2.findContours((g > 135).astype('uint8'), cv2.RETR_EXTERNAL,
                                           cv2.CHAIN_APPROX_SIMPLE)
            if len(contours) != 1:
                continue
            _, _, bodies, _ = cv2.connectedComponentsWithStats((g < 135).astype('uint8'))
            if sum(dx > 0 and dy > 0 and dh >= .4*h and size >= .03*h*h
                   for dx, dy, dw, dh, size in bodies[1:]) < 4:
                continue
            # Symmetric contrast preserves the guide's exact 50% contour,
            # including thin gaps between neighbouring letters.
            out[:] = np.rint(np.clip((g.astype(np.float32)-127.5)*1.4+127.5, 0, 255))
            records.append(dict(box=box, missing_before=int(lost.sum()),
                                digest=hashlib.sha256(out.tobytes()).hexdigest()))
    return records
