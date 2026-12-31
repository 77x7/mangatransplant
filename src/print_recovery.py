"""Recover print left exposed by translated captions at the native output scale."""
import cv2
import numpy as np

from caption_layers import grow, type_contours


def framed_paper(source, guide, image, allowed, lines):
    """Find narrow white panels on the source independently of the lettering mask."""
    fixed = np.zeros_like(allowed)
    for text,(x,y,u,v),poly,height in lines:
        if v-y < 1.9*(u-x) or len(text.strip()) < 3 or u-x < 12:
            continue
        sl = np.s_[max(0,y-36):v+36,max(0,x-36):u+36]
        s,g,o = source[sl],guide[sl],image[sl]
        count,labels,stats,_ = cv2.connectedComponentsWithStats((s>180).astype('uint8'))
        for k in range(1,count):
            a,b,w,h,area = stats[k]
            if not (.72*(v-y)<h<1.55*(v-y) and .7*(u-x)<w<1.8*(u-x) and area>.42*w*h):
                continue
            if abs(a+w/2+sl[1].start-(x+u)/2)>.25*w or abs(b+h/2+sl[0].start-(y+v)/2)>.23*h:
                continue
            paper = labels==k
            edge = grow(paper,2) & ~paper
            if (g[paper]>200).mean()<.62 or (g[edge]<155).mean()<.27:
                continue
            # Fill paper holes only where both guides show white. Restore
            # the frame from source ink only with a matching English edge.
            original = grow(paper,4) & (s<75) & (g<112)
            original &= cv2.blur((s<120).astype('f'),(5,5))>.26
            clean = paper & (g>216) & (s>245) & (o<g)
            # The paper component has holes where the source glyphs
            # were. Never copy those glyphs when restoring its border.
            outline = np.zeros_like(s)
            contours,_ = cv2.findContours(paper.view(np.uint8),cv2.RETR_EXTERNAL,cv2.CHAIN_APPROX_SIMPLE)
            cv2.drawContours(outline,contours,-1,1,-1)
            interior = (outline>0) & allowed[sl] & (g>209) & (o<g)
            o[interior] = g[interior]
            fixed[sl] |= interior
            # Continue the original line beyond the edge of the paper.
            # A masked eraser can cut through both sides of a narrow frame.
            outside = grow(paper,10) & ~grow(paper,2)
            bg = blur(g.astype('f'))
            outer = outside & (abs(blur(s.astype('f'))-bg)<20)
            original |= outer & (abs(blur(o.astype('f'))-bg)>18)
            frame = grow(outline>0,3) & (outline==0)
            original |= frame & (s<120) & (cv2.erode(g,np.ones((3,3),np.uint8))<150)
            take = (original | clean) & allowed[sl] & (s!=o)
            o[take] = s[take]
            fixed[sl] |= take | ((outline>0) & allowed[sl])
    return fixed


def blur(a, sigma=1.7):
    return cv2.GaussianBlur(a,(0,0),sigma)


def avg(a, width=11):
    return cv2.blur(a,(width,width))


def original_grain(s, g, o, free):
    """Keep native stipple when the English print resolves the same individual dots."""
    empty = np.zeros_like(free)
    if free.sum() < 64:
        return empty
    # The guide is lower resolution. Compare both at its bandwidth,
    # removing the DC offset but keeping differences in local density.
    a, b = blur(s, 1.25), blur(g, .65)
    ma, mb = avg(a, 13), avg(b, 13)
    x, y = a-ma, b-mb
    xx, yy = avg(x*x, 13), avg(y*y, 13)
    corr = avg(x*y, 13)/np.sqrt(xx*yy+1)
    same = (corr > .78) & (xx > 90) & (yy > 50) & (abs(ma-mb) < 14)
    same &= (ma > 155) & (ma < 239) & (abs(a-b) < 26)
    # Exclude glyphs, line art and their edges. Only isolated specks
    # may supply ink, even if two editions have a letter in common.
    _, ids, stats, _ = cv2.connectedComponentsWithStats((s < 166).astype('uint8'))
    large = (stats[:,2] > 7) | (stats[:,3] > 7) | (stats[:,4] > 21)
    large[0] = False
    same &= ~grow(large[ids] | (g < 122), 3)
    soft = avg(abs(o-blur(o,1)), 9) < .81*avg(abs(s-blur(s,1)), 9)
    take = free & same & soft
    take &= avg(take.astype('f'), 7) > .38
    o[take] = s[take]
    return take


def restore_rules(guide, image, allowed):
    """Follow long fine rules across missing sections, with intact print as a witness."""
    restored = np.zeros_like(allowed)
    for vertical in (True, False):
        g, o, free, done = [a if vertical else a.T for a in (guide, image, allowed, restored)]
        if len(g)<39 or g.shape[1]<13:
            continue
        # The centre must stay darker than the paper on both sides.
        paper = np.minimum(np.roll(g,5,axis=1), np.roll(g,-5,axis=1))
        dark = (g < 165) & (paper > 196) & (g.astype('f')+63 < paper)
        dark[:,:5] = dark[:,-5:] = False
        if not (dark & free & (o>170)).any():
            continue
        # Tolerate one pixel of drift as the stroke crosses the panel.
        near = cv2.dilate(dark.view('uint8'),np.ones((1,3),'uint8'))
        run = cv2.morphologyEx(near, cv2.MORPH_OPEN, np.ones((39,1),'uint8'),
                               borderType=cv2.BORDER_CONSTANT, borderValue=0).astype(bool)
        if not (run & free & dark).any():
            continue
        intact = cv2.dilate((dark & (o<100)).astype('uint8'),np.ones((1,3),'uint8'))
        support = cv2.blur(intact.astype('f'), (1,65),borderType=cv2.BORDER_CONSTANT)
        missing = cv2.blur(((o.astype('f')-g)>34).astype('f'),(1,7))
        core = dark & run & free & (support>.19) & (missing>.39)
        if not core.any():
            continue
        # Narrow the scanned edge, keeping the original centre and taper.
        ref = g.astype('f')
        line = np.clip(ref+1.25*(ref-cv2.GaussianBlur(ref,(9,1),2)),0,255)
        use = core & (line+15 < o)
        o[use] = line[use].round()
        done |= use
    return restored


def aligned_detail(guide, image, free, candidates):
    """Prefer sharper registered print when the scan resolves the same local pattern."""
    used = np.zeros_like(free)
    if not candidates or free.sum() < 64:
        return used
    # Compare artwork at the lower bandwidth of the English scan. Keep
    # unblurred native pixels for the final transfer.
    ref = blur(guide, .65)
    base = blur(image, 1.2)
    y = ref - avg(ref, 13)
    yy = avg(y*y, 9)
    error = avg(abs(base-ref), 9)
    detail = avg(abs(image-base), 11)
    g13 = avg(guide, 13)
    paper = free & (yy > 38) & (g13 > 115) & (g13 < 250)
    best = np.zeros_like(image)
    for art, valid, quality in candidates:
        a = blur(art, 1.2)
        x = a - avg(a, 13)
        xx = avg(x*x, 9)
        corr = avg(x*y, 9) / np.sqrt(xx*yy + 1)
        diff = abs(a-ref)
        cost = avg(diff, 9)
        sharp = avg(abs(art-a), 11)
        same = paper & valid & (corr > .8) & (xx > 45) & (diff < 32) & (cost < 17)
        # A gain in contrast alone cannot justify a different edge.
        score = error-cost + .2*np.clip(sharp-detail, -30, 30)
        same &= (score > 1.5) & (cost < error+3) & (sharp > 5) & (sharp > 1.07*detail)
        same &= avg(same.astype('f'), 5) > .44
        value = avg(score, 5) + quality*4
        take = same & (value > best)
        image[take] = art[take].clip(0, 255).round()
        best[take] = value[take]
        used |= take
    return used


def confirmed_native(source, guide, free, references):
    """Keep original linework when a text-free donor and English both support it."""
    confirmed = np.zeros_like(free)
    if not references or free.sum() < 64:
        return confirmed
    a = blur(source, .85)
    x = a - avg(a, 11)
    xx = avg(x*x, 9)
    error = abs(blur(source, 1.25) - blur(guide, .6))
    base = free & (error < 28) & (avg(error, 9) < 15) & (avg(guide, 11) > 135) & (xx > 40)
    if not base.any():
        return confirmed
    for donor, valid, registered in references:
        eligible = base & valid & registered
        if not eligible.any():
            continue
        h = blur(donor.astype('f'), .85)
        y = h - avg(h, 11)
        yy = avg(y*y, 9)
        corr = avg(x*y, 9) / np.sqrt(xx*yy + 1)
        # Check the ink itself, not just the two sides of a corridor.
        same = eligible & (corr > .89) & (yy > 25)
        same &= (abs(h-a) < 32) & (avg(abs(h-a), 9) < 16)
        confirmed |= same & ((source > 120) | (h < 215))
    return confirmed & (avg(confirmed.astype('f'), 5) > .42)


def supported_print(s,g,o,free,refs,fit, *, detail_stats=None):
    """Select an exposed high-detail edition with independent local guide evidence."""
    target = free & (avg(abs(o-s))>13)
    used = np.zeros_like(target)
    if target.sum()<90:
        return used
    gs = blur(g)
    shared = (o==s) & (abs(blur(s)-gs)<22)
    old_error = avg(abs(blur(o)-gs))
    old_detail = avg(abs(o-blur(o,1)))
    g19 = g_detail2 = english = right = support = o_off = None
    options = []
    candidates = []
    for raw,valid,registered in refs:
        sample = shared & valid
        if sample.sum()<1900 or s[sample].std()<24:
            continue
        d = raw.astype('f')
        # Use held-out neighbourhoods for exposure matching. A candidate
        # must predict original high frequencies on the surrounding print.
        matching = sample & (abs(blur(d)-gs)<25)
        if matching.sum()<1600 or s[matching].std()<20:
            continue
        matched = fit(d,s,matching)
        if matched is None or matched[1]<.68:
            continue
        if g19 is None:
            g19 = avg(g, 19)
            g_detail2 = avg(abs(g - blur(g, 2)))
            english = blur(g, 1.1)
            right = english - avg(english, 13)
            support = avg(right * right, 13)
            o_off = avg(abs(blur(o, 1.1) - english), 9) > 6
        art,quality = matched
        candidates.append((art, valid & registered, quality))
        tone = blur(art)
        error = avg(abs(tone-gs))
        detail = avg(abs(art-blur(art,1)))
        # A second witness is the actual English artwork at its own
        # bandwidth. Require agreement in shape as well as brightness.
        match = (error<15) & (abs(tone-gs)<33) & valid
        match &= (abs(avg(art,19)-g19)<16)
        match &= (old_error>error+2) | ((detail>1.35*old_detail+3) & (error<old_error+4))
        lines = (gs>177) & (g_detail2>4) & (error<10)
        match &= (detail>6) | (lines & (detail>3))
        match &= (g_detail2>3)
        # A text detector often masks a whole rectangular balloon,
        # including print beyond its sloped edge. Recover that margin
        # only if the English guide independently resolves the same
        # fine pattern. Centre both signals before comparing texture.
        raw_tone = blur(d,1.1)
        left = raw_tone - avg(raw_tone,13)
        energy = avg(left*left,13)
        correlation = avg(left*right,13)/np.sqrt(energy*support+1)
        strong = (correlation>.84) & (support>65) & (energy>60)
        strong &= (avg(abs(raw_tone-english),13)<36) & (abs(left-right)<36)
        strong &= avg(strong.astype('f'),5)>.85
        # Require a textured margin adjoining a valid patch, never
        # extend into an isolated or unregistered block.
        strong &= registered
        strong &= cv2.dilate(valid.view(np.uint8),np.ones((99,99),np.uint8))>0
        strong &= o_off
        strong &= (detail>10) & (avg(abs(d-raw_tone),9)>9)
        calibrated = np.clip(art+np.clip(avg(english-tone,13),-25,25),0,255)
        options.append((quality+1,calibrated,strong))
        options.append((quality,art,match))
    for _,art,match in sorted(options,key=lambda z:-z[0]):
        take = match & target & ~used
        if take.sum()<24:
            continue
        # Reject isolated flecks. Keep connected strips crossing a rule.
        take &= avg(take.astype('f'),7)>.32
        o[take] = art[take].round().clip(0,255)
        used |= take
    improved = aligned_detail(g, o, free, candidates)
    if detail_stats is not None:
        detail_stats["aligned_detail"] += int(improved.sum())
    return used | improved


def close_keylines(g,o,valid,lines):
    """Protect full glyphs and their measured light border, including between rows."""
    text = np.zeros_like(valid)
    count = 0
    for token,(x,y,u,v),poly,height in lines:
        if not 12<=height<=98:
            continue
        sl = np.s_[y:v,x:u]
        ref,dst = g[sl],o[sl]
        contour = type_contours(ref,poly,height)
        if contour is None or (ref<45).mean()>.42:
            text[sl] = True
            continue
        ink,plane = contour
        text[sl] |= plane
        if (dst[ink]<155).mean()<.68:
            continue
        white = (ref>228) & plane & ~ink
        near = grow(ink,max(2,min(4,round(.12*height))))
        restore = white & near & valid[sl] & (dst<177)
        dst[restore] = ref[restore]
        count += int(restore.sum())
    return text,count


def protect_ridges(before, candidate, guide, used):
    """Preserve sharp linework where the alternate print is lighter or softer."""
    bright = avg(guide,17)>158
    ink = (before<112) & (candidate>before+23) & bright
    # Require local contrast in the English reference so a leftover
    # letter or a stray dot on solid paper cannot veto the repair.
    support = cv2.morphologyEx(guide,cv2.MORPH_GRADIENT,np.ones((7,7),np.uint8))>30
    ridge = (avg(before,9)-before>75) & ink & support
    return used & ~grow(ridge,1)


def recover(source,guide,image,lines,allowed,references,api):
    """Work on small connected regions, preserving untouched artwork outside them."""
    import visual_qa
    previous = image.copy()
    fixed = framed_paper(source,guide,image,allowed,lines)
    text,count = close_keylines(guide,image,allowed,lines)
    stats = dict(frame=int(fixed.sum()),keyline=count,print=0,texture=0,phase=0,native_grain=0,
                 native_lines=0,aligned_detail=0)
    changed = cv2.blur(cv2.absdiff(source,image),(9,9))>17
    boxes = np.zeros_like(allowed)
    for _,(x,y,u,v),_,height in lines:
        if 12<=height<=98:
            boxes[max(0,y-85):v+85,max(0,x-85):u+85] = True
    exposed = boxes & changed & allowed & ~fixed & ~grow(text,2)
    tone = avg(guide)
    exposed &= (tone>8) & (tone<244)
    n,ids,st,_ = cv2.connectedComponentsWithStats(grow(exposed,6).view('uint8'))
    sizes = np.bincount(ids[exposed],minlength=n)
    refs = None
    for i in np.flatnonzero(sizes>=160):
        x,y,w,h,_ = st[i]
        if w>800 or h>790:
            continue
        sl = np.s_[max(0,y-88):y+h+88,max(0,x-88):x+w+88]
        s,g,o = (a[sl].astype('f') for a in (source,guide,image))
        free = exposed[sl] & (ids[sl]==i)
        native = original_grain(s, g, o, free)
        if refs is None:
            refs = references()
        local = [(a[sl], v[sl], r[sl]) for a, v, r in refs]
        original = confirmed_native(s, g, free & ~native, local)
        o[original] = s[original]
        used = native | original
        used |= supported_print(s, g, o, free & ~used, local, api.match_caption_print,
                                detail_stats=stats)
        if not refs and free.sum()>180:
            # A wide horizontal screen may have only narrow evidence
            # above and below. Fit from the two exposed ends instead.
            gradient = cv2.morphologyEx(blur(g,2),cv2.MORPH_GRADIENT,np.ones((5,5),np.uint8))
            gaps = free & ~used & (gradient<19) & (g>145) & (g<244)
            gaps &= avg(abs(o-blur(o,1)))<14
            if gaps.sum()>80:
                dots,accepted = api.phase_screens(s,g,gaps,changed[sl] | text[sl],radius=145)
                accepted &= gaps
                o[accepted] = dots[accepted].round().clip(0,255)
                used |= accepted
                stats['phase'] += int(accepted.sum())
        if free.sum()>260:
            restored = grain(s,g,o,free & ~used,changed[sl] | text[sl] | ~allowed[sl],api)
            used |= restored
            stats['texture'] += int(restored.sum())
        kept = protect_ridges(image[sl].astype('f'),o,g,used)
        stats['preserved'] = stats.get('preserved',0) + int((used & ~kept).sum())
        image[sl][kept] = o[kept].astype('uint8')
        fixed[sl] |= kept
        stats['native_grain'] += int((native & kept).sum())
        stats['native_lines'] += int((original & kept).sum())
        stats['print'] += int((used & ~native & ~original).sum())
    stats['print'] -= stats['texture'] + stats['phase']
    rules = restore_rules(guide, image, exposed) if exposed.any() else np.zeros_like(exposed)
    fixed |= rules
    stats["rules"] = int(rules.sum())
    # A donor can have matching shapes but leave a washed-out patch.
    # Keep the earlier high-resolution background for any such region.
    # The final independent audit still runs on the emitted PNG.
    boxes = [line[1] for line in lines]
    stats['reverted'] = 0
    for x,y,w,h,size in visual_qa.texture_losses(source,guide,image,boxes):
        if size < 850*(len(source)/2100)**2:
            continue
        sl = np.s_[max(0,y-12):y+h+12,max(0,x-12):x+w+12]
        mask = fixed[sl] & (previous[sl] != image[sl])
        if mask.any():
            image[sl][mask] = previous[sl][mask]
            fixed[sl][mask] = False
            stats['reverted'] += int(mask.sum())
    return fixed,stats


def grain(s,g,o,free,avoid,api):
    """Continue real irregular print using nearby samples of the same tone and scale."""
    tone = blur(g,3)
    guide_energy = avg(abs(g-blur(g,1.4)),13)
    source_tone = blur(s,3)
    detail = avg(abs(s-blur(s,1.4)),13)
    current = avg(abs(o-blur(o,1.4)),13)
    flat = cv2.morphologyEx(tone,cv2.MORPH_GRADIENT,np.ones((7,7),np.uint8))<31
    target = free & flat & (tone>118) & (tone<239) & (guide_energy>4)
    target &= (abs(blur(o,3)-tone)<26) & (avg(abs(g-s))>20)
    empty = np.zeros_like(free)
    if target.sum()<90:
        return empty
    clean = ~avoid & (abs(source_tone-tone)<18) & flat & (detail>23)
    clean &= (guide_energy>4) & (source_tone>112) & (source_tone<244)
    if clean.sum()<1200:
        return empty
    sample = cv2.erode(clean.view('uint8'),np.ones((9,9),np.uint8),borderValue=0)
    yy,xx = np.where(sample)
    if len(yy)<70:
        return empty
    # Only irregular print can be moved without phase registration.
    if api.screen_lattice(s,clean) is not None:
        return empty
    levels = source_tone[yy,xx]
    quality = detail[yy,xx]
    sharp = avg(abs(cv2.Laplacian(s,-1)),11)[yy,xx]
    actual = avg(abs(cv2.Laplacian(o,-1)),11)
    done = empty.copy()
    for j,i in np.unique(np.argwhere(target)//9,axis=0)*9:
        if j+9>len(o) or i+9>o.shape[1]:
            continue
        z = np.s_[j:j+9,i:i+9]
        take = target[z]
        if take.sum()<18:
            continue
        desired = tone[z][take].mean()
        cost = (xx-i-4)**2+(yy-j-4)**2+18*(levels-desired)**2
        k = cost.argmin()
        if cost[k]>110**2 or abs(levels[k]-desired)>14:
            continue
        # Match the actual contrast of nearby dots. Never replace
        # a high-contrast existing patch solely because it differs.
        soft = actual[z][take].mean()<.60*sharp[k] and desired<200
        if not soft and current[z][take].mean()>.82*quality[k]:
            continue
        patch = s[yy[k]-4:yy[k]+5,xx[k]-4:xx[k]+5]
        if abs(patch[take].mean()-desired)>22:
            continue
        o[z][take] = patch[take]
        done[z] |= take
    return done


def _upright_paper(gray):
    """Yield isolated, tall white interiors with the lettering holes filled."""
    _, labels, stats, _ = cv2.connectedComponentsWithStats(
        (gray > 215).astype('uint8'), connectivity=4)
    x, y, w, h, area = stats.T
    good = ((x > 0) & (y > 0) & (x+w < gray.shape[1]) & (y+h < len(gray))
            & (w >= 18) & (h >= 40) & (h <= 220) & (h > 1.4*w) & (h < 4*w)
            & (area > .4*w*h))
    for i in np.flatnonzero(good):
        a, b, width, height, _ = stats[i].tolist()
        tile = labels[b:b+height, a:a+width] == i
        contours, _ = cv2.findContours(tile.view('uint8'), cv2.RETR_EXTERNAL,
                                       cv2.CHAIN_APPROX_SIMPLE)
        shape = np.zeros(tile.shape, np.uint8)
        cv2.drawContours(shape, contours, -1, 1, -1)
        if .58 < shape.mean() < .91:
            yield a, b, shape > 0


def balloon_frames(source, guide, image, lines, allowed, references):
    """Repair interrupted vertical balloon frames supported by two other prints."""
    fixed = np.zeros_like(allowed)
    refs = None
    for x, y, shape in _upright_paper(guide):
        h, w = shape.shape
        if not any(min(u, x+w) > max(a, x) and min(v, y+h) > max(b, y)
                   for _, (a, b, u, v), _, _ in lines):
            continue
        pad = max(14, round(.28*w))
        if min(x, y, guide.shape[1]-x-w, len(guide)-y-h) < pad:
            continue
        sl = np.s_[y-pad:y+h+pad, x-pad:x+w+pad]
        paper = np.pad(shape, pad)
        radius = max(3, round(.1*w))
        band = grow(paper, radius) & ~paper
        g, out, s = guide[sl], image[sl], source[sl]
        if not allowed[sl][paper | band].all() or fixed[sl][paper | band].any():
            continue
        edge = band & (g < 155)
        missing = edge & (out > 170)
        # Require a surviving frame and some English ink, and a substantial
        # break in the contour. Never introduce an entirely absent bubble.
        if (edge.sum() < .23*band.sum() or missing.sum() < .08*edge.sum()
                or (out[edge] < 145).mean() < .30):
            continue
        ink = paper & (g < 110)
        if ink.sum() < .035*paper.sum() or (out[ink] < 145).mean() < .75:
            continue
        if refs is None:
            refs = references()
        votes = np.zeros(g.shape, np.int32)
        local = []
        for donor, safe, valid in refs:
            d = donor[sl]
            if any(np.array_equal(d, previous) for previous, _, _ in local):
                continue
            for a, b, tile in _upright_paper(d):
                q = np.zeros_like(paper)
                q[b:b+len(tile), a:a+tile.shape[1]] = tile
                if (q & paper).sum() < .85*(q | paper).sum():
                    continue
                if not valid[sl][q | paper].all():
                    continue
                # Donor lettering may differ. Only vote on the perimeter.
                votes += grow(q, radius) & ~q & (d < 150) & valid[sl]
                local.append((d, safe[sl], valid[sl]))
                break
        support = votes >= 2
        if (missing & support).sum() < .55*missing.sum():
            continue
        rim = band & grow(support, 1) & (g < 185) & (out > g.astype('f')+20)
        rim |= band & support & (g < 165) & (out > 155)
        clean = paper & (g > 190) & (out < g)
        # Preserve the screen's original phase where safe donor artwork
        # corroborates the source. Never take donor glyph pixels.
        exterior = grow(paper, pad-2) & ~grow(paper, radius-1)
        exterior &= grow(missing, pad)
        native = confirmed_native(s.astype('f'), g.astype('f'), exterior & allowed[sl], local)
        native |= rim & support & (s < 110) & (g < 155)
        out[clean] = g[clean]
        out[rim] = np.clip((g[rim].astype('f')-127.5)*1.5+127.5, 0, 255)
        out[native] = s[native]
        fixed[sl] |= clean | rim | native
    return fixed
