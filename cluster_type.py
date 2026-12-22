"""Validate a run against the positions of individual scanned glyph clusters."""
import re

import cv2
import numpy as np

import visual_qa as qa
from dialogue_type import horizontal, clear_margin, neighbours, consensus
from scan_contours import isolate
from vector_type import check_fit, normalize, cosine


def clusters(engine, face, token, guide, sample):
    ink, labels, ids, _ = sample
    rects = {k: cv2.boundingRect((labels == k).astype('uint8')) for k in ids}
    ids = sorted(ids, key=lambda k: rects[k][0])
    # Only one two-letter cluster is permitted, with unambiguous width.
    groups = list(token)
    if len(ids) == len(token)-1:
        widths = [rects[k][2] for k in ids]
        j = int(np.argmax(widths))
        if widths[j] < 1.45*np.median(widths):
            return None
        groups[j:j+2] = [token[j:j+2]]
    if len(ids) != len(groups):
        return None
    raster = np.zeros_like(guide)
    scores, forms = [], []
    for k, part in zip(ids, groups):
        x, y, w, h = rects[k]
        sl = np.s_[max(0,y-4):y+h+4, max(0,x-4):x+w+4]
        mask = labels[sl] == k
        target = np.where(qa.grow(mask, 2) & (mask | (labels[sl] == 0)), 255-guide[sl], 0).astype('uint8')
        box = cv2.boundingRect(mask.view('uint8'))
        choices = [engine.fit(part, target, box, face, .05, mask, only_face=face, alternate=alt)
                   for alt in ((True, False) if part.lower() != part else (False,))]
        fit = max(filter(bool, choices), key=lambda f:f[1]['score'], default=None)
        if not fit or fit[1]['score'] < .965:
            return None
        a, info = fit
        if ((a > 127) & (raster[sl] > 127)).any():
            return None
        raster[sl] = np.maximum(raster[sl], a)
        scores.append(info['score'])
        forms.append(info['glyphs'])
    target = np.where(qa.grow(ink, 2), 255-guide, 0).astype('f')
    score = max(cosine(cv2.GaussianBlur(raster.astype('f'), (0, 0), s), target)
                for s in (.75, 1., 1.25, 1.5, 1.75))
    if score < .975:
        return None
    return raster, dict(family=engine.fonts.family, face=engine.fonts.styles[face],
                        score=round(score, 5), glyphs=''.join(forms), cluster_scores=scores)


def recover(engine, ref, image, lines, records, allowed, owned):
    geometry = {(t, *b):(p,h) for t,b,p,h in lines}
    anchors = [(r,geometry[r['text'], *r['box']][1]) for r in records
               if r['accepted'] and r['score'] >= .975 and (r['text'], *r['box']) in geometry]
    trials = []
    for r in records:
        if r['accepted'] or r.get('reason') not in ('similarity','stroke mismatch','component','no fit'):
            continue
        if not re.fullmatch(r'[A-Z]{4,14}[.!?\-]*',r['text']):
            continue
        poly, h = geometry[r['text'], *r['box']]
        near = neighbours(r['box'], h, anchors, ref, reach=4.5)
        family = consensus(near)
        if not family and r.get('score',0) < .93:
            continue
        trials.append((r, family or r.get('family'), normalize(r['text'].rstrip('.!?-')), False))
    # A grouped number needs an independent family vote from nearby lines.
    # The original transcript is kept, including thousands separators.
    for text, box, poly, h in lines:
        m = re.match(r'([0-9]{1,3}(?:,[0-9]{3})+) [A-Z]', text)
        if m and horizontal(poly):
            x,y,u,v = box
            sample = qa.glyphs(ref[y:v,x:u],poly,h)
            if sample is None:
                continue
            # Commas and rotated boxes can make the line look taller than its digits.
            cap = np.median([np.ptp(np.where(sample[1]==k)[0])+1 for k in sample[2]])
            family = consensus(neighbours(box, min(h, 1.2*cap), anchors, ref))
            if family:
                trials.append((dict(text=text,box=box),family,m[1],True))
    for row, family, token, numeric in trials:
        poly, h = geometry[row['text'], *row['box']]
        if not horizontal(poly) or not 15 <= h <= 55:
            continue
        x,y,u,v = row['box']
        sl = np.s_[y:v,x:u]
        g,o = ref[sl],image[sl]
        original = qa.glyphs(g,poly,h)
        if original is None:
            continue
        if numeric:
            _,lab,ids,areas = original
            order = sorted(ids,key=lambda k:np.where(lab==k)[1].min())
            if len(order) <= len(token):
                continue
            ids = np.array(order[:len(token)])
            mask = np.isin(lab,ids)
            if np.where(lab==order[len(token)])[1].min()-np.where(mask)[1].max() < .18*h:
                continue
            sample = mask,lab,ids,areas
        else:
            sample = isolate(g,poly,h,len(token))
        if not sample or owned[sl][sample[0]].any() or not allowed[sl][sample[0]].all():
            continue
        faces = [engine] if family == engine.fonts.family else [
            e for e,_ in engine.search.faces if e.fonts.family == family]
        choices = []
        for e in faces:
            for face, chars in enumerate(e.fonts.chars):
                if not set(token) <= chars:
                    continue
                res = clusters(e,face,token,g,sample)
                if not res or not clear_margin(row.get('search',{}),res[1]):
                    continue
                reason, take, metrics = check_fit(*res,g,o,sample,h,allowed[sl],owned[sl],True,original=original)
                if not reason:
                    choices.append((*res,take,metrics))
        choices.sort(key=lambda item:-item[1]['score'])
        if not choices or (len(choices)>1 and choices[0][1]['score']-choices[1][1]['score']<.008):
            continue
        a,info,take,metrics = choices[0]
        o[take] = 255-a[take]
        owned[sl] |= take
        row.pop('reason',None)
        row.update(info,accepted=True,metrics=metrics, fitted_text=token)
        row.setdefault('search',{})['decision']='clusters'
        if numeric:
            records.append(row)
