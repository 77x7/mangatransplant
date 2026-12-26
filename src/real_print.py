"""Extract real transfer errors using two registered, unlettered editions as witnesses."""
import argparse
import json
from pathlib import Path

import cv2
import numpy as np


def extract(source, hybrid, donors, lines, *, min_loss=125):
    """Find changed caption edges where independent prints agree at stroke level."""
    import transplant as t
    free = np.ones_like(source, bool)
    for x,y,u,v in lines:
        free[max(0,y-2):v+2,max(0,x-2):u+2] = False
    seen = set()
    for x,y,u,v in lines:
        if not 12 <= v-y <= 96:
            continue
        left,top = max(0,x-115),max(0,y-115)
        sl = np.s_[top:v+115,left:u+115]
        a,b = (im[sl].astype('f') for im in (source,hybrid))
        change = cv2.blur(abs(a-b),(7,7)) > 18
        test = change & free[sl]
        if test.sum() < 180:
            continue
        shared = ~change & free[sl] & (a == b)
        refs = []
        for d,valid in donors:
            raw = d[sl].astype('f')
            blur = lambda z: cv2.GaussianBlur(z,(0,0),2)
            sample = shared & valid[sl] & (abs(blur(raw)-blur(a)) < 25)
            if sample.sum() < 2200 or a[sample].std() < 28:
                continue
            fit = t.match_caption_print(raw,a,sample)
            if fit and fit[1] >= .72:
                refs.append((fit[1],fit[0],valid[sl]))
        if len(refs)<2:
            continue
        refs.sort(key=lambda item:-item[0])
        _,ref,valid = refs[0]
        agree = np.zeros_like(test)
        for _,other,ok in refs[1:]:
            agree |= ok & (cv2.blur(abs(ref-other),(9,9)) < 22) & (abs(blur(ref)-blur(other)) < 14)
        energy = lambda z: cv2.blur(abs(z-cv2.GaussianBlur(z,(0,0),1.1)),(11,11))
        detail = energy(ref)
        usable = test & valid & agree & (detail > 23) & (abs(blur(b)-blur(ref)) < 28)
        err = cv2.blur(abs(b-ref),(7,7))
        weak = usable & (energy(b) < .62*detail) & (err > 26)
        for j in range(max(y-42,0), min(v+24,len(source)-47),24):
            for i in range(max(x-42,0),min(u+24,source.shape[1]-47),24):
                key = (i//16,j//16)
                if key in seen:
                    continue
                zone = np.s_[j-top:j-top+48,i-left:i-left+48]
                use = usable[zone]
                if use.sum() < max(90,min_loss+45):
                    continue
                bad = weak[zone]
                if bad.sum() >= min_loss:
                    label = 1
                elif (err[zone][use].mean()<14 and bad.sum() < 10):
                    label = 0
                else:
                    continue
                seen.add(key)
                raw = b[zone].copy()
                yield raw, label, (i,j)
                # Counterfactual control keeps exactly the same scene, typography
                # and compression outside the independently measured repair.
                if label:
                    fixed = raw.copy()
                    fixed[use] = ref[zone][use]
                    yield fixed, 0, (i,j)


def collect(spec, path):
    import transplant as t
    import comic_vision
    import caption_layers
    cv2.setNumThreads(1)
    detector = comic_vision.Detector(Path(spec['detector']),path.parent/'vision-cache')
    data = []
    for entry in spec['chapters']:
        home = Path(entry['root'])
        checkpoint = path.with_name(f'{path.stem}-{home.name}.npz')
        if checkpoint.is_file():
            with np.load(checkpoint) as cached:
                data.extend((*row,tile) for row,tile in zip(cached['meta'],cached['tiles']))
            continue
        start = len(data)
        prior = Path(entry['baseline'])
        pages = json.loads((prior/'verification.json').read_text())['pages']
        editions = t.Donors([home/s for s in ('th','es','id','fr') if (home/s).is_dir()])
        originals = t.list_pages(home/'pt')
        for i,p in enumerate(pages):
            if p['source'] is None or not p.get('lines'):
                continue
            src = t.read(originals[p['source']])[:,:,0].copy()
            out = cv2.imread(str(prior/p.get('review_file',f'{i:03}.png')),0)
            if (cv2.blur(cv2.absdiff(src,out),(9,9))>20).sum()<1000:
                continue
            donors = [caption_layers.unlettered(d,v,detector.page(d)) for d,v in editions.for_page(src,p['source'])]
            for crop,label,(x,y) in extract(src,out,donors,[r['box'] for r in p['lines']],
                                               min_loss=spec.get('min_loss',125)):
                data.append((int(home.name),i,x,y,label,crop.astype('uint8')))
        items = data[start:]
        with checkpoint.with_suffix('.tmp').open('wb') as f:
            np.savez_compressed(f,tiles=np.array([d[-1] for d in items]),meta=np.array([d[:-1] for d in items]))
        checkpoint.with_suffix('.tmp').replace(checkpoint)
        print(home.name,len(data),flush=True)
    if not data:
        raise ValueError('No corroborated texture observations')
    np.savez_compressed(path,tiles=np.stack([d[-1] for d in data]),meta=np.array([d[:-1] for d in data]))


if __name__ == '__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('manifest',type=Path)
    parser.add_argument('output',type=Path)
    args=parser.parse_args()
    collect(json.loads(args.manifest.read_text()),args.output)
