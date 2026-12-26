"""Compare staged PNGs on the same donor-supported pixels, deduplicating overlapped crops."""
import argparse
import json
from pathlib import Path

import cv2
import numpy as np


def witnesses(meta, tiles):
    """Extract only pixels altered in the paired donor control. Reject conflicting estimates."""
    pages = {}
    for i in np.flatnonzero(meta[:,-1] == 1):
        chapter,page,x,y = map(int,meta[i,:4])
        if i+1 == len(meta) or tuple(meta[i+1]) != (chapter,page,x,y,0):
            raise ValueError("Unpaired positive sample")
        table = pages.setdefault((chapter,page),{})
        for j,k in zip(*np.where(tiles[i] != tiles[i+1])):
            table.setdefault((int(y+j),int(x+k)),[]).append(int(tiles[i+1,j,k]))
    return {pair:{xy:float(np.median(v)) for xy,v in samples.items() if max(v)-min(v)<=12}
            for pair,samples in pages.items()}


def page_image(folder,index):
    report = json.loads((folder/'verification.json').read_text())
    name = report['pages'][index].get('review_file',f'{index:03}.png')
    img = cv2.imread(str(folder/name),0)
    if img is None:
        raise ValueError(f'Missing page {folder/name}')
    return img


def evaluate(baseline,candidates,meta,tiles):
    results = []
    for (chapter,index),points in witnesses(meta,tiles).items():
        if not points or chapter not in candidates:
            continue
        old = page_image(baseline[chapter],index)
        new = page_image(candidates[chapter],index)
        if old.shape != new.shape:
            raise ValueError('Mismatched render dimensions')
        coords = tuple(np.array(list(points)).T)
        reference = np.array(list(points.values()))
        a,b = old[coords],new[coords]
        results.append(dict(chapter=chapter,page=index,pixels=len(points),changed=int((a!=b).sum()),
                            prior_error=float(abs(a-reference).mean()),error=float(abs(b-reference).mean())))
    return results


if __name__=='__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('dataset',type=Path)
    parser.add_argument('baseline',type=Path)
    parser.add_argument('candidate',type=Path)
    args = parser.parse_args()
    def folders(path):
        return {int(r['chapter']):Path(r['folder']) for r in json.loads(path.read_text())}
    with np.load(args.dataset) as samples:
        print(json.dumps(evaluate(folders(args.baseline),folders(args.candidate),
                                  samples['meta'],samples['tiles']),indent=2))
