"""Small learned print-quality check. Only adds review flags to the deterministic audit."""
import json
from functools import lru_cache
from pathlib import Path

import cv2
import numpy as np

WEIGHTS = Path(__file__).with_name('models') / 'caption_quality.pt'
SIDE = 48


def network():
    from torch import nn
    blocks = []
    for a, b in ((1, 12), (12, 24), (24, 32)):
        blocks.extend([nn.Conv2d(a, b, 3, padding=1), nn.GroupNorm(4, b),
                       nn.ReLU(), nn.MaxPool2d(2)])
    return nn.Sequential(*blocks, nn.AdaptiveAvgPool2d(1), nn.Flatten(), nn.Linear(32, 1))


@lru_cache(maxsize=1)
def load(device):
    import torch
    import english_print
    english_print._enable_blocking_cuda_sync(torch)
    model = network()
    data = torch.load(WEIGHTS, weights_only=True, map_location='cpu')
    model.load_state_dict(data['model'])
    return model.to(device).eval(), data['threshold']


def inspect(source, image, letters, device):
    """Sample the final PNG around changed caption edges without compositor masks."""
    import torch
    model, threshold = load(device)
    windows = set()
    for x,y,u,v in letters:
        if 10 <= v-y <= 105:
            for j in range(max(0,y-36),min(v+18,len(image)-SIDE+1),24):
                for i in range(max(0,x-36),min(u+18,image.shape[1]-SIDE+1),24):
                    windows.add((i,j))
    # Require an adjacent unedited print sample and unusually many
    # intermediate tones clear of the lettering itself. Antialiased type
    # on otherwise solid balloon paper is not evidence of lost texture.
    free = np.ones_like(image,bool)
    for x,y,u,v in letters:
        free[max(0,y+2):max(0,v-2),max(x+2,0):max(0,u-2)] = False
    changed = cv2.blur(cv2.absdiff(source,image), (7,7)) > 18
    mid = (image > 28) & (image < 228)
    texture = cv2.blur(cv2.absdiff(source,cv2.GaussianBlur(source,(0,0),1.25)),(35,35))
    evidence = changed & free & mid & (texture > 22)
    candidates = []
    for x,y in sorted(windows):
        sl = np.s_[y:y+SIDE,x:x+SIDE]
        tile = image[sl]
        if (evidence[sl].sum() >= 125 and cv2.absdiff(source[sl],tile).mean() > 18 and tile.std() > 24
                and np.mean((tile > 18) & (tile < 237)) > .10):
            candidates.append((x,y,tile))
    hits = []
    with torch.inference_mode():
        for i in range(0,len(candidates),256):
            batch = candidates[i:i+256]
            data = torch.as_tensor(np.stack([a for _,_,a in batch]), device=device)
            scores = model(data[:,None].float()/255).sigmoid().flatten().tolist()
            hits.extend((score,x,y) for (x,y,_), score in zip(batch,scores) if score >= threshold)
    # This second head is advisory only. Preserve all original alarms.
    # Include normalized ranking evidence without presenting it as a probability.
    ranking = {}
    path = WEIGHTS.with_name('real_print.json')
    if candidates and path.is_file():
        calibration = json.loads(path.read_text())
        scores = real_scores(np.stack([t for _,_,t in candidates]),device,calibration)
        ranking = {(x,y):float(value) for (x,y,_),value in zip(candidates,scores)}
    flags = []
    for score,x,y in sorted(hits,reverse=True):
        if any(abs(x-b['box'][0]) < SIDE and abs(y-b['box'][1]) < SIDE for b in flags):
            continue
        flags.append(dict(checks=['suspect caption texture'], box=[x,y,x+SIDE,y+SIDE],
                          score=round(score,5), pixels=int(evidence[y:y+SIDE,x:x+SIDE].sum())))
    for flag in flags:
        key = tuple(flag['box'][:2])
        if key in ranking:
            flag['donor_trained_score'] = round(ranking[key],5)
            flag['donor_trained_alert'] = ranking[key] >= calibration['threshold']
    return flags


def real_features(tiles, device):
    """Frozen print embeddings and local contrast statistics for real page patches."""
    import torch
    model,_ = load(device)
    extractor = model[:-1]
    result = []
    with torch.inference_mode():
        for batch in torch.as_tensor(tiles,device=device).split(128):
            x = batch[:,None].float()/255
            detail = (x-torch.nn.functional.avg_pool2d(x,3,1,1,count_include_pad=False)).abs()
            patches = torch.nn.functional.avg_pool2d(detail,8,8).flatten(1)
            result.append(torch.cat([extractor(x),patches.mean(1,keepdim=True),patches.std(1,keepdim=True),
                                     ((x>.1)&(x<.9)).float().mean((2,3))],1).cpu().numpy())
    return np.concatenate(result)


def real_scores(tiles, device, calibration):
    features = real_features(tiles,device)
    x = (features-np.asarray(calibration['mean']))/np.asarray(calibration['scale'])
    return np.c_[np.ones(len(x)),x]@np.asarray(calibration['coef'])
