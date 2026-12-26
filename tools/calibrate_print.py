"""Fit a secondary review score to donor-supported defects in staged chapters."""
import argparse
import json
from pathlib import Path
import sys

import numpy as np
import torch
sys.path.insert(1, str(Path(__file__).resolve().parent.parent / 'src'))
import print_audit


def train(tiles,meta,device):
    # Explicitly split before normalization. Keep all crops from a page,
    # including its matched control and overlapping patches, together.
    train = np.isin(meta[:,0],[137,138,139])
    calibration = meta[:,0] == 140
    holdout = np.isin(meta[:,0],[141,142,143])
    labels = meta[:,-1]
    for idx in [train,calibration,holdout]:
        if len(set(labels[idx])) != 2:
            raise ValueError('Need independently supported examples of both classes in each split')
    features = print_audit.real_features(tiles,device)
    mean = features[train].mean(0)
    scale = features[train].std(0).clip(.001)
    x = np.c_[np.ones(len(tiles)),(features-mean)/scale]
    y = 2*labels[train].astype(float)-1
    weights = 1/np.bincount(labels[train])[labels[train]]
    # Ridge regression on frozen features avoids fitting the whole
    # convolutional network to a small number of correlated scenes.
    a = x[train].T*weights
    coef = np.linalg.solve(a@x[train]+np.eye(x.shape[1])*.4,a@y)
    pred = x@coef
    threshold = float(np.quantile(pred[calibration & (labels==0)],.95))
    def metrics(idx):
        flag = pred >= threshold
        pos,neg = idx & (labels==1),idx & (labels==0)
        return dict(positives=int(pos.sum()),controls=int(neg.sum()),detected=int(flag[pos].sum()),
                    false_alarms=int(flag[neg].sum()),pages=len(set(map(tuple,meta[idx,:2]))))
    return dict(mean=mean.tolist(),scale=scale.tolist(),coef=coef.tolist(),threshold=threshold,
                fit=metrics(train),calibration=metrics(calibration),holdout=metrics(holdout))


if __name__=='__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('dataset',type=Path)
    parser.add_argument('output',type=Path)
    args = parser.parse_args()
    with np.load(args.dataset) as data:
        model = train(data['tiles'],data['meta'],'cuda' if torch.cuda.is_available() else 'cpu')
    args.output.write_text(json.dumps(model,indent=2)+'\n')
    print({k:v for k,v in model.items() if isinstance(v,dict)})
