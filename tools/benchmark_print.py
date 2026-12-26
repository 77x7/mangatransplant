"""Build and evaluate a print defect detector on chapter-disjoint native manga crops."""
import argparse
import json
from pathlib import Path
import sys

import cv2
import numpy as np
import torch

sys.path.insert(1, str(Path(__file__).resolve().parent.parent / 'src'))
import print_audit as qa


def examples(folder, count, rng):
    pages = sorted(folder.glob('*.jpg'))
    if not pages:
        raise ValueError(f'No pages under {folder}')
    samples = []
    for page_index, path in enumerate(pages,1):
        im = cv2.imread(str(path),0)
        # Prefer printed areas, skipping empty margins, continuous black and
        # large word shapes. The intact page supplies the reconstruction truth.
        for _ in range(450):
            x,y = [rng.integers(0,n-qa.SIDE) for n in im.shape[::-1]]
            a = im[y:y+qa.SIDE,x:x+qa.SIDE]
            if a.std() < 42 or not 32 < a.mean() < 234:
                continue
            if cv2.absdiff(a,cv2.GaussianBlur(a,(5,5),1)).mean() < 24:
                continue
            if cv2.connectedComponents((a < 110).astype('uint8'))[0] < 14:
                continue
            samples.append(a.copy())
            if len(samples)*len(pages) >= page_index*count:
                break
        if len(samples) >= count:
            break
    return samples


def damage(a,rng):
    hole = np.zeros_like(a)
    cv2.putText(hole, 'INK', (int(rng.integers(-8,4)),int(rng.integers(27,45))),
                cv2.FONT_HERSHEY_SIMPLEX,.8,255,10,cv2.LINE_AA)
    mask = hole > 0
    blurred = cv2.GaussianBlur(a,(0,0),rng.uniform(.9,2.1))
    blocks = cv2.resize(cv2.resize(a,(16,16),interpolation=cv2.INTER_AREA),a.shape,interpolation=cv2.INTER_NEAREST)
    fade = cv2.addWeighted(a,.42,blurred,.58,18)
    return [np.where(mask,im,a) for im in (a,blurred,blocks,fade)], mask


def metrics(truth, restored, holes):
    """Batched tone, phase, screen density, line and seam errors on obscured pixels."""
    F = torch.nn.functional
    def mean(z,m):
        return float((z*m).sum()/m.sum().clamp(min=1))
    def avg(z):
        return F.avg_pool2d(z,5,1,2)
    a,b = truth,restored
    da,db = a-avg(a),b-avg(b)
    rim = holes * F.max_pool2d(1-holes,3,1,1)
    phase = mean(da*db,holes)/max(1e-8,(mean(da*da,holes)*mean(db*db,holes))**.5)
    def gradients(z):
        return torch.cat([torch.diff(z,dim=k,append=z.narrow(k,z.size(k)-1,1)) for k in (2,3)],1)
    return dict(tone_mae=mean(abs(avg(a)-avg(b)),holes), phase_correlation=phase,
                ink_density_error=mean(abs(avg((a<.5).float())-avg((b<.5).float())),holes),
                gradient_error=mean(abs(gradients(a)-gradients(b)).mean(1,keepdim=True),holes),
                seam_mae=mean(abs(a-b),rim))


def benchmark(data,masks,device):
    import transplant
    from comic_vision import restore_art
    # Compare a hidden-letter patch against its actual unobscured print.
    # The two positive references simulate independent tone and compression changes.
    recovered = []
    for (original,blurred,*_),mask in zip(data,masks):
        canvas = np.pad(original,40,mode='reflect')
        hole = np.pad(mask,40)
        source = canvas.copy()
        source[hole] = 255
        guide = cv2.GaussianBlur(canvas,(0,0),1.15)
        out = source.copy()
        out[hole] = guide[hole]
        valid = np.ones_like(hole)
        refs = [(cv2.imdecode(cv2.imencode('.jpg',canvas,[1,q])[1],0),valid) for q in (89,97)]
        restore_art(source,guide,out,refs,[(40,40,48,48,int(mask.sum()))],[],
                    transplant.match_caption_print,target_mask=hole)
        recovered.append(out[40:88,40:88])
    def tensor(z):
        return torch.as_tensor(np.stack(z),device=device)[:,None].float()
    truth,holes = tensor([z[0] for z in data])/255,tensor(masks)
    results = {}
    for name,z in [('blur', [row[1] for row in data]), ('registered', recovered)]:
        results[name] = metrics(truth,tensor(z)/255,holes)
    return results


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('manifest',type=Path)
    parser.add_argument('output',type=Path)
    parser.add_argument('weights',type=Path)
    args = parser.parse_args()
    spec = json.loads(args.manifest.read_text())
    cv2.setNumThreads(1)
    rng = np.random.default_rng(182)
    torch.manual_seed(182)
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    train,test = (set(Path(p).resolve() for p in spec[key]) for key in ('train','test'))
    if not train or not test or train & test:
        raise ValueError('Separate training and test chapters required')
    def prepare(paths):
        examples_by_crop = [damage(a,rng) for p in sorted(paths) for a in examples(p,220,rng)]
        data, masks = zip(*examples_by_crop)
        x = torch.as_tensor(np.array(data),device=device).flatten(0,1)[:,None].float()/255
        y = torch.tensor([0,1,1,1],device=device).repeat(len(data)).float()
        return x,y,data,masks
    x,y,_,_ = prepare(train)
    xt,yt,examples_test,masks = prepare(test)
    # Add independently positioned replacement lettering to all classes.
    # Keep the unmodified pairs for measuring underlying reconstruction.
    captions = np.zeros((len(x)//4,48,48),np.uint8)
    for caption in captions:
        if rng.random() < .55:
            origin = (int(rng.integers(-25,10)), int(rng.choice([8,15,46,52])))
            for level,width in ((255,6),(1,2)):
                cv2.putText(caption,'TYPE',origin,cv2.FONT_HERSHEY_SIMPLEX,.7,level,width)
    caption = torch.as_tensor(captions,device=device).repeat_interleave(4,dim=0)[:,None]
    x = torch.where(caption>0,caption.float()/255,x)
    groups = []
    for item in spec.get('reviewed',[]):
        if Path(item['chapter']).resolve() not in train:
            raise ValueError('Reviewed examples must be from training chapters')
        a = cv2.imread(item['file'],0)
        for cx,cy in item['centers']:
            for j in (-6,0,6):
                for i in (-6,0,6):
                    crop = a[cy+j-24:cy+j+24,cx+i-24:cx+i+24]
                    if crop.shape != (48,48):
                        raise ValueError('Incomplete training tile')
                    groups.append(crop)
    if groups:
        x = torch.cat([x,torch.as_tensor(np.stack(groups),device=device)[:,None].float()/255])
        y = torch.cat([y,torch.ones(len(groups),device=device)])
    # Hard negatives from English balloon interiors, where antialiased
    # letters can resemble blur. Exclude all areas tagged by reviewers.
    controls = []
    for entry in spec.get('controls',[]):
        if Path(entry['chapter']).resolve() not in train:
            raise ValueError('Controls must come from training chapters')
        report = Path(entry['report'])
        for i,page in enumerate(json.loads(report.read_text())['pages']):
            if page['reason'] or page.get('comic_vision',{}).get('warnings'):
                continue
            image = cv2.imread(str(report.parent/f'{i:03}.png'),0)
            for line in page['lines']:
                left,top,right,bottom = line['box']
                cx,cy = (left+right)//2,(top+bottom)//2
                if any(abs(cx-a)<90 and abs(cy-b)<90 for ex in spec['reviewed']
                       if Path(ex['file'])==report.parent/f'{i:03}.png' for a,b in ex['centers']):
                    continue
                crop = image[cy-24:cy+24,cx-24:cx+24]
                if crop.shape == (48,48) and ((crop>244).mean()>.52 or (crop<12).mean()>.48):
                    controls.append(crop)
    if controls:
        x = torch.cat([x,torch.as_tensor(np.stack(controls),device=device)[:,None].float()/255])
        y = torch.cat([y,torch.zeros(len(controls),device=device)])
    model = qa.network().to(device)
    opt = torch.optim.AdamW(model.parameters(),lr=.0015)
    for epoch in range(32):
        for ids in torch.randperm(len(y),device=device).split(128):
            inp = x[ids]
            if rng.random() < .5:
                inp = inp.flip(3)
            logits = model(inp).flatten()
            loss = torch.nn.functional.binary_cross_entropy_with_logits(logits,y[ids],
                         weight=torch.where(y[ids]==0,3.,1.))
            opt.zero_grad()
            loss.backward()
            opt.step()
    model.eval()
    with torch.inference_mode():
        def predict(z):
            return torch.cat([model(chunk).flatten().sigmoid() for chunk in z.split(128)])
        threshold = max(.94,float(torch.quantile(predict(x[y==0]),.998)))
        scores = predict(xt).reshape(-1,4)
        hits = (scores >= threshold).sum(0).tolist()
    result = dict(device=device,train=len(y),real_training_tiles=len(groups),test=len(yt),
                  per_group=len(scores),threshold=threshold,
                  flagged=dict(zip(('unchanged','blur','blocks','fade'),hits)),
                  reconstruction=benchmark(examples_test,masks,device))
    torch.save(dict(model=model.cpu().state_dict(),threshold=threshold),args.weights)
    args.output.write_text(json.dumps(result,indent=2))
    print(result)


if __name__ == '__main__':
    main()
