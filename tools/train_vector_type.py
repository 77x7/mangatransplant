"""Train a font style and blur estimator on procedurally degraded font samples."""

import argparse
from pathlib import Path
import sys

import cv2
import numpy as np
import torch

sys.path.insert(1, str(Path(__file__).resolve().parent.parent / 'src'))
from vector_type import Fonts, normalize, strip, style_net


def samples(fonts, n, seed):
    rng = np.random.default_rng(seed)
    rows = []
    for i in range(n):
        style = i % 3
        text = normalize(
            "".join(rng.choice(list("ABCDEFGHIJKLMNOPQRSTUVWXYZ"), rng.integers(4, 12)))
        )
        mask, _ = fonts.layout(style, text, rng.uniform(-3, 7))
        h = int(rng.integers(9, 27))
        w = round(mask.shape[1] * h / len(mask) * rng.uniform(0.83, 1.11))
        a = cv2.resize(mask, (w, h), interpolation=cv2.INTER_AREA)
        a = cv2.copyMakeBorder(a, 3, 3, 3, 3, cv2.BORDER_CONSTANT)
        sigma = rng.uniform(0.15, 0.94)
        a = cv2.GaussianBlur(a, (0, 0), sigma)
        a = cv2.imdecode(
            cv2.imencode(
                ".jpg", a, [cv2.IMWRITE_JPEG_QUALITY, int(rng.integers(42, 97))]
            )[1],
            0,
        )
        x, y, w, h = cv2.boundingRect((a > 100).astype("uint8"))
        rows.append((strip(a[y : y + h, x : x + w]), style, sigma / h))
    return (
        np.stack([r[0] for r in rows]),
        np.array([r[1] for r in rows]),
        np.array([r[2] for r in rows], "f"),
    )


def train(path, output, n=12000, epochs=12):
    cv2.setNumThreads(1)
    torch.manual_seed(12)
    fonts = Fonts(path)
    if len(fonts.faces) != 3:
        raise ValueError("Training requires a three-face archive")
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    net = style_net().to(dev)
    opt = torch.optim.AdamW(net.parameters(), lr=0.003)

    def tensors(count, seed):
        x, y, b = samples(fonts, count, seed)
        return (
            torch.tensor(x, device=dev)[:, None].float() / 255,
            torch.tensor(y, device=dev),
            torch.tensor(b, device=dev),
        )

    x, y, b = tensors(n, 70)
    test, truth, blur = tensors(1200, 98)
    for epoch in range(epochs):
        net.train()
        for idx in torch.randperm(n, device=dev).split(192):
            pred = net(x[idx])
            loss = (
                torch.nn.functional.cross_entropy(pred[:, :3], y[idx])
                + ((pred[:, 3] - b[idx] * 20) ** 2).mean()
            )
            opt.zero_grad()
            loss.backward()
            opt.step()
        net.eval()
        with torch.no_grad():
            pred = net(test)
            score = (pred[:, :3].argmax(1) == truth).float().mean().item()
            err = (pred[:, 3] / 20 - blur).abs().mean().item()
            print(dev, epoch + 1, score, err, flush=True)
    torch.save(
        {
            "model": net.cpu().state_dict(),
            "digest": fonts.digest,
            "synthetic_accuracy": score,
            "blur_mae": err,
            "examples": n,
        },
        output,
    )


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("font_zip", type=Path)
    ap.add_argument("output", type=Path)
    args = ap.parse_args()
    train(args.font_zip, args.output)
