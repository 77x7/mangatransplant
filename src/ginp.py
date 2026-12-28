"""ginp.py: guided manga inpainter (model only).

Inputs (B, 3, H, W) in 0..1: the English page (aligned, tone-matched), the source page with the hole
set to 0.5, and the hole mask. Output: the source page, of which only the hole is used.

U-Net with LaMa-style fast Fourier convolution blocks at 1/4 resolution: their global receptive
field lets the network read the dot grid's period and phase from the print round the hole, while
the skip connections carry the English page's strokes at full resolution.
"""
import torch, torch.nn as nn, torch.nn.functional as F


def Norm(c, kind):
    return nn.BatchNorm2d(c) if kind == 'bn' else nn.GroupNorm(min(8, c // 4), c)


class FourierUnit(nn.Module):
    def __init__(s, c, norm='bn'):
        super().__init__()
        s.conv = nn.Conv2d(2 * c, 2 * c, 1)
        s.bn = Norm(2 * c, norm)

    def forward(s, x):
        H, W = x.shape[-2:]
        # the spectrum stays fp32 under autocast: cuFFT half needs power-of-two sizes, and complex
        # bf16 does not exist
        with torch.autocast('cuda', enabled=False):
            f = torch.fft.rfft2(x.float(), norm='ortho')
            f = torch.cat([f.real, f.imag], 1)
            f = F.relu(s.bn(s.conv(f)))
            re, im = f.chunk(2, 1)
            y = torch.fft.irfft2(torch.complex(re.contiguous(), im.contiguous()), s=(H, W), norm='ortho')
        return y.to(x.dtype)


class FFCBlock(nn.Module):
    """Residual block: half the channels local (3x3 conv), half global (Fourier unit), mixed."""

    def __init__(s, c, norm='bn'):
        super().__init__()
        h = c // 2
        s.l1 = nn.Conv2d(c, h, 3, padding=1, padding_mode='reflect')
        s.g_in = nn.Conv2d(c, h // 2, 1)
        s.fu = FourierUnit(h // 2, norm)
        s.g_out = nn.Conv2d(h // 2, h, 1)
        s.mix = nn.Sequential(Norm(c, norm), nn.ReLU(True), nn.Conv2d(c, c, 3, padding=1, padding_mode='reflect'),
                              Norm(c, norm))

    def forward(s, x):
        g = F.relu(s.g_in(x))
        g = s.g_out(g + s.fu(g))
        y = torch.cat([s.l1(x), g], 1)
        return F.relu(x + s.mix(F.relu(y)))


def conv(i, o, st=1, norm='bn'):
    return nn.Sequential(nn.Conv2d(i, o, 3, st, 1, padding_mode='reflect'), Norm(o, norm), nn.ReLU(True))


class GInp(nn.Module):
    """v1: norm='bn', fine=0. v2: norm='gn' (no running statistics: crops at inference differ
    from training) and `fine` Fourier blocks at 1/2 and full resolution, where a 4-8 px dot grid
    still exists (at 1/4 resolution it aliases away)."""

    def __init__(s, c=48, nblocks=6, norm='bn', fine=0, gblur=0.0, noise=0):
        super().__init__()
        # v5: `noise` channels of uniform noise in the hole, so stipple can be random grain
        # instead of the worms a deterministic network draws
        s.noise = noise
        # v4: blur the English guide first. Its screentone is a resampled 784 px print, so its
        # fine texture is moire; only its strokes and tone are worth following.
        s.gblur = gblur
        s.e0 = nn.Sequential(conv(3 + noise, c, norm=norm), conv(c, c, norm=norm))
        s.e1 = nn.Sequential(conv(c, 2 * c, 2, norm), conv(2 * c, 2 * c, norm=norm))
        s.e2 = nn.Sequential(conv(2 * c, 4 * c, 2, norm), conv(4 * c, 4 * c, norm=norm))
        s.mid = nn.Sequential(*[FFCBlock(4 * c, norm) for _ in range(nblocks)])
        s.d2 = nn.Sequential(conv(8 * c, 2 * c, norm=norm))
        s.d1 = nn.Sequential(conv(4 * c, c, norm=norm), *[FFCBlock(c, norm) for _ in range(fine)])
        s.d0 = nn.Sequential(conv(2 * c, c, norm=norm), *[FFCBlock(c, norm) for _ in range(fine)],
                             nn.Conv2d(c, 1, 3, padding=1))

    def forward(s, en, src, mask):
        if s.gblur:
            k = int(3 * s.gblur) * 2 + 1
            g = torch.exp(-((torch.arange(k, device=en.device, dtype=en.dtype) - k // 2) ** 2) / (2 * s.gblur ** 2))
            g = g / g.sum()
            en = F.conv2d(F.pad(en, (k // 2,) * 4, mode='reflect'), g.view(1, 1, 1, k))
            en = F.conv2d(en, g.view(1, 1, k, 1))
        x = torch.cat([en, src * (1 - mask) + 0.5 * mask, mask], 1)
        if s.noise:
            # The same grain every time, or the same page would come out better or worse by luck.
            grain = torch.Generator(device=x.device).manual_seed(0)
            x = torch.cat([x, torch.rand(x.shape[0], s.noise, *x.shape[2:], device=x.device, dtype=x.dtype,
                                         generator=grain) * mask], 1)
        e0 = s.e0(x)
        e1 = s.e1(e0)
        e2 = s.e2(e1)
        m = s.mid(e2)
        up = lambda a: F.interpolate(a, scale_factor=2, mode='bilinear', align_corners=False)
        d2 = s.d2(torch.cat([m, e2], 1))
        d1 = s.d1(torch.cat([up(d2), e1], 1))
        out = s.d0(torch.cat([up(d1), e0], 1))
        return torch.sigmoid(out)
