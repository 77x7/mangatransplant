"""Robust least squares within bounds for a handful of parameters.

This is the trust region reflective method of scipy.optimize.least_squares with the soft_l1
loss, step for step. Fits here have few parameters and are started thousands of times, where
scipy spends longer on its checks and on a decomposition of the whole Jacobian than on the
picture. All steps need only its product with itself, which is as small as the parameters are few.
"""
from math import copysign, inf, sqrt

import numpy as np

TOLERANCE = 1e-8
EPS = np.finfo(float).eps


def norm(a):
    return sqrt(a @ a)


def bound_step(x, s, low, high):
    """How far x can go along s, and which bounds it meets there."""
    steps = np.full(len(x), inf)
    moving = s != 0
    steps[moving] = np.maximum((low - x)[moving] / s[moving], (high - x)[moving] / s[moving])
    least = steps.min()
    return least, steps == least


def lowest(a, b, low, high, c=0.0):
    """The least value of a parabola between two places, and where that is."""
    places = [low, high]
    if a != 0 and low < (turn := -0.5 * b / a) < high:
        places.append(turn)
    values = [t * (a * t + b) + c for t in places]
    k = int(np.argmin(values))
    return places[k], values[k]


def inside_trust(uf, s, V, rows, radius, alpha):
    """The best step no longer than the radius."""
    suf = s * uf
    full = s[-1] > EPS * rows * s[0]
    if full:
        p = -V @ (uf / s)
        if norm(p) <= radius:
            return p, 0.0

    def longer(alpha):
        denominator = s * s + alpha
        size = norm(suf / denominator)
        return size - radius, -np.sum(suf * suf / denominator ** 3) / size

    upper, lower = norm(suf) / radius, 0.0
    if full:
        phi, slope = longer(0.0)
        lower = -phi / slope
    elif alpha == 0:
        alpha = max(0.001 * upper, sqrt(lower * upper))
    for _ in range(10):
        if alpha < lower or alpha > upper:
            alpha = max(0.001 * upper, sqrt(lower * upper))
        phi, slope = longer(alpha)
        if phi < 0:
            upper = alpha
        ratio = phi / slope
        lower = max(lower, alpha - ratio)
        alpha -= (phi + radius) * ratio / radius
        if abs(phi) < 0.01 * radius:
            break
    p = -V @ (suf / (s * s + alpha))
    return p * (radius / norm(p)), alpha


def choose(x, H, g_h, p, p_h, d, radius, low, high, theta):
    """The best of the step cut at the bounds, reflected there, and the steepest one."""
    value = lambda s: 0.5 * (s @ H @ s) + s @ g_h
    if np.all((x + p >= low) & (x + p <= high)):
        return p, p_h, -value(p_h)
    stride, hits = bound_step(x, p, low, high)
    r_h = np.where(hits, -p_h, p_h)
    r = d * r_h
    p, p_h = p * stride, p_h * stride
    # Where the reflected way leaves the trusted region, and where it meets a bound.
    a, b, c = r_h @ r_h, p_h @ r_h, p_h @ p_h - radius ** 2
    q = -(b + copysign(sqrt(max(0.0, b * b - a * c)), b))
    to_trust = max(q / a, c / q)
    to_bound, _ = bound_step(x + p, r, low, high)
    r_stride = min(to_bound, to_trust)
    first, last = 0, -1
    if r_stride > 0:
        first = (1 - theta) * stride / r_stride
        last = theta * to_bound if r_stride == to_bound else to_trust
    r_value = inf
    if first <= last:
        a, b = 0.5 * (r_h @ H @ r_h), g_h @ r_h + p_h @ H @ r_h
        r_stride, r_value = lowest(a, b, first, last, value(p_h))
        r_h = r_h * r_stride + p_h
        r = r_h * d
    p, p_h = p * theta, p_h * theta
    p_value = value(p_h)
    down_h = -g_h
    down = d * down_h
    to_trust = radius / norm(down_h)
    to_bound, _ = bound_step(x, down, low, high)
    stride = theta * to_bound if to_bound < to_trust else to_trust
    stride, down_value = lowest(0.5 * (down_h @ H @ down_h), g_h @ down_h, 0, stride)
    if p_value < r_value and p_value < down_value:
        return p, p_h, -p_value
    if r_value < p_value and r_value < down_value:
        return r, r_h, -r_value
    return down * stride, down_h * stride, -down_value


def loss(f, scale):
    """The cost of the errors, and what weighs their gradient."""
    t = np.sqrt(1 + (f / scale) ** 2)
    return float(scale ** 2 * np.sum(t - 1, dtype="f8")), t


def solve(error, start, jacobian, low, high, scale, f_scale, most, slopes=None):
    """Parameters between low and high with the least error. most limits the looks at the error.

    slopes(x, error there) can give the gradient and the squared Jacobian of the weighted problem in place of jacobian.
    """
    scale = np.broadcast_to(np.asarray(scale, "f8"), np.shape(start))
    x = np.array(start, "f8")
    # Begin strictly between the bounds.
    near = 1e-10
    lower, upper = near * np.maximum(1, np.abs(low)), near * np.maximum(1, np.abs(high))
    x = np.where(x - low <= np.minimum(high - x, lower), low + lower,
                 np.where(high - x <= np.minimum(x - low, upper), high - upper, x))
    x = np.where((x < low) | (x > high), 0.5 * (low + high), x)

    def look(x, f, t):
        """Gradient and squared Jacobian of the weighted problem."""
        if slopes:
            return slopes(x, f)
        J = np.asarray(jacobian(x), "f8")
        # First and second derivative of the loss.
        one = 1 / t
        weight = np.maximum(one - (f / f_scale) ** 2 * one ** 3, EPS)
        return J.T @ (f * one), (J * weight[:, None]).T @ J

    f = np.asarray(error(x), "f8")
    cost, t = loss(f, f_scale)
    g, G = look(x, f, t)
    looks, alpha, radius, done = 1, 0.0, None, False
    n = len(x)
    diag = np.diag_indices(n)
    while True:
        v, dv = np.ones(n), np.zeros(n)
        up, down = g < 0, g > 0
        v[up], dv[up] = (high - x)[up], -1
        v[down], dv[down] = (x - low)[down], 1
        slope = np.abs(g * v).max()
        v[dv != 0] /= scale[dv != 0]
        if radius is None:
            radius = norm(x / scale / np.sqrt(v)) or 1.0
        if slope < TOLERANCE or done or looks >= most:
            return x
        d = np.sqrt(v) * scale
        g_h = d * g
        H = G * d * d[:, None]
        H[diag] += g * dv * scale
        squares, V = np.linalg.eigh(H)
        s, V = np.sqrt(np.maximum(squares[::-1], 0)), V[:, ::-1]
        uf = V.T @ g_h / np.maximum(s, 1e-300)
        theta = max(0.995, 1 - slope)
        won = -1
        while won <= 0 and looks < most:
            p_h, alpha = inside_trust(uf, s, V, len(f) + len(x), radius, alpha)
            step, step_h, hoped = choose(x, H, g_h, d * p_h, p_h, d, radius, low, high, theta)
            new = x + step
            new = np.where(new <= low, np.nextafter(low, high), np.where(new >= high, np.nextafter(high, low), new))
            f_new = np.asarray(error(new), "f8")
            looks += 1
            length = norm(step_h)
            if not np.isfinite(f_new).all():
                radius = 0.25 * length
                continue
            cost_new, t_new = loss(f_new, f_scale)
            won = cost - cost_new
            ratio = won / hoped if hoped > 0 else 1.0 if hoped == won == 0 else 0.0
            wider = 0.25 * length if ratio < 0.25 else 2 * radius if ratio > 0.75 and length > 0.95 * radius else radius
            if won < TOLERANCE * cost and ratio > 0.25 or norm(step) < TOLERANCE * (TOLERANCE + norm(x)):
                done = True
                break
            alpha *= radius / wider
            radius = wider
        if won > 0:
            x, f, cost, t = new, f_new, cost_new, t_new
            if done or looks >= most:
                return x
            g, G = look(x, f, t)
