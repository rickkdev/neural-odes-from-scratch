"""Explicit tensor-state solvers on caller-supplied observation grids."""

import math

import torch


def euler_step(f, t, y, h):
    return y + h * f(t, y)


def midpoint_step(f, t, y, h):
    k1 = f(t, y)
    return y + h * f(t + h / 2, y + h * k1 / 2)


def rk4_step(f, t, y, h):
    k1 = f(t, y)
    k2 = f(t + h / 2, y + h * k1 / 2)
    k3 = f(t + h / 2, y + h * k2 / 2)
    k4 = f(t + h, y + h * k3)
    return y + h * (k1 + 2 * k2 + 2 * k3 + k4) / 6


def _direction(times):
    if times.ndim != 1 or not times.numel() or not torch.isfinite(times).all():
        raise ValueError("times must be a nonempty, finite 1-D tensor")
    delta = times.diff()
    if (delta > 0).all():
        return 1
    if (delta < 0).all():
        return -1
    raise ValueError("times must be strictly monotone")


def integrate(f, y0, times, step=rk4_step):
    """Take one step per successive time pair; return states time-first."""
    _direction(times)
    states = [y0]
    for t, next_t in zip(times[:-1], times[1:]):
        states.append(step(f, t, states[-1], next_t - t))
    return torch.stack(states)


def dopri54_step(f, t, y, h):
    """Dormand–Prince pair: fifth-order state and its fourth-order estimate."""
    k1 = f(t, y)
    k2 = f(t + h/5, y + h*(k1/5))
    k3 = f(t + 3*h/10, y + h*(3*k1/40 + 9*k2/40))
    k4 = f(t + 4*h/5, y + h*(44*k1/45 - 56*k2/15 + 32*k3/9))
    k5 = f(t + 8*h/9, y + h*(19372*k1/6561 - 25360*k2/2187 + 64448*k3/6561 - 212*k4/729))
    k6 = f(t + h, y + h*(9017*k1/3168 - 355*k2/33 + 46732*k3/5247 + 49*k4/176 - 5103*k5/18656))
    y5 = y + h*(35*k1/384 + 500*k3/1113 + 125*k4/192 - 2187*k5/6784 + 11*k6/84)
    k7 = f(t + h, y5)
    y4 = y + h*(5179*k1/57600 + 7571*k3/16695 + 393*k4/640 - 92097*k5/339200 + 187*k6/2100 + k7/40)
    return y5, y4


def rk45(f, y0, times, *, rtol=1e-5, atol=1e-7, first_step=0.1, max_steps=10000):
    """Solve at requested times, returning (states, accepted/rejected counts)."""
    direction = _direction(times)
    if not times.is_floating_point():
        raise ValueError("adaptive times must be floating point")
    if not all(math.isfinite(v) and v > 0 for v in (rtol, atol, first_step)):
        raise ValueError("tolerances and first_step must be finite and positive")
    y, t, h = y0, times[0], direction * first_step
    states, accepted, rejected = [y], 0, 0
    for target in times[1:]:
        while direction * (target - t).item() > 0:
            if accepted + rejected >= max_steps:
                raise RuntimeError("adaptive step budget exhausted")
            remaining = target - t
            clipped = abs(h) >= abs(remaining.item())
            next_t = target if clipped else t + h
            dt = next_t - t
            if dt.item() == 0:
                raise RuntimeError("adaptive step underflow")
            y5, y4 = dopri54_step(f, t, y, dt)
            with torch.no_grad():
                scale = atol + rtol * torch.maximum(y.abs(), y5.abs())
                error = (((y5 - y4) / scale).square().mean().sqrt()).item()
            if math.isfinite(error) and error <= 1:
                y, t = y5, next_t
                accepted += 1
            else:
                rejected += 1
            if not math.isfinite(error):
                factor = 0.2
            elif error == 0:
                factor = 5.0
            else:
                factor = min(5.0, max(0.2, 0.9 * error**-0.2))
            h = dt.item() * factor
        states.append(y)
    return torch.stack(states), {"accepted": accepted, "rejected": rejected}
