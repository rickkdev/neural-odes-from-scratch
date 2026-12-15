"""Continuous adjoint for a terminal loss, with fixed RK4 and no time gradients."""

import torch
from torch.autograd.function import once_differentiable

from .solvers import _direction, rk4_step


class _TerminalAdjoint(torch.autograd.Function):
    @staticmethod
    def forward(ctx, y0, times, field, *params):
        y = y0
        for t, next_t in zip(times[:-1], times[1:]):
            y = rk4_step(field, t, y, next_t - t)
        ctx.field = field
        ctx.save_for_backward(y, times, *params)
        return y

    @staticmethod
    @once_differentiable
    def backward(ctx, grad_y):
        y, times, *params = ctx.saved_tensors
        shapes = [y.shape, y.shape, *(p.shape for p in params)]
        sizes = [y.numel(), y.numel(), *(p.numel() for p in params)]

        def augmented(t, flat):
            z, a, *_ = flat.split(sizes)
            with torch.enable_grad():
                z = z.reshape(shapes[0]).detach().requires_grad_(True)
                dz = ctx.field(t, z)
                if dz.requires_grad:
                    vjps = torch.autograd.grad(
                        dz, (z, *params), a.reshape(shapes[1]), allow_unused=True
                    )
                else:
                    vjps = (None,) * (1 + len(params))
            blocks = [dz.detach().flatten()]
            for arg, vjp in zip((z, *params), vjps):
                blocks.append(torch.zeros_like(arg).flatten() if vjp is None else -vjp.flatten())
            return torch.cat(blocks)

        flat = torch.cat([y.flatten(), grad_y.flatten(), *(torch.zeros_like(p).flatten() for p in params)])
        reverse_times = times.flip(0)
        for t, prev_t in zip(reverse_times[:-1], reverse_times[1:]):
            flat = rk4_step(augmented, t, flat, prev_t - t)
        _, grad_initial, *grad_params = [
            block.reshape(shape) for block, shape in zip(flat.split(sizes), shapes)
        ]
        return grad_initial, None, None, *grad_params


def terminal_adjoint(field, y0, times):
    """Differentiate the final state through a deterministic nn.Module field."""
    _direction(times)
    if times.requires_grad:
        raise ValueError("the teaching adjoint does not differentiate times")
    return _TerminalAdjoint.apply(y0, times, field, *(p for p in field.parameters() if p.requires_grad))
