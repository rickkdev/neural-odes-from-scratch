import math
import unittest

import torch
from torch import nn

from node.adjoint import terminal_adjoint
from node.solvers import euler_step, integrate, midpoint_step, rk4_step, rk45


class SolverTests(unittest.TestCase):
    def test_global_orders(self):
        y0 = torch.tensor(1., dtype=torch.double)
        for step, order in [(euler_step, 1), (midpoint_step, 2), (rk4_step, 4)]:
            with self.subTest(step=step.__name__):
                errors = []
                for n in (20, 40):
                    times = torch.linspace(0, 1, n + 1, dtype=y0.dtype)
                    errors.append(abs(integrate(lambda t, y: y, y0, times, step)[-1].item() - math.e))
                self.assertAlmostEqual(math.log2(errors[0] / errors[1]), order, delta=0.08)

    def test_adaptive_rejects_and_lands_on_irregular_grid_in_both_directions(self):
        times = torch.tensor([0., 0.37, 1.1, 2.], dtype=torch.double)
        for grid in (times, times.flip(0)):
            with self.subTest(grid=grid.tolist()):
                exact = (3 * grid).exp()
                states, stats = rk45(lambda t, y: 3*y, exact[0], grid,
                                     first_step=0.4, rtol=1e-8, atol=1e-10)
                self.assertGreater(stats["rejected"], 0)
                torch.testing.assert_close(states, exact, rtol=6e-8, atol=1e-10)

    def test_bad_grid_and_step_budget(self):
        y0 = torch.tensor(1.)
        with self.assertRaises(ValueError):
            integrate(lambda t, y: y, y0, torch.tensor([0., 0.]))
        with self.assertRaisesRegex(RuntimeError, "budget"):
            rk45(lambda t, y: y, y0, torch.tensor([0., 1.]), max_steps=1)

    def test_terminal_adjoint_matches_direct_gradients(self):
        field = nn.Linear(2, 2).double()
        with torch.no_grad():
            field.weight.copy_(torch.tensor([[-0.3, -0.7], [0.7, -0.3]]))
            field.bias.fill_(0.1)
        y0 = torch.tensor([[1., 0.], [0., 1.]], dtype=torch.double, requires_grad=True)
        times = torch.linspace(0, 1, 65, dtype=y0.dtype)
        inputs = (y0, *field.parameters())

        def rhs(t, y):
            return field(y)

        class Field(nn.Module):
            def __init__(self):
                super().__init__()
                self.linear = field

            def forward(self, t, y):
                return self.linear(y)

        direct = integrate(rhs, y0, times)[-1]
        adjoint = terminal_adjoint(Field(), y0, times)
        torch.testing.assert_close(adjoint, direct)
        for actual, expected in zip(
            torch.autograd.grad(adjoint.square().sum(), inputs),
            torch.autograd.grad(direct.square().sum(), inputs),
        ):
            torch.testing.assert_close(actual, expected, rtol=1e-6, atol=1e-8)
