# neural-odes-from-scratch
Build Neural ODEs from scratch in eight CPU-friendly PyTorch notebooks, from
the first Euler step to a learned, action-conditioned dynamics model.

## How the ideas fit together

An **ordinary differential equation** describes how a state changes now,
given its current value and possibly the time or control inputs. A numerical
solver adds up those changes to predict a trajectory. A **Neural ODE** puts a
neural network in the equation's rate function: fit the network by comparing
the integrated trajectory with data, then use that same rate function to
predict at new times. This makes the solver part of both prediction and,
through differentiation, training.

**Scientific machine learning (SciML)** is broader: use data and learning
alongside scientific models and numerical methods, rather than discarding
known equations. For instance, keep the pendulum's gravity term and learn
its missing friction law (notebook 06). [Julia's SciML ecosystem](https://sciml.ai/)
provides reusable pieces for this loop: OrdinaryDiffEq.jl solves equations,
SciMLSensitivity.jl differentiates solves, and Optimization.jl can fit the
unknowns. This series uses PyTorch and hand-written solvers so those pieces
are visible before you replace them with libraries.

A **Joint-Embedding Predictive Architecture (JEPA)** predicts in a learned
representation instead of reconstructing pixels. It answers *what should
the predictor predict?* A Neural ODE answers *how should that prediction
evolve in time?* You can encode recent observations into a state, use a
controlled ODE to roll it forward under candidate actions, and train against
embeddings of future observations. For **physical AI**, that model can help
a robot compare what might happen under different commands. The two
choices are independent: a JEPA can use a discrete predictor, and a Neural
ODE can be trained directly on measured physical states.

## The notebooks

| # | Notebook | Exercise |
| - | - | - |
| 01 | [ODE solvers](01_ode_solvers.ipynb) | Implement Euler, midpoint, and RK4; measure convergence against exact solutions. |
| 02 | [Adaptive RK45](02_adaptive_rk45.ipynb) | Estimate local error with Dormand–Prince and plot accepted step sizes. |
| 03 | [Learn a vector field](03_learn_a_vector_field.ipynb) | Learn a spiral from trajectory data by backpropagating through RK4. |
| 04 | [Continuous adjoint](04_continuous_adjoint.ipynb) | Implement a custom backward pass; compare gradients and saved tensors. |
| 05 | [Continuous depth](05_continuous_depth.ipynb) | Relate weight-tied ResNet blocks to Euler and compare to an RK4 classifier. |
| 06 | [Physics from noisy data](06_physics_from_noisy_data.ipynb) | Learn a missing pendulum friction law and test extrapolation. |
| 07 | [Latent ODE](07_latent_ode_irregular_data.ipynb) | Infer an initial latent distribution with an ODE-RNN and forecast irregular observations. |
| 08 | [Action-conditioned dynamics](08_action_conditioned_dynamics.ipynb) | Predict multi-step outcomes for different motor commands, then sketch the JEPA integration. |

Read in order to build up the concepts, or run any notebook independently
from the repository root. Data are generated locally, and no notebook needs
a GPU, a download, or `torchdiffeq`. The teaching solvers live in
[`node/solvers.py`](node/solvers.py); the terminal-loss adjoint lives in
[`node/adjoint.py`](node/adjoint.py). These are illustrative implementations,
not general-purpose differential equation libraries.

## Run locally

Python 3.10+:

```sh
python -m venv .venv
source .venv/bin/activate
# Linux CPU-only PyTorch build; on other platforms use pytorch.org's instructions.
python -m pip install torch --index-url https://download.pytorch.org/whl/cpu
python -m pip install -r requirements.txt
jupyter lab
```

Reproduce the saved notebook outputs and check the numerical implementations:

```sh
python -m unittest discover -s tests -v
jupyter nbconvert --to notebook --execute --inplace --ExecutePreprocessor.timeout=180 [0-9][0-9]_*.ipynb
```

## What to build next

1. **Port the hybrid pendulum to Julia SciML.** Reuse the same observation
   times and initial states. Compare rollout errors and solve/gradient cost
   at several tolerances; try recovering a single physical friction
   parameter before fitting a neural residual.
2. **Replace a JEPA predictor.** Render a toy pendulum, encode image
   histories, then compare a discrete action-conditioned predictor and
   the controlled ODE on identical embeddings and action sequences.
   Evaluate longer horizons, new commands, and a changed sensor rate.
3. **Plan in a simulator.** Use the controlled model to rank action
   sequences for a goal, replan after each new observation, and compare
   success against a simulator oracle. Check where good prediction MSE
   does not translate into successful control.

Further reading: [Neural Ordinary Differential Equations](https://arxiv.org/abs/1806.07366),
[Latent ODEs for Irregularly-Sampled Time Series](https://arxiv.org/abs/1907.03907),
and [Universal Differential Equations for Scientific Machine Learning](https://arxiv.org/abs/2001.04385).
