"""Shared settings of the numerical experiments (Section 5 of the paper, Table 1).

Every experiment script imports its defaults from here, so that the numbers in
the paper all refer to one configuration.  Units: m, s.
"""
import os

os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")

import numpy as np
import torch

from hpinn import BallReference, BouncingBall

torch.set_num_threads(1)          # one thread per process: run studies in parallel

ROOT = os.path.dirname(os.path.abspath(__file__))
RESULTS = os.path.join(ROOT, "results")
os.makedirs(RESULTS, exist_ok=True)

# ---------------------------------------------------------------------------
# Bouncing ball (Example 1)
# ---------------------------------------------------------------------------
G = 9.81                 # gravity [m/s^2]
Q0, V0 = 1.0, 0.0        # known initial state xi_0 = (q0, v0)
MU_STAR = 0.8            # true restitution coefficient
T = 2.0                  # horizon: J* = 3 impacts, ball in the air at t = 0 and t = T
MU_BOX = ((0.3, 1.0),)   # the known compact set M

# ---------------------------------------------------------------------------
# Data: K height samples at uniformly random times, Gaussian noise
# ---------------------------------------------------------------------------
K = 40
NOISE = 0.05             # standard deviation of the measurement noise [m] (5% of the drop height)
SEEDS = (0, 1, 2, 3, 4)  # noise realizations (and sampling times)

# ---------------------------------------------------------------------------
# Networks and loss
# ---------------------------------------------------------------------------
WIDTH, DEPTH, ACT = 32, 2, "tanh"     # two hidden layers of 32 neurons per flow interval
N_COLLOC = 64                          # collocation points per flow interval
NOISE_FLOOR = 1e-3                     # lambda_data = 1/max(noise, NOISE_FLOOR)^2
LAMBDA_PHYS = 1e4                      # weight of the flow, jump, guard and init terms


def weights(noise=NOISE, data=True, C=0.0, D=0.0, phys=LAMBDA_PHYS):
    """The lambda's of (13): data misfit normalized by the noise level; the physics
    terms weighted by phys = 1/eps^2 with eps = 1e-2 (a prescribed physics tolerance)."""
    w = dict(data=(1.0 / max(noise, NOISE_FLOOR) ** 2) if data else 0.0,
             flow=phys, jump=phys, guard=phys, init=phys)
    if C:
        w["C"] = C
    if D:
        w["D"] = D
    return w


# ---------------------------------------------------------------------------
# Training
# ---------------------------------------------------------------------------
TRAIN = dict(n_adam=3000, lr=5e-3, lr_final=1e-4, n_lbfgs=2000, n_lbfgs_fixed=1000)
MU_INIT = 0.5            # initial guess of mu (inverse problem)
# Every jump structure is trained once, from one initialization: the jump times from the
# segmentation of the data (hpinn.segment_init; equally spaced in the forward problem, which
# has no data), Xavier weights with a fixed seed, and mu = MU_INIT.

# ---------------------------------------------------------------------------
# Structure inference (Algorithm 1) and acceptance test (Section 3.3)
# ---------------------------------------------------------------------------
J_MAX = 6
DELTA_TOL = 1e-2         # tolerance on the defect (17)
KAPPA = 1.5              # data fit: rms misfit <= KAPPA * noise level ...
RMS_FLOOR = 2e-3         # ... or <= RMS_FLOOR for noise-free data


def family():
    return BouncingBall(q0=Q0, v0=V0, T=T, g=G, mu_box=MU_BOX)


def reference(mu=MU_STAR, q0=Q0, v0=V0, horizon=T):
    return BallReference(q0, v0, mu, G, horizon)


def seed_everything(seed):
    np.random.seed(seed)
    torch.manual_seed(seed)
