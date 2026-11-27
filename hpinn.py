"""hpinn.py -- physics-informed neural networks for hybrid dynamical systems.

Implements the method of Sections 3-4 of the paper:

  * one fully connected tanh network per flow interval (Section 3.1); network j
    receives the time through the normalized time s = (t - tau_j)/(tau_{j+1} - tau_j);
  * trainable, ordered jump times: (tau_{j+1} - tau_j)_j = T softmax(alpha);
  * the parameter mu inside the known box M: mu = lo + (hi - lo) sigmoid(r);
  * the physics-informed loss (13)-(15) (data, flow, jump, guard, init terms),
    optionally with the one-sided penalties L_C, L_D of the inequality conditions;
  * the defect (16)-(17), evaluated on a fine grid after training;
  * structure inference by enumeration with the acceptance test (Algorithm 1): one
    candidate per jump structure, initialized from the segmentation of the data;
  * optionally a known time component of xi (HybridFamily.time_index): a system driven
    by a known input u(t) is made autonomous with t' = 1, and t is inserted exactly
    instead of being learned;
  * the initial jump times by least-squares segmentation, also in a fast form for
    long records (segment_costs, segment_init_fast).

All J+1 networks of a candidate are evaluated together as one batched MLP, and
the time derivative of every network is propagated in closed form alongside the
forward pass (exact, no nested autograd), so the flow residual is cheap.

Everything runs in double precision on the CPU.
"""
from __future__ import annotations

import os

os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")

import json
import math
import time
from dataclasses import dataclass, field

import numpy as np
import torch

torch.set_default_dtype(torch.float64)


# =============================================================================
# Known family of hybrid systems {H_mu} (Section 2.3)
# =============================================================================
class HybridFamily:
    """Known structure of H_mu.  Subclasses define

    modes     tuple of mode labels; guards: dict mode -> tuple of guard labels I(sigma)
    nu        dict (mode, guard) -> next mode
    n_state   dimension of xi;  mu_names, mu_box (list of (lo, hi)) = the box M
    xi0, sigma0, T             known initial physical state, initial mode, horizon
    state_scale                typical size of each component of xi (network output scale)
    f(mode, xi, mu)            vector field, xi (..., n) -> (..., n)
    gamma(mode, i, xi, mu)     guard value, (..., n) -> (...)
    gamma_dot(mode, i, xi, mu) rate of the guard along the flow (default: autograd)
    reset(mode, i, xi, mu)     reset map, (..., n) -> (..., n)
    h(xi)                      output map, (..., n) -> (..., m)
    mu is a tensor of shape (n_mu,) (or broadcastable (..., n_mu)).

    time_index  None (default), or the index k of a component of xi that is the time
                itself.  A system driven by a known (measured) input u(t) is made
                autonomous by appending t to the physical variables: then f must return
                1 for component k in every mode, every reset must leave it unchanged, and
                xi0[k] = 0.  HybridPINN does not learn this component; it inserts the
                exact time (see HybridPINN).  The default gamma_dot (autograd) then
                includes d gamma / dt, since f returns 1 for component k.
    """

    modes: tuple = ()
    guards: dict = {}
    nu: dict = {}
    n_state: int = 1
    mu_names: tuple = ()
    mu_box: tuple = ()
    xi0 = None
    sigma0 = None
    T: float = 1.0
    state_scale = None
    time_index = None

    def f(self, mode, xi, mu):
        raise NotImplementedError

    def gamma(self, mode, i, xi, mu):
        raise NotImplementedError

    def gamma_dot(self, mode, i, xi, mu):
        with torch.enable_grad():
            x = xi.detach().requires_grad_(True) if not xi.requires_grad else xi
            g = self.gamma(mode, i, x, mu)
            (grad,) = torch.autograd.grad(g.sum(), x, create_graph=True)
        return (grad * self.f(mode, x, mu)).sum(-1)

    def reset(self, mode, i, xi, mu):
        return xi

    def h(self, xi):
        return xi

    # admissible guard sequences (i_1, ..., i_J) from the known initial mode
    def candidates(self, J):
        out = []

        def extend(mode, seq):
            if len(seq) == J:
                out.append(tuple(seq))
                return
            for i in self.guards.get(mode, ()):
                extend(self.nu[(mode, i)], seq + [i])

        extend(self.sigma0, [])
        return out

    def mode_sequence(self, guard_seq):
        modes = [self.sigma0]
        for i in guard_seq:
            modes.append(self.nu[(modes[-1], i)])
        return modes


class BouncingBall(HybridFamily):
    """Example 1: xi = (q, v), one mode, one guard gamma = q, reset (q, -mu v)."""

    modes = (0,)
    guards = {0: (0,)}
    nu = {(0, 0): 0}
    n_state = 2
    mu_names = ("mu",)

    def __init__(self, q0=1.0, v0=0.0, T=2.0, g=9.81, mu_box=((0.3, 1.0),)):
        self.g = float(g)
        self.xi0 = np.array([q0, v0], dtype=float)
        self.sigma0 = 0
        self.T = float(T)
        self.mu_box = tuple(mu_box)
        vmax = math.sqrt(v0 ** 2 + 2 * self.g * max(q0, 0.0))
        self.state_scale = np.array([max(q0, 0.1), max(vmax, 0.1)])

    def f(self, mode, xi, mu):
        v = xi[..., 1]
        return torch.stack([v, torch.full_like(v, -self.g)], -1)

    def gamma(self, mode, i, xi, mu):
        return xi[..., 0]

    def gamma_dot(self, mode, i, xi, mu):
        return xi[..., 1]

    def reset(self, mode, i, xi, mu):
        m = mu[..., 0]
        return torch.stack([xi[..., 0], -m * xi[..., 1]], -1)

    def h(self, xi):
        return xi[..., :1]


# =============================================================================
# Exact solution of the bouncing ball (reference)
# =============================================================================
@dataclass
class BallReference:
    q0: float
    v0: float
    mu: float
    g: float
    T: float
    taus: list = field(default_factory=list)      # jump times tau_1..tau_J in (0, T)
    post: list = field(default_factory=list)      # (q, v) right after jump j (j = 0: initial state)

    def __post_init__(self):
        t, q, v = 0.0, self.q0, self.v0
        self.post = [(q, v)]
        self.t_zeno = math.inf          # accumulation time of the impacts, if before T
        for _ in range(10_000):
            s = (v + math.sqrt(v * v + 2 * self.g * q)) / self.g     # time to the ground
            if t + s >= self.T or s <= 0:
                break
            t += s
            vminus = v - self.g * s
            q, v = 0.0, -self.mu * vminus
            self.taus.append(t)
            self.post.append((q, v))
            if self.mu < 1 and len(self.taus) >= 2 and abs(vminus) < 1e-9:
                # Zeno: flights shrink geometrically, t_Z = t + 2 mu |v^-| / (g (1 - mu))
                self.t_zeno = t + 2 * self.mu * abs(vminus) / (self.g * (1 - self.mu))
                break
        if self.mu < 1 and self.taus:
            vm1 = self.impact_velocities()[0] if self.J else 0.0
            tz = self.taus[0] + 2 * self.mu * abs(vm1) / (self.g * (1 - self.mu))
            if tz < self.T:
                self.t_zeno = tz

    @property
    def J(self):
        return len(self.taus)

    def tau_full(self):
        return np.array([0.0] + list(self.taus) + [self.T])

    def arc(self, j, t):
        """psi_j(t): arc j extended to all t (Appendix A.3)."""
        t = np.asarray(t, dtype=float)
        tj = 0.0 if j == 0 else self.taus[j - 1]
        qj, vj = self.post[j]
        dt = t - tj
        return np.stack([qj + vj * dt - 0.5 * self.g * dt ** 2, vj - self.g * dt], -1)

    def state(self, t):
        """xi*(t) with the convention xi*(t) = xi*(t, j*_t), j*_t = number of jumps in [0, t]."""
        t = np.asarray(t, dtype=float)
        j = np.searchsorted(np.array(self.taus), t, side="right")
        out = np.zeros(t.shape + (2,))
        for k in range(self.J + 1):
            m = j == k
            if m.any():
                out[m] = self.arc(k, t[m])
        out[t >= self.t_zeno] = 0.0     # after a Zeno accumulation the ball rests on the ground
        return out, j

    def impact_velocities(self):
        out = []
        for j in range(self.J):
            tj = 0.0 if j == 0 else self.taus[j - 1]
            out.append(self.post[j][1] - self.g * (self.taus[j] - tj))
        return np.array(out)


def ball_data(ref: BallReference, K, noise, seed=0, sampling="uniform"):
    """Height samples y_k = q*(t_k) + zeta_k, zeta_k ~ N(0, noise^2)."""
    rng = np.random.default_rng(seed)
    if sampling == "uniform":
        t = np.sort(rng.uniform(0.0, ref.T, K))
    else:
        t = np.linspace(0.0, ref.T, K + 2)[1:-1]
    xi, _ = ref.state(t)
    y = xi[:, :1] + noise * rng.standard_normal((K, 1))
    return t, y


# =============================================================================
# The J+1 interval networks as one batched MLP with closed-form d/ds
# =============================================================================
_ACTS = {
    "tanh": (torch.tanh, lambda a, z: 1.0 - z * z),
    "relu": (torch.relu, lambda a, z: (a > 0).to(a.dtype)),
    "silu": (torch.nn.functional.silu,
             lambda a, z: torch.sigmoid(a) * (1.0 + a * (1.0 - torch.sigmoid(a)))),
    "sin": (torch.sin, lambda a, z: torch.cos(a)),
}


class BatchedMLP(torch.nn.Module):
    """P independent MLPs R -> R^n evaluated together.

    forward(s): s of shape (P, N) in [0, 1]  ->  y (P, N, n) and dy/ds (P, N, n).
    The input is mapped to x = 2 s - 1; hidden layers use the activation `act`;
    the output layer is linear and multiplied by `out_scale` (per component).
    """

    def __init__(self, P, n_out, width=32, depth=2, act="tanh", out_scale=None, seed=0, n_in=1):
        super().__init__()
        gen = torch.Generator().manual_seed(int(seed))
        dims = [n_in] + [width] * depth + [n_out]
        self.W = torch.nn.ParameterList()
        self.b = torch.nn.ParameterList()
        for a, b in zip(dims[:-1], dims[1:]):
            bound = math.sqrt(6.0 / (a + b))                  # Xavier uniform, per network
            self.W.append(torch.nn.Parameter((2 * torch.rand(P, a, b, generator=gen) - 1) * bound))
            self.b.append(torch.nn.Parameter(torch.zeros(P, 1, b)))
        self.act, self.dact = _ACTS[act]
        scale = torch.ones(n_out) if out_scale is None else torch.as_tensor(out_scale, dtype=torch.float64)
        self.register_buffer("out_scale", scale)
        self.P, self.n_out, self.width, self.depth = P, n_out, width, depth

    def forward(self, s, extra=None):
        """s: (P, N); extra: optional (P, N, n_in - 1) further inputs (no derivative)."""
        x = (2.0 * s - 1.0).unsqueeze(-1)
        dx = torch.full_like(x, 2.0)
        if extra is not None:
            x = torch.cat([x, extra], -1)
            dx = torch.cat([dx, torch.zeros_like(extra)], -1)
        z, dz = x, dx
        L = len(self.W)
        for k in range(L - 1):
            a = torch.baddbmm(self.b[k], z, self.W[k])
            da = torch.bmm(dz, self.W[k])
            z = self.act(a)
            dz = self.dact(a, z) * da
        y = torch.baddbmm(self.b[-1], z, self.W[-1]) * self.out_scale
        dy = torch.bmm(dz, self.W[-1]) * self.out_scale
        return y, dy

    def n_params_per_net(self):
        return sum(int(np.prod(p.shape[1:])) for p in list(self.W) + list(self.b))


# =============================================================================
# The PINN of one jump structure s = (J; i_1, ..., i_J)
# =============================================================================
DEFAULT_WEIGHTS = dict(data=1.0, flow=1.0, jump=1.0, guard=1.0, init=1.0, C=0.0, D=0.0)


class HybridPINN(torch.nn.Module):
    """Candidate phi_theta of Section 3 for a fixed jump structure.

    weights: the lambda's of (13) as a dict (keys data, flow, jump, guard, init, and
    optionally C, D for the one-sided penalties of the inequality conditions).
    mu_fixed: if given, mu is not trained (forward problem).

    Known time component (family.time_index = k, see HybridFamily): the networks have
    n_state - 1 outputs (state_scale without entry k), and the state is formed by
    inserting at position k the exact time t = tau_j + s (tau_{j+1} - tau_j) of interval j
    (at s = 0 and s = 1 the jump times tau_j and tau_{j+1} themselves; at a sample, its
    time t_k) and, in d xi / dt, its derivative 1.  The flow, init and jump residuals of
    component k are then exactly zero, and a guard that depends on t is differentiable in
    the jump times.
    """

    def __init__(self, family: HybridFamily, guard_seq, t_data=None, y_data=None,
                 width=32, depth=2, act="tanh", n_colloc=64, weights=None,
                 mu_init=None, mu_fixed=None, seed=0):
        super().__init__()
        self.family = family
        self.guard_seq = tuple(guard_seq)
        self.J = len(self.guard_seq)
        self.modes = family.mode_sequence(self.guard_seq)
        self.T = float(family.T)
        self.time_index = getattr(family, "time_index", None)
        if self.time_index is None:
            self.net = BatchedMLP(self.J + 1, family.n_state, width, depth, act,
                                  out_scale=family.state_scale, seed=seed)
        else:
            k, n = int(self.time_index), int(family.n_state)
            if n < 2 or not -n <= k < n:
                raise ValueError(f"time_index {self.time_index} is not a component of xi (n_state = {n}, "
                                 "and at least one component must be learned)")
            k = self.time_index = k % n
            if float(np.asarray(family.xi0, dtype=float)[k]) != 0.0:
                raise ValueError("the known time component must start at 0: xi0[time_index] = "
                                 f"{np.asarray(family.xi0)[k]}")
            scale = None if family.state_scale is None else np.delete(np.asarray(family.state_scale, dtype=float), k)
            self.net = BatchedMLP(self.J + 1, n - 1, width, depth, act, out_scale=scale, seed=seed)
        self.alpha = torch.nn.Parameter(torch.zeros(self.J + 1))
        self.lo = torch.tensor([b[0] for b in family.mu_box])
        self.hi = torch.tensor([b[1] for b in family.mu_box])
        self.mu_fixed = None if mu_fixed is None else torch.as_tensor(np.atleast_1d(mu_fixed), dtype=torch.float64)
        if mu_init is None:
            mu_init = 0.5 * (self.lo + self.hi)
        p = (torch.as_tensor(np.atleast_1d(mu_init), dtype=torch.float64) - self.lo) / (self.hi - self.lo)
        p = p.clamp(1e-6, 1 - 1e-6)
        self.mu_raw = torch.nn.Parameter(torch.log(p / (1 - p)), requires_grad=self.mu_fixed is None)
        self.register_buffer("xi0", torch.as_tensor(family.xi0, dtype=torch.float64))
        if t_data is None:
            t_data, y_data = np.zeros(0), np.zeros((0, 1))
        t_data = np.asarray(t_data, dtype=float)
        y_data = np.asarray(y_data, dtype=float)
        y_data = y_data.reshape(len(t_data), -1) if len(t_data) else y_data.reshape(0, 1)
        self.register_buffer("t_data", torch.as_tensor(t_data))
        self.register_buffer("y_data", torch.as_tensor(y_data))
        self.register_buffer("s_colloc", (torch.arange(n_colloc, dtype=torch.float64) + 0.5) / n_colloc)
        self.weights = dict(DEFAULT_WEIGHTS)
        if weights:
            self.weights.update(weights)
        self.n_colloc = n_colloc
        self.config = dict(width=width, depth=depth, act=act, n_colloc=n_colloc, seed=seed)
        if self.time_index is not None:
            self._check_time_component()

    def _check_time_component(self):
        """The family must treat component time_index as the time: f returns 1 for it in the
        modes of this candidate, and its resets leave it unchanged (checked at one state)."""
        fam, k = self.family, self.time_index
        with torch.no_grad():
            x = self.xi0.clone()
            x[k] = 0.5 * self.T
            mu = self.mu()
            for m in dict.fromkeys(self.modes):
                if float(fam.f(m, x, mu)[k]) != 1.0:
                    raise ValueError(f"f(mode {m!r}) must return 1 for the time component {k}")
            for m, i in zip(self.modes[:-1], self.guard_seq):
                if float(fam.reset(m, i, x, mu)[k]) != float(x[k]):
                    raise ValueError(f"the reset (mode {m!r}, guard {i!r}) must leave the time component {k} unchanged")

    # ---------------------------------------------------------------- params
    def deltas(self):
        return self.T * torch.softmax(self.alpha, 0)

    def taus(self):
        """(tau_0, ..., tau_{J+1}) = (0, tau_1, ..., tau_J, T)."""
        return torch.cat([torch.zeros(1), torch.cumsum(self.deltas(), 0)])

    def set_jump_times(self, taus):
        taus = np.sort(np.clip(np.asarray(taus, dtype=float), 1e-4 * self.T, (1 - 1e-4) * self.T))
        d = np.diff(np.concatenate([[0.0], taus, [self.T]]))
        d = np.maximum(d, 1e-6 * self.T)
        with torch.no_grad():
            self.alpha.copy_(torch.as_tensor(np.log(d / d.sum())))

    def mu(self):
        if self.mu_fixed is not None:
            return self.mu_fixed
        return self.lo + (self.hi - self.lo) * torch.sigmoid(self.mu_raw)

    def mu_value(self):
        return self.mu().detach().numpy().copy()

    def tau_value(self):
        return self.taus().detach().numpy()[1:self.J + 1].copy()

    # ------------------------------------------------------------ evaluation
    def _flow_field(self, xi, mu):
        """f_{sigma_j}(xi_j) for xi of shape (P, N, n)."""
        fam = self.family
        if len(set(self.modes)) == 1:
            return fam.f(self.modes[0], xi, mu)
        return torch.stack([fam.f(self.modes[j], xi[j], mu) for j in range(self.J + 1)], 0)

    def _with_time(self, y, t):
        """Insert the known time t (shape y.shape[:-1]) as component time_index of y (..., n-1)."""
        k = self.time_index
        return torch.cat([y[..., :k], t.unsqueeze(-1).expand(*y.shape[:-1], 1), y[..., k:]], -1)

    def intervals(self, S):
        """xi_hat and d xi_hat / dt at normalized times S (P, N)."""
        y, dy = self.net(S)
        dt = dy / self.deltas().view(-1, 1, 1)
        if self.time_index is None:
            return y, dt
        t = self.taus()[:-1].view(-1, 1) + S * self.deltas().view(-1, 1)      # tau_j + s (tau_{j+1} - tau_j)
        return self._with_time(y, t), self._with_time(dt, torch.ones_like(t))

    def endpoints(self):
        """xi_hat at s = 0 and s = 1 for every interval: (P, n), (P, n)."""
        S = torch.tensor([0.0, 1.0]).expand(self.J + 1, 2)
        y, _ = self.net(S)
        if self.time_index is None:
            return y[:, 0], y[:, 1]
        taus = self.taus()                     # the time is tau_j at s = 0 and tau_{j+1} at s = 1
        return self._with_time(y[:, 0], taus[:-1]), self._with_time(y[:, 1], taus[1:])

    def data_assignment(self, taus=None):
        taus = self.taus() if taus is None else taus
        return torch.clamp(torch.searchsorted(taus[1:self.J + 1].detach().contiguous(), self.t_data, right=True),
                           0, self.J)

    def predict(self, t):
        """xi_hat(t, j_t) with j_t = #{j >= 1 : tau_j <= t} (numpy in/out)."""
        t = np.asarray(t, dtype=float)
        with torch.no_grad():
            taus = self.taus()
            tt = torch.as_tensor(t)
            j = torch.clamp(torch.searchsorted(taus[1:self.J + 1].contiguous(), tt, right=True), 0, self.J)
            s = (tt - taus[j]) / (taus[j + 1] - taus[j])
            S = torch.zeros(self.J + 1, len(t))
            S[j, torch.arange(len(t))] = s
            y, _ = self.net(S)
            xi = y[j, torch.arange(len(t))]
            if self.time_index is not None:
                xi = self._with_time(xi, tt)
        return xi.numpy(), j.numpy()

    def arc(self, j, t):
        """xi_hat(t, j) on [tau_j, tau_{j+1}] (numpy)."""
        t = np.asarray(t, dtype=float)
        with torch.no_grad():
            taus = self.taus()
            s = (torch.as_tensor(t) - taus[j]) / (taus[j + 1] - taus[j])
            S = torch.zeros(self.J + 1, len(t))
            S[j] = s
            y, dy = self.net(S)
        if self.time_index is None:
            return y[j].numpy(), (dy[j] / self.deltas()[j]).detach().numpy()
        with torch.no_grad():
            tt = torch.as_tensor(t)
            xi = self._with_time(y[j], tt)
            xidot = self._with_time(dy[j] / self.deltas()[j], torch.ones_like(tt))
        return xi.numpy(), xidot.numpy()

    # ------------------------------------------------------------------ loss
    def loss_terms(self):
        fam, mu = self.family, self.mu()
        taus, deltas = self.taus(), self.deltas()
        P = self.J + 1
        out = {}
        # L_data: sample k is compared with network j_k
        if len(self.t_data):
            jk = self.data_assignment(taus)
            s = (self.t_data - taus[jk]) / deltas[jk]
            S = torch.zeros(P, len(self.t_data))
            S = S.index_put((jk, torch.arange(len(self.t_data))), s)
            y, _ = self.net(S)
            if self.time_index is None:
                yk = fam.h(y[jk, torch.arange(len(self.t_data))])
            else:                              # tau_j + s (tau_{j+1} - tau_j) = t_k: the sample times
                yk = fam.h(self._with_time(y[jk, torch.arange(len(self.t_data))], self.t_data))
            out["data"] = ((yk - self.y_data) ** 2).sum(-1).mean()
        else:
            out["data"] = torch.zeros(())
        # L_flow: N_c collocation points in each interval (fixed in s, move with tau)
        S = self.s_colloc.expand(P, -1)
        xi, xidot = self.intervals(S)
        e = xidot - self._flow_field(xi, mu)
        out["flow"] = (e ** 2).sum(-1).mean()
        # one-sided penalty of the flow-set condition (optional, Notes D1)
        if self.weights.get("C", 0.0) > 0:
            lc = torch.zeros(())
            for j in range(P):
                for i in fam.guards.get(self.modes[j], ()):
                    lc = lc + (torch.relu(-fam.gamma(self.modes[j], i, xi[j], mu)) ** 2).mean()
            out["C"] = lc / P
        # jump, guard, init terms
        x0, x1 = self.endpoints()
        out["init"] = ((x0[0] - self.xi0) ** 2).sum()
        lj, lg, ld = torch.zeros(()), torch.zeros(()), torch.zeros(())
        for j in range(1, self.J + 1):
            i, m = self.guard_seq[j - 1], self.modes[j - 1]
            xm, xp = x1[j - 1], x0[j]
            lj = lj + ((xp - fam.reset(m, i, xm, mu)) ** 2).sum()
            lg = lg + fam.gamma(m, i, xm, mu) ** 2
            if self.weights.get("D", 0.0) > 0:
                ld = ld + torch.relu(fam.gamma_dot(m, i, xm, mu)) ** 2
        out["jump"], out["guard"] = lj, lg
        if self.weights.get("D", 0.0) > 0:
            out["D"] = ld
        return out

    def loss(self):
        terms = self.loss_terms()
        total = sum(self.weights[k] * v for k, v in terms.items() if self.weights.get(k, 0.0) > 0)
        return total, terms

    # ---------------------------------------------------------------- defect
    def defect(self, n_fine=4001):
        """The defects (16) and the defect (17), with the trained parameter mu.

        delta_flow: trapezoidal rule on n_fine points per interval; delta_C: max over
        the same points.  Also returns the data misfit rms = sqrt(L_data).
        """
        fam = self.family
        with torch.no_grad():
            mu = self.mu()
            P = self.J + 1
            sf = torch.linspace(0.0, 1.0, n_fine)
            xi, xidot = self.intervals(sf.expand(P, -1))
            e = (xidot - self._flow_field(xi, mu)).norm(dim=-1)              # (P, n_fine)
            d = self.deltas()
            w = torch.full((n_fine,), 1.0 / (n_fine - 1))
            w[0] = w[-1] = 0.5 / (n_fine - 1)
            d_flow = float((d * (e * w).sum(1)).sum())
            d_C = 0.0
            for j in range(P):
                for i in fam.guards.get(self.modes[j], ()):
                    d_C = max(d_C, float(torch.relu(-fam.gamma(self.modes[j], i, xi[j], mu)).max()))
            x0, x1 = self.endpoints()
            d_init = float((x0[0] - self.xi0).norm())
            d_jump = d_guard = d_D = 0.0
            for j in range(1, self.J + 1):
                i, m = self.guard_seq[j - 1], self.modes[j - 1]
                xm, xp = x1[j - 1], x0[j]
                d_jump = max(d_jump, float((xp - fam.reset(m, i, xm, mu)).norm()))
                d_guard = max(d_guard, float(fam.gamma(m, i, xm, mu).abs()))
                d_D = max(d_D, float(torch.relu(fam.gamma_dot(m, i, xm, mu))))
            terms = self.loss_terms()
        out = dict(init=d_init, flow=d_flow, jump=d_jump, guard=d_guard, C=d_C, D=d_D)
        out["delta"] = max(out.values())
        out["rms"] = float(terms["data"].sqrt()) if len(self.t_data) else 0.0
        return out


# =============================================================================
# Initial jump times from the data (piecewise-quadratic segmentation, exact DP)
# =============================================================================
def segment_init(t_data, y_data, J, degree=2, min_points=4):
    """Split the samples into J+1 consecutive groups, fit a polynomial of the given
    degree to each, and minimize the total squared misfit by dynamic programming.
    Returns the J break times (midpoints between consecutive groups)."""
    t = np.asarray(t_data, dtype=float)
    y = np.asarray(y_data, dtype=float).reshape(len(t), -1)
    K = len(t)
    if J == 0:
        return np.zeros(0)
    if K < (J + 1) * min_points:
        return np.linspace(0, t[-1], J + 2)[1:-1]
    tn = (t - t[0]) / max(t[-1] - t[0], 1e-12)
    V = np.vander(tn, degree + 1)
    cost = np.full((K, K), np.inf)
    for a in range(K):
        for b in range(a + min_points - 1, K):
            coef, *_ = np.linalg.lstsq(V[a:b + 1], y[a:b + 1], rcond=None)
            cost[a, b] = np.sum((V[a:b + 1] @ coef - y[a:b + 1]) ** 2)
    best = np.full((J + 2, K), np.inf)
    arg = np.zeros((J + 2, K), dtype=int)
    best[1] = cost[0]
    for n in range(2, J + 2):
        for b in range(K):
            c = best[n - 1, :b] + cost[1:b + 1, b]
            if len(c):
                k = int(np.argmin(c))
                best[n, b], arg[n, b] = c[k], k
    breaks, b = [], K - 1
    for n in range(J + 1, 1, -1):
        k = arg[n, b]
        breaks.append(0.5 * (t[k] + t[k + 1]))
        b = k
    return np.array(breaks[::-1])


def segment_costs(t_data, y_data, degree=2, min_points=4):
    """The cost matrix of segment_init, for long records: cost[a, b] = least-squares misfit
    of a polynomial of the given degree fitted to the samples a..b, and inf if the
    segment has fewer than min_points samples (in particular for b < a).

    segment_init solves K^2/2 small least-squares problems with np.linalg.lstsq.  Here,
    for every start a, the least-squares problem of the samples a, a+1, ... is updated
    one sample at a time by Givens rotations (sequential QR: the running sums of the
    normal equations in square-root form), for all starts a at once; the misfit is the
    sum of the squared parts of the new samples that the polynomial cannot fit.  The
    polynomial basis is shifted to the first sample of each segment (the same space as
    segment_init's basis), which keeps short segments well conditioned.  Plain running
    sums of the normal equations are not used: for K ~ 1500 their cancellation errors
    exceed the misfit of short segments.  K vectorized steps, O(K^2 (degree+1)^2) work.

    The matrix does not depend on J: compute it once and pass it to segment_init_fast
    for every J."""
    t = np.asarray(t_data, dtype=float)
    y = np.asarray(y_data, dtype=float).reshape(len(t), -1)
    K, p, m = len(t), degree + 1, y.shape[1]
    tn = (t - t[0]) / max(t[-1] - t[0], 1e-12) if K else t
    cost = np.full((K, K), np.inf)
    R = np.zeros((K, p, p))                # triangular factor of segment a (row a)
    z = np.zeros((K, p, m))                # rotated right-hand sides
    rss = np.zeros(K)                      # misfit of the samples a..a+L so far
    for L in range(K):                     # add sample a+L to every segment a = 0..K-1-L
        na = K - L
        a = np.arange(na)
        v = np.vander(tn[a + L] - tn[a], p)      # new row of the design matrix (shifted basis)
        w = y[a + L].copy()                       # new right-hand side
        for i in range(p):                        # rotate the new row into row i of R
            Rii, vi = R[:na, i, i], v[:, i]
            r = np.hypot(Rii, vi)
            nz = r > 0
            rr = np.where(nz, r, 1.0)
            c = np.where(nz, Rii / rr, 1.0)[:, None]
            s = np.where(nz, vi / rr, 0.0)[:, None]
            Ri, vv = R[:na, i, i:], v[:, i:]
            R_new = c * Ri + s * vv
            v[:, i:] = c * vv - s * Ri
            R[:na, i, i:] = R_new
            zi = z[:na, i]
            z_new = c * zi + s * w
            w = c * w - s * zi
            z[:na, i] = z_new
        rss[:na] += (w * w).sum(1)                # the part of the new sample left unexplained
        if L + 1 >= min_points:
            cost[a, a + L] = rss[:na]
    return cost


def segment_from_costs(t_data, cost, J):
    """The dynamic program of segment_init on a precomputed cost matrix (segment_costs):
    the J break times (midpoints between consecutive groups) of the best split of the
    samples into J+1 consecutive groups.  The same code as segment_init (same tie-breaking:
    the first minimum).  Assumes K >= (J+1) min_points (see segment_init_fast)."""
    t = np.asarray(t_data, dtype=float)
    K = len(t)
    if J == 0:
        return np.zeros(0)
    best = np.full((J + 2, K), np.inf)
    arg = np.zeros((J + 2, K), dtype=int)
    best[1] = cost[0]
    for n in range(2, J + 2):
        for b in range(K):
            c = best[n - 1, :b] + cost[1:b + 1, b]
            if len(c):
                k = int(np.argmin(c))
                best[n, b], arg[n, b] = c[k], k
    breaks, b = [], K - 1
    for n in range(J + 1, 1, -1):
        k = arg[n, b]
        breaks.append(0.5 * (t[k] + t[k + 1]))
        b = k
    return np.array(breaks[::-1])


def segment_init_fast(t_data, y_data, J, degree=2, min_points=4, cost=None):
    """segment_init for long records: the same break times (same costs, same fallback to
    equally spaced times when K < (J+1) min_points, same dynamic program), with the costs
    from segment_costs.  `cost`: the matrix segment_costs(t_data, y_data, degree,
    min_points), computed once and reused for every J; computed here if None."""
    t = np.asarray(t_data, dtype=float)
    K = len(t)
    if J == 0:
        return np.zeros(0)
    if K < (J + 1) * min_points:
        return np.linspace(0, t[-1], J + 2)[1:-1]
    if cost is None:
        cost = segment_costs(t, y_data, degree, min_points)
    return segment_from_costs(t, cost, J)


# =============================================================================
# Training: Adam, then L-BFGS (all variables), then L-BFGS with tau fixed
# =============================================================================
class _StopTraining(Exception):
    pass


def train(model, n_adam=3000, lr=5e-3, lr_final=1e-4, n_lbfgs=2000, n_lbfgs_fixed=1000,
          history_every=50, callback=None, callback_every=50, verbose=False):
    """Adam (exponentially decaying learning rate), then L-BFGS on all variables,
    then L-BFGS on the weights and mu with the jump times fixed.

    callback(model, it, stage) is called every `callback_every` loss evaluations in
    all stages; if it returns True, training stops (hist["stopped"] = True).
    `it` counts loss evaluations (Adam steps + L-BFGS function evaluations).
    Returns a history dict with the loss terms, mu and tau along training."""
    hist = dict(it=[], total=[], terms=[], mu=[], tau=[], stage=[], time=[], stopped=False)
    t0 = time.perf_counter()
    state = {"it": 0}

    def record(stage, total, terms):
        hist["it"].append(state["it"])
        hist["total"].append(float(total))
        hist["terms"].append({k: float(v) for k, v in terms.items()})
        hist["mu"].append(np.atleast_1d(model.mu_value()).tolist())
        hist["tau"].append(np.asarray(model.tau_value()).tolist())
        hist["stage"].append(stage)
        hist["time"].append(time.perf_counter() - t0)

    def maybe_callback(stage):
        if callback is not None and state["it"] % callback_every == 0:
            if callback(model, state["it"], stage):
                raise _StopTraining

    params = [p for p in model.parameters() if p.requires_grad]
    try:
        if n_adam > 0:
            opt = torch.optim.Adam(params, lr=lr)
            gamma = (lr_final / lr) ** (1.0 / max(n_adam, 1))
            sched = torch.optim.lr_scheduler.ExponentialLR(opt, gamma)
            for k in range(n_adam):
                maybe_callback("adam")
                opt.zero_grad()
                total, terms = model.loss()
                total.backward()
                if k % history_every == 0:
                    record("adam", total.detach(), {a: b.detach() for a, b in terms.items()})
                opt.step()
                sched.step()
                state["it"] += 1
                if verbose and k % 1000 == 0:
                    print(f"  adam {k:5d} loss {float(total):.3e} " +
                          " ".join(f"{a} {float(b):.2e}" for a, b in terms.items()), flush=True)

        for stage, plist in (("lbfgs", params),
                             ("lbfgs_fixed_tau", [p for n, p in model.named_parameters()
                                                  if p.requires_grad and "alpha" not in n])):
            n_iter = n_lbfgs if stage == "lbfgs" else n_lbfgs_fixed
            if n_iter <= 0 or len(plist) == 0:
                continue
            if stage == "lbfgs_fixed_tau" and getattr(model, "J", 1) == 0:
                continue
            opt = torch.optim.LBFGS(plist, lr=1.0, max_iter=n_iter, max_eval=int(1.5 * n_iter),
                                    history_size=50, tolerance_grad=1e-14, tolerance_change=1e-16,
                                    line_search_fn="strong_wolfe")
            counter = {"n": 0}

            def closure():
                maybe_callback(stage)
                opt.zero_grad()
                total, terms = model.loss()
                total.backward()
                if counter["n"] % history_every == 0:
                    record(stage, total.detach(), {a: b.detach() for a, b in terms.items()})
                counter["n"] += 1
                state["it"] += 1
                return total

            try:
                opt.step(closure)
            except RuntimeError as err:          # pragma: no cover - defensive
                if verbose:
                    print("  L-BFGS stopped:", err)
            if verbose:
                total, terms = model.loss()
                print(f"  {stage}: {counter['n']} evaluations, loss {float(total):.3e}", flush=True)
    except _StopTraining:
        hist["stopped"] = True
    total, terms = model.loss()
    record("final", total.detach(), {a: b.detach() for a, b in terms.items()})
    hist["n_evals"] = state["it"]
    hist["seconds"] = time.perf_counter() - t0
    return hist


# =============================================================================
# Structure inference (Algorithm 1)
# =============================================================================
def accept(defect, delta_tol, noise, kappa=1.5, rms_floor=1e-4):
    """Acceptance test of Section 3.3: small defect and a data fit at the noise level."""
    rms_tol = max(kappa * noise, rms_floor)
    return bool(defect["delta"] <= delta_tol and defect["rms"] <= rms_tol)


def infer_structure(family, t_data, y_data, noise, J_max=6, delta_tol=1e-2, kappa=1.5,
                    stop_at_first=True, model_kwargs=None, train_kwargs=None, seed=0,
                    verbose=True, keep_models=False, rms_floor=1e-4, fast_segmentation=False):
    """Algorithm 1.  For J = 0, 1, ..., J_max and every admissible guard sequence
    (i_1, ..., i_J), train one candidate and apply the acceptance test.  The initial jump
    times of all candidates with J jumps come from the segmentation of the data into J + 1
    groups; the network seed of the candidate with guard sequence number c is
    seed + 1000 J + 100 c.

    Returns (model, records, models):
      model    the accepted candidate with the smallest defect at the smallest J that has an
               accepted candidate, or None if no candidate with at most J_max jumps is accepted;
      records  one dict per trained candidate;
      models   with keep_models, the dict (J, c) -> trained candidate, else None.
    stop_at_first=True stops at that J, as Algorithm 1 does; stop_at_first=False trains every
    jump structure up to J_max (to show all candidates) and returns the same candidate.
    fast_segmentation: initial jump times from segment_init_fast with one cost matrix for
    all J (the same break times as segment_init, for long records)."""
    model_kwargs = dict(model_kwargs or {})
    train_kwargs = dict(train_kwargs or {})
    records, models, returned = [], {}, None
    cost = segment_costs(t_data, y_data) if fast_segmentation else None
    for J in range(J_max + 1):
        if fast_segmentation:
            tau0 = segment_init_fast(t_data, y_data, J, cost=cost)
        else:
            tau0 = segment_init(t_data, y_data, J)
        accepted = []
        for c, gseq in enumerate(family.candidates(J)):
            sd = seed + 1000 * J + 100 * c
            model = HybridPINN(family, gseq, t_data, y_data, seed=sd, **model_kwargs)
            model.set_jump_times(tau0)
            t0 = time.perf_counter()
            hist = train(model, **train_kwargs)
            d = model.defect()
            ok = accept(d, delta_tol, noise, kappa, rms_floor)
            rec = dict(J=J, guards=list(gseq), seed=sd, defect=d, accepted=ok,
                       loss=hist["total"][-1], terms=hist["terms"][-1], mu=model.mu_value().tolist(),
                       tau=model.tau_value().tolist(), seconds=time.perf_counter() - t0)
            records.append(rec)
            if keep_models:
                model.history = hist
                models[(J, c)] = model
            if verbose:
                print(f"J={J} guards={gseq}: loss {rec['loss']:.3e} delta {d['delta']:.2e} "
                      f"(C {d['C']:.1e}, D {d['D']:.1e}) rms {d['rms']:.2e} mu {rec['mu']} "
                      f"{'ACCEPT' if ok else 'reject'} [{rec['seconds']:.0f}s]", flush=True)
            if ok:
                accepted.append((d["delta"], c, model))
        if accepted and returned is None:
            returned = min(accepted, key=lambda z: z[:2])[2]
            if stop_at_first:
                break
    return returned, records, (models if keep_models else None)


# =============================================================================
# Errors with respect to the exact ball solution
# =============================================================================
def ball_errors(model: HybridPINN, ref: BallReference, n_fine=2001):
    """Errors of Theorem 1 (ii)-(iii) and global relative L2 errors."""
    out = {}
    tg = np.linspace(0.0, ref.T, 20001)
    xh, _ = model.predict(tg)
    xs, _ = ref.state(tg)
    out["rel_L2_q"] = float(np.linalg.norm(xh[:, 0] - xs[:, 0]) / np.linalg.norm(xs[:, 0]))
    out["rel_L2_v"] = float(np.linalg.norm(xh[:, 1] - xs[:, 1]) / np.linalg.norm(xs[:, 1]))
    out["mu"] = model.mu_value().tolist()
    out["mu_err"] = float(abs(model.mu_value()[0] - ref.mu))
    out["J"] = model.J
    if model.J == ref.J:
        th = model.taus().detach().numpy()
        ts = ref.tau_full()
        out["tau_err"] = float(np.max(np.abs(th[1:-1] - ts[1:-1]))) if ref.J else 0.0
        e_common, e_ext = 0.0, 0.0
        for j in range(ref.J + 1):
            a, b = max(th[j], ts[j]), min(th[j + 1], ts[j + 1])
            if b > a:
                tt = np.linspace(a, b, n_fine)
                xa, _ = model.arc(j, tt)
                e_common = max(e_common, float(np.max(np.linalg.norm(xa - ref.arc(j, tt), axis=1))))
            tt = np.linspace(th[j], th[j + 1], n_fine)
            xa, _ = model.arc(j, tt)
            e_ext = max(e_ext, float(np.max(np.linalg.norm(xa - ref.arc(j, tt), axis=1))))
        out["traj_err"] = e_common          # Theorem 1 (iii)
        out["traj_err_ext"] = e_ext         # Appendix C, closeness of hybrid arcs
    return out


# =============================================================================
# Misc
# =============================================================================
def save_json(obj, path):
    def conv(o):
        if isinstance(o, (np.floating,)):
            return float(o)
        if isinstance(o, (np.integer,)):
            return int(o)
        if isinstance(o, np.ndarray):
            return o.tolist()
        if isinstance(o, torch.Tensor):
            return o.detach().cpu().numpy().tolist()
        raise TypeError(type(o))
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    with open(path, "w") as fh:
        json.dump(obj, fh, indent=1, default=conv)


def environment():
    import platform
    import sys
    return dict(python=sys.version.split()[0], numpy=np.__version__, torch=torch.__version__,
                platform=platform.platform(), processor=platform.processor())


# =============================================================================
# Parametric surrogate (Section 3.5): mu as an input of the networks
# =============================================================================
class ParametricHybridPINN(torch.nn.Module):
    """Surrogate of the solutions of H_mu for all mu in a box [mu_lo, mu_hi] on which
    the jump structure s = (J; i_1..i_J) is fixed.

    Network j maps (s, nu) to xi_hat(t, j; mu), with s the normalized time of interval j
    and nu = 2 (mu - mu_lo)/(mu_hi - mu_lo) - 1.  The jump times are functions of mu:
    (tau_{j+1}(mu) - tau_j(mu))_j = T softmax(a(mu)), with a a small tanh network.
    The loss is the physics part of (13) (flow, jump, guard, init) averaged over a
    fixed grid of n_mu parameter values; no data are used.
    One scalar parameter (the restitution coefficient) for simplicity.
    """

    def __init__(self, family: HybridFamily, guard_seq, mu_range, width=64, depth=3, tau_width=32,
                 tau_depth=2, n_colloc=64, n_mu=33, weights=None, seed=0):
        super().__init__()
        if getattr(family, "time_index", None) is not None:
            raise NotImplementedError("ParametricHybridPINN does not support a known time component "
                                      f"(family.time_index = {family.time_index}); use HybridPINN")
        self.family = family
        self.guard_seq = tuple(guard_seq)
        self.J = len(self.guard_seq)
        self.modes = family.mode_sequence(self.guard_seq)
        self.T = float(family.T)
        self.mu_lo, self.mu_hi = float(mu_range[0]), float(mu_range[1])
        self.net = BatchedMLP(self.J + 1, family.n_state, width, depth, "tanh",
                              out_scale=family.state_scale, seed=seed, n_in=2)
        torch.manual_seed(seed + 7)
        layers, n_in = [], 1
        for _ in range(tau_depth):
            layers += [torch.nn.Linear(n_in, tau_width), torch.nn.Tanh()]
            n_in = tau_width
        last = torch.nn.Linear(n_in, self.J + 1)
        torch.nn.init.zeros_(last.weight)
        torch.nn.init.zeros_(last.bias)
        self.tau_net = torch.nn.Sequential(*layers, last)
        self.register_buffer("xi0", torch.as_tensor(family.xi0, dtype=torch.float64))
        self.register_buffer("s_colloc", (torch.arange(n_colloc, dtype=torch.float64) + 0.5) / n_colloc)
        self.register_buffer("mu_grid", torch.linspace(self.mu_lo, self.mu_hi, n_mu))
        self.weights = dict(DEFAULT_WEIGHTS)
        self.weights["data"] = 0.0
        if weights:
            self.weights.update(weights)
        self.config = dict(width=width, depth=depth, tau_width=tau_width, tau_depth=tau_depth,
                           n_colloc=n_colloc, n_mu=n_mu, seed=seed, mu_range=[self.mu_lo, self.mu_hi])

    # ---------------------------------------------------------------- params
    def nu(self, mu):
        return 2.0 * (mu - self.mu_lo) / (self.mu_hi - self.mu_lo) - 1.0

    def deltas(self, mu):
        """(N_mu, J+1) interval lengths."""
        a = self.tau_net(self.nu(mu).reshape(-1, 1))
        return self.T * torch.softmax(a, -1)

    def taus(self, mu):
        d = self.deltas(mu)
        return torch.cat([torch.zeros(d.shape[0], 1), torch.cumsum(d, -1)], -1)

    def set_jump_times(self, taus):
        """Initialize a(mu) to constant interval lengths matching `taus`."""
        taus = np.sort(np.asarray(taus, dtype=float))
        d = np.diff(np.concatenate([[0.0], taus, [self.T]]))
        with torch.no_grad():
            self.tau_net[-1].bias.copy_(torch.as_tensor(np.log(d / d.sum())))

    def mu_value(self):
        return np.array([0.5 * (self.mu_lo + self.mu_hi)])

    def tau_value(self):
        with torch.no_grad():
            return self.taus(torch.tensor([0.5 * (self.mu_lo + self.mu_hi)]))[0, 1:self.J + 1].numpy()

    # ------------------------------------------------------------ evaluation
    def _eval(self, S, mu):
        """S: (P, N_mu, N) normalized times; mu: (N_mu,). Returns xi, d xi/dt (P, N_mu, N, n)."""
        P, Nm, N = S.shape
        extra = self.nu(mu).view(1, Nm, 1, 1).expand(P, Nm, N, 1).reshape(P, Nm * N, 1)
        y, dy = self.net(S.reshape(P, Nm * N), extra)
        y = y.reshape(P, Nm, N, -1)
        dy = dy.reshape(P, Nm, N, -1)
        d = self.deltas(mu).T.reshape(P, Nm, 1, 1)
        return y, dy / d

    def loss_terms(self, mu=None):
        fam = self.family
        mu = self.mu_grid if mu is None else mu
        P, Nm = self.J + 1, len(mu)
        S = self.s_colloc.view(1, 1, -1).expand(P, Nm, -1)
        xi, xidot = self._eval(S, mu)
        mu_b = mu.view(1, Nm, 1, 1)
        if len(set(self.modes)) == 1:
            f = fam.f(self.modes[0], xi, mu_b)
        else:
            f = torch.stack([fam.f(self.modes[j], xi[j], mu_b[0]) for j in range(P)], 0)
        out = {"flow": ((xidot - f) ** 2).sum(-1).mean()}
        Se = torch.tensor([0.0, 1.0]).view(1, 1, 2).expand(P, Nm, 2)
        xe, _ = self._eval(Se, mu)
        x0, x1 = xe[:, :, 0], xe[:, :, 1]                              # (P, N_mu, n)
        out["init"] = ((x0[0] - self.xi0) ** 2).sum(-1).mean()
        lj, lg = torch.zeros(()), torch.zeros(())
        mu_c = mu.view(Nm, 1)
        for j in range(1, self.J + 1):
            i, m = self.guard_seq[j - 1], self.modes[j - 1]
            lj = lj + ((x0[j] - fam.reset(m, i, x1[j - 1], mu_c)) ** 2).sum(-1).mean()
            lg = lg + (fam.gamma(m, i, x1[j - 1], mu_c) ** 2).mean()
        out["jump"], out["guard"] = lj, lg
        return out

    def loss(self):
        terms = self.loss_terms()
        total = sum(self.weights[k] * v for k, v in terms.items() if self.weights.get(k, 0.0) > 0)
        return total, terms

    def frozen(self, mu):
        """A HybridPINN-like view at a fixed scalar mu (for predict / arc / defect)."""
        return _FrozenParametric(self, float(mu))


class _FrozenParametric:
    """Evaluation of a ParametricHybridPINN at one parameter value."""

    def __init__(self, model: ParametricHybridPINN, mu):
        self.m, self.mu_s = model, mu
        self.J, self.modes, self.guard_seq, self.family = model.J, model.modes, model.guard_seq, model.family
        self.mu_t = torch.tensor([mu])

    def taus(self):
        with torch.no_grad():
            return self.m.taus(self.mu_t)[0]

    def mu_value(self):
        return np.array([self.mu_s])

    def tau_value(self):
        return self.taus().numpy()[1:self.J + 1]

    def _interval(self, j, s):
        P = self.J + 1
        S = torch.zeros(P, 1, len(s))
        S[j, 0] = s
        with torch.no_grad():
            xi, xidot = self.m._eval(S, self.mu_t)
        return xi[j, 0], xidot[j, 0]

    def arc(self, j, t):
        taus = self.taus()
        s = (torch.as_tensor(np.asarray(t, dtype=float)) - taus[j]) / (taus[j + 1] - taus[j])
        xi, xd = self._interval(j, s)
        return xi.numpy(), xd.numpy()

    def predict(self, t):
        t = np.asarray(t, dtype=float)
        taus = self.taus().numpy()
        j = np.clip(np.searchsorted(taus[1:self.J + 1], t, side="right"), 0, self.J)
        out = np.zeros((len(t), self.family.n_state))
        for k in range(self.J + 1):
            msk = j == k
            if msk.any():
                out[msk] = self.arc(k, t[msk])[0]
        return out, j

    def defect(self, n_fine=4001):
        fam, mu = self.family, self.mu_t.view(1)
        sf = torch.linspace(0.0, 1.0, n_fine)
        taus = self.taus()
        d_flow, d_C = 0.0, 0.0
        x0s, x1s = [], []
        for j in range(self.J + 1):
            xi, xd = self._interval(j, sf)
            e = (xd - fam.f(self.modes[j], xi, mu)).norm(dim=-1)
            w = torch.full((n_fine,), 1.0 / (n_fine - 1))
            w[0] = w[-1] = 0.5 / (n_fine - 1)
            d_flow += float((taus[j + 1] - taus[j]) * (e * w).sum())
            for i in fam.guards.get(self.modes[j], ()):
                d_C = max(d_C, float(torch.relu(-fam.gamma(self.modes[j], i, xi, mu)).max()))
            x0s.append(xi[0])
            x1s.append(xi[-1])
        d_init = float((x0s[0] - self.m.xi0).norm())
        d_jump = d_guard = d_D = 0.0
        for j in range(1, self.J + 1):
            i, m = self.guard_seq[j - 1], self.modes[j - 1]
            xm, xp = x1s[j - 1], x0s[j]
            d_jump = max(d_jump, float((xp - fam.reset(m, i, xm, mu)).norm()))
            d_guard = max(d_guard, float(fam.gamma(m, i, xm, mu).abs()))
            d_D = max(d_D, float(torch.relu(fam.gamma_dot(m, i, xm, mu))))
        out = dict(init=d_init, flow=d_flow, jump=d_jump, guard=d_guard, C=d_C, D=d_D)
        out["delta"] = max(out.values())
        out["rms"] = 0.0
        return out
