"""exp_pin_surrogate.py -- Section 5.2.3 of the paper: a parametric surrogate of the pin extraction.

Problem 3 for the hybrid model (18) of the press-fitted pin: one set of networks gives the solution
for every kinetic friction coefficient mu_k in M' = [MU_RANGE], with the static one fixed at
mu_s = 0.45.  No data are used.

Hook height.  In the forward and inverse problems, U(t) is the hook height recorded in the simulated
pull.  That signal contains the reaction of the robot axis to the slips of that pull (the hook jumps
forward by 0.8 mm at each slip), which occur at other times when mu_k changes.  For the surrogate
the hook follows its commanded motion, U(t) = PULL_SPEED t (HOOK = "ramp"); HOOK = "recorded" uses the
recorded signal (in an earlier run with it, results/pin_surrogate_recorded/, the jump times of the
surrogate were wrong by up to 18 ms).  The horizon is T_SUR, shortly after the pin has left the fit
for every mu_k in M'.  On M' all solutions have the jump structure S K S K S K S K R.

Model (Section 3.5, with the known time component of the pin):
  * network j maps (u, nu) to (q, v) on flow interval j, where u is the normalized time of the
    interval and nu = 2 (mu_k - lo)/(hi - lo) - 1; the time t = tau_j(mu) + u (tau_{j+1}(mu) - tau_j(mu))
    is inserted exactly;
  * the lengths of the flow intervals are functions of mu: interval j takes the fraction
    sigmoid(r_j(nu)) of what is left of [0, T] after the intervals before it, with one small network
    r_j per jump (so tau_j(mu) depends on r_1, ..., r_j only), and the last interval takes the rest;
  * the loss is the physics part of (13) (flow, jump, guard, initial terms), averaged over equally
    spaced training values of mu_k: N_MU = 11 in the time marching, N_MU_JOINT = 21 in the last stage
    (with 11 values in the last stage, the defect between two training values reaches 0.07).

Training, as in the forward problem (exp_pin_forward.py): time marching -- network j and its interval
length are trained alone, from the reset of the end state of network j-1 until the triggering guard
vanishes, for all training values of mu_k at once (function march; sticks with the time in units of
0.1 s) -- and then all networks together with the interval lengths fixed (L-BFGS, time in units of
T2 = 0.1 s).

Result (results/pin_surrogate.json): on M' the defect is below the tolerance at all 41 test values
(1.0e-3 to 9.3e-3), the jump times are within 0.30 ms of the event-driven solution, and the relative
errors of the deflection and of the velocity are at most 0.42 % and 3.4 %.

The reference is the event-driven solution of the same model (pin_model.reference_solution) at each
test value; it is used only to evaluate the errors.

Outputs (results/): pin_surrogate.json, pin_surrogate_ckpt/*.pt, pin_surrogate_curves.npz, logs/.

    cd code && KMP_DUPLICATE_LIB_OK=TRUE python3 exp_pin_surrogate.py            # about 30 min, one process
    KMP_DUPLICATE_LIB_OK=TRUE python3 exp_pin_surrogate.py --report              # evaluation only
"""
import os

os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")

import argparse
import time

import numpy as np
import torch

import config as cf
import hpinn as hp
import pin_model as pm
from exp_pin_forward import T1, T2

MU_S = pm.MU_TRUE[0]                    # static friction coefficient (fixed)
MU_RANGE = (0.295, 0.305)               # training range M' of the kinetic friction coefficient
MU_SHOW = (0.295, 0.30, 0.305)          # trajectories shown in the figure
N_MU = int(os.environ.get("PIN_SUR_NMU", 11))   # training values of mu_k in the time marching (equally spaced)
TEST_MU = np.round(np.linspace(0.293, 0.307, 57), 5)   # test values, every 0.00025 (slight extrapolation)
HOOK = "ramp"                           # "ramp": commanded hook motion; "recorded": the simulated pull
PULL_SPEED = 0.02                       # m/s, commanded speed of the hook
T_SUR = 1.33                            # s, horizon of the surrogate (the pin leaves the fit by 1.32 s on M')
GUARDS = pm.TRUE_GUARDS                 # the jump structure S K S K S K S K R (Section 5.2.1)
ARCH = dict(width=64, depth=3, len_width=8, len_depth=1, n_colloc=cf.N_COLLOC)
# The networks r_j of the interval lengths are kept small (one hidden layer of 8 neurons): tau_j(mu) is a
# smooth, nearly linear function, and a larger network (two layers of 16) oscillated by 1 ms between the
# training values of the last breakaway, which kept the defect there above the tolerance.
MARCH = dict(n_adam=3000, n_lbfgs=3000)  # per flow interval of the time marching
U_SHRINK = 0.9                          # march: shorten an interval if its guard vanishes before this u
N_JOINT = 10000                         # L-BFGS iterations of the last stage (time in units of T2)
N_MU_JOINT = 21                         # training values of mu_k in the last stage (every 0.0005)
SEED = 0
OUT = cf.RESULTS
TAG = os.environ.get("PIN_SUR_TAG", "pin_surrogate")   # name of the outputs (another name: a variant run)


def log(msg, tag=TAG):
    p = os.path.join(OUT, "logs", tag + ".log")
    os.makedirs(os.path.dirname(p), exist_ok=True)
    line = time.strftime("%H:%M:%S ") + msg
    print(line, flush=True)
    with open(p, "a") as fh:
        fh.write(line + "\n")


# =============================================================================
# The surrogate
# =============================================================================
class PinSurrogate(torch.nn.Module):
    """Parametric HT-PINN for a family with a known time component (HybridFamily.time_index): the
    solutions of H_mu for mu = mu_base with component `mu_index` in [mu_range], with the jump
    structure `guard_seq` (module docstring)."""

    def __init__(self, family, guard_seq, mu_base, mu_index, mu_range, width=64, depth=3, len_width=16,
                 len_depth=2, n_colloc=64, n_mu=11, weights=None, seed=0):
        super().__init__()
        self.family = family
        self.guard_seq = tuple(guard_seq)
        self.J = len(self.guard_seq)
        self.modes = family.mode_sequence(self.guard_seq)
        self.T = float(family.T)
        self.k = int(family.time_index)
        self.mu_lo, self.mu_hi = float(mu_range[0]), float(mu_range[1])
        self.mu_index = int(mu_index)
        scale = np.delete(np.asarray(family.state_scale, dtype=float), self.k)
        self.net = hp.BatchedMLP(self.J + 1, family.n_state - 1, width, depth, "tanh", out_scale=scale, seed=seed,
                                 n_in=2)
        self.len_net = hp.BatchedMLP(self.J, 1, len_width, len_depth, "tanh", seed=seed + 7)
        with torch.no_grad():
            self.len_net.W[-1].zero_()                 # interval lengths constant in mu at the start
        self.register_buffer("mu_base", torch.as_tensor(np.asarray(mu_base, dtype=float)))
        self.register_buffer("xi0", torch.as_tensor(family.xi0, dtype=torch.float64))
        self.register_buffer("s_colloc", (torch.arange(n_colloc, dtype=torch.float64) + 0.5) / n_colloc)
        self.register_buffer("mu_grid", torch.linspace(self.mu_lo, self.mu_hi, n_mu))
        self.weights = dict(hp.DEFAULT_WEIGHTS)
        self.weights["data"] = 0.0
        if weights:
            self.weights.update(weights)
        self.n_active = None            # march step: number of active flow intervals (None: all)
        self.guard_last = True          # march step: include the guard term at the end of the last active interval
        self._hooks = []

    # ---------------------------------------------------------------- parameters
    def nu(self, mu):
        return 2.0 * (mu - self.mu_lo) / (self.mu_hi - self.mu_lo) - 1.0

    def mu_full(self, mu):
        """(N_mu, n_par): the parameter vector of the family for each value of the varying component."""
        full = self.mu_base.repeat(len(mu), 1)
        return torch.cat([full[:, :self.mu_index], mu.reshape(-1, 1), full[:, self.mu_index + 1:]], 1)

    def deltas(self, mu):
        """(N_mu, J+1) lengths of the flow intervals: interval j < J takes the fraction sigmoid(r_j(nu))
        of what is left of [0, T] after the intervals before it; the last interval takes the rest."""
        Nm = len(mu)
        if self.J == 0:
            return torch.full((Nm, 1), self.T)
        s = (0.5 * (self.nu(mu) + 1.0)).expand(self.J, Nm)
        raw, _ = self.len_net(s)                                   # (J, N_mu, 1)
        frac = torch.sigmoid(raw[..., 0])
        left = torch.full((Nm,), self.T)
        out = []
        for j in range(self.J):
            d = left * frac[j]
            out.append(d)
            left = left - d
        out.append(left)
        return torch.stack(out, 1)

    def taus(self, mu):
        d = self.deltas(mu)
        return torch.cat([torch.zeros(d.shape[0], 1), torch.cumsum(d, 1)], 1)

    def set_length(self, j, values, n_iter=300):
        """Set the length of interval j (model units) at the training values of mu to `values` (a scalar
        or one value per training value): the small network r_j is fitted to the required fractions of
        what is left of [0, T] (a constant if all fractions are equal)."""
        mu = self.mu_grid
        with torch.no_grad():
            left = self.T - self.taus(mu)[:, j]
            frac = (torch.as_tensor(np.broadcast_to(np.asarray(values, dtype=float), (len(mu),)).copy()) / left)
            target = torch.logit(frac.clamp(1e-4, 1 - 1e-4))
            self.len_net.W[-1][j].zero_()
            self.len_net.b[-1][j].fill_(float(target.mean()))
        if float(target.max() - target.min()) < 1e-9:
            return
        prm = list(self.len_net.W) + list(self.len_net.b)
        flags = [q.requires_grad for q in prm]
        for q in prm:
            q.requires_grad_(True)
        mask = torch.zeros(self.J, 1, 1)
        mask[j] = 1.0
        hooks = [q.register_hook(lambda g, m=mask: g * m) for q in prm]
        opt = torch.optim.LBFGS(prm, lr=1.0, max_iter=n_iter, history_size=50, tolerance_grad=1e-14,
                                tolerance_change=1e-16, line_search_fn="strong_wolfe")
        s_in = (0.5 * (self.nu(mu) + 1.0)).expand(self.J, len(mu))

        def closure():
            opt.zero_grad()
            raw, _ = self.len_net(s_in)
            loss = ((raw[j, :, 0] - target) ** 2).mean()
            loss.backward()
            return loss

        opt.step(closure)
        for h in hooks:
            h.remove()
        for q, f in zip(prm, flags):
            q.requires_grad_(f)

    # ------------------------------------------------------------ evaluation
    def _forward(self, s, extra, idx):
        """The networks `idx` (hpinn.BatchedMLP.forward restricted to these networks): s (p, M) normalized
        times, extra (p, M, 1) the scaled parameter.  Returns y and dy/ds, (p, M, n-1)."""
        net = self.net
        x = torch.cat([(2.0 * s - 1.0).unsqueeze(-1), extra], -1)
        dx = torch.cat([torch.full_like(s, 2.0).unsqueeze(-1), torch.zeros_like(extra)], -1)
        z, dz = x, dx
        L = len(net.W)
        for k in range(L - 1):
            W = net.W[k][idx]
            a = torch.baddbmm(net.b[k][idx], z, W)
            da = torch.bmm(dz, W)
            z = net.act(a)
            dz = net.dact(a, z) * da
        W = net.W[-1][idx]
        return torch.baddbmm(net.b[-1][idx], z, W) * net.out_scale, torch.bmm(dz, W) * net.out_scale

    def _eval(self, S, mu, idx=None):
        """S: (p, N_mu, N) normalized times of the flow intervals `idx` (default: all, p = J + 1);
        mu: (N_mu,).  Returns xi and d xi / dt, (p, N_mu, N, n), with the time inserted as component k."""
        idx = list(range(self.J + 1)) if idx is None else list(idx)
        P, Nm, N = S.shape
        extra = self.nu(mu).view(1, Nm, 1, 1).expand(P, Nm, N, 1).reshape(P, Nm * N, 1)
        y, dy = self._forward(S.reshape(P, Nm * N), extra, idx)
        y, dy = y.reshape(P, Nm, N, -1), dy.reshape(P, Nm, N, -1)
        d = self.deltas(mu).T[idx].reshape(P, Nm, 1)
        t = self.taus(mu)[:, :-1].T[idx].reshape(P, Nm, 1) + S * d
        dt = dy / d.unsqueeze(-1)
        k = self.k
        xi = torch.cat([y[..., :k], t.unsqueeze(-1), y[..., k:]], -1)
        xidot = torch.cat([dt[..., :k], torch.ones_like(t).unsqueeze(-1), dt[..., k:]], -1)
        return xi, xidot

    def loss_terms(self, mu=None):
        """The physics terms of (13), averaged over the training values of the parameter.  In march
        step a (n_active = a) only the terms of flow interval a-1: its flow term, the jump term at its
        start (the initial term for a = 1) and, with guard_last, the guard term at its end."""
        fam = self.family
        mu = self.mu_grid if mu is None else mu
        P, Nm = self.J + 1, len(mu)
        muf = self.mu_full(mu)
        if self.n_active is not None:
            a = self.n_active
            idx = [a - 1] if a == 1 else [a - 2, a - 1]
            S = self.s_colloc.view(1, 1, -1).expand(1, Nm, -1)
            xi, xidot = self._eval(S, mu, [a - 1])
            e = xidot[0] - fam.f(self.modes[a - 1], xi[0], muf.unsqueeze(1))
            out = {"flow": (e ** 2).sum(-1).mean()}
            Se = torch.tensor([0.0, 1.0]).view(1, 1, 2).expand(len(idx), Nm, 2)
            xe, _ = self._eval(Se, mu, idx)
            x0, x1 = xe[-1, :, 0], xe[-1, :, 1]                        # start and end of interval a-1
            zero = torch.zeros(())
            if a == 1:
                out["init"], out["jump"] = ((x0 - self.xi0) ** 2).sum(-1).mean(), zero
            else:
                i, m = self.guard_seq[a - 2], self.modes[a - 2]
                out["init"] = zero
                out["jump"] = ((x0 - fam.reset(m, i, xe[0, :, 1], muf)) ** 2).sum(-1).mean()
            out["guard"] = zero
            if a <= self.J and self.guard_last:
                out["guard"] = (fam.gamma(self.modes[a - 1], self.guard_seq[a - 1], x1, muf) ** 2).mean()
            return out
        S = self.s_colloc.view(1, 1, -1).expand(P, Nm, -1)
        xi, xidot = self._eval(S, mu)
        flow = torch.zeros(())
        for j in range(P):
            e = xidot[j] - fam.f(self.modes[j], xi[j], muf.unsqueeze(1))
            flow = flow + (e ** 2).sum(-1).mean()
        out = {"flow": flow / P}
        Se = torch.tensor([0.0, 1.0]).view(1, 1, 2).expand(P, Nm, 2)
        xe, _ = self._eval(Se, mu)
        x0, x1 = xe[:, :, 0], xe[:, :, 1]                              # (P, N_mu, n)
        out["init"] = ((x0[0] - self.xi0) ** 2).sum(-1).mean()
        lj, lg = torch.zeros(()), torch.zeros(())
        for j in range(1, self.J + 1):
            i, m = self.guard_seq[j - 1], self.modes[j - 1]
            lj = lj + ((x0[j] - fam.reset(m, i, x1[j - 1], muf)) ** 2).sum(-1).mean()
            lg = lg + (fam.gamma(m, i, x1[j - 1], muf) ** 2).mean()
        out["jump"], out["guard"] = lj, lg
        return out

    def loss(self):
        terms = self.loss_terms()
        total = sum(self.weights[k] * v for k, v in terms.items() if self.weights.get(k, 0.0) > 0)
        return total, terms

    # used by hpinn.train for its history
    def mu_value(self):
        return np.array([0.5 * (self.mu_lo + self.mu_hi)])

    def tau_value(self):
        with torch.no_grad():
            return self.taus(torch.tensor([0.5 * (self.mu_lo + self.mu_hi)]))[0, 1:self.J + 1].numpy()

    # ------------------------------------------------------------ time marching
    def start_step(self, a, guess=None):
        """March step a (1..J+1): only network a-1 and (for a <= J) the length of interval a-1 get
        gradients.  guess: initial length of interval a-1 (model units), a scalar or one value per
        training value of mu."""
        self.end_march()
        self.train_lengths(True)
        if a <= self.J and guess is not None:
            self.set_length(a - 1, guess)
        self.n_active = a
        mask = torch.zeros(self.J + 1, 1, 1)
        mask[a - 1] = 1.0
        for prm in list(self.net.W) + list(self.net.b):
            self._hooks.append(prm.register_hook(lambda g, m=mask: g * m))
        lmask = torch.zeros(self.J, 1, 1)
        if a <= self.J:
            lmask[a - 1] = 1.0
        for prm in list(self.len_net.W) + list(self.len_net.b):
            self._hooks.append(prm.register_hook(lambda g, m=lmask: g * m))

    def end_march(self):
        self.n_active, self.guard_last = None, True
        for h in self._hooks:
            h.remove()
        self._hooks = []

    def train_lengths(self, flag):
        for prm in list(self.len_net.W) + list(self.len_net.b):
            prm.requires_grad_(flag)

    def first_guard_zero(self, a, n=4001, u_min=0.02):
        """For every training value of mu, the first normalized time u in (u_min, 1] at which the
        triggering guard of jump a vanishes along network a-1 (nan if it does not vanish)."""
        fam, m, i = self.family, self.modes[a - 1], self.guard_seq[a - 1]
        with torch.no_grad():
            mu = self.mu_grid
            u = torch.linspace(0.0, 1.0, n)
            xi, _ = self._eval(u.view(1, 1, -1).expand(1, len(mu), -1), mu, [a - 1])
            g = fam.gamma(m, i, xi[0], self.mu_full(mu).unsqueeze(1)).numpy()           # (N_mu, n)
        u = u.numpy()
        out = np.full(len(g), np.nan)
        for q, row in enumerate(g):
            k = np.nonzero((u[1:] > u_min) & (row[:-1] > 0) & (row[1:] <= 0))[0]
            if len(k):
                k = int(k[0])
                out[q] = u[k] + (u[k + 1] - u[k]) * row[k] / (row[k] - row[k + 1])
        return out

    def frozen(self, mu):
        return _Frozen(self, float(mu))


class _Frozen:
    """The surrogate at one parameter value: a candidate with predict, defect and jump times."""

    def __init__(self, model, mu):
        self.m, self.mu_s = model, mu
        self.J, self.modes, self.guard_seq, self.family = model.J, model.modes, model.guard_seq, model.family
        self.mu_t = torch.tensor([mu])

    def taus(self):
        with torch.no_grad():
            return self.m.taus(self.mu_t)[0]

    def tau_value(self):
        return self.taus().numpy()[1:self.J + 1]

    def predict(self, t):
        """xi_hat(t, j_t) with j_t the number of jump times <= t (numpy in/out, model units of time)."""
        t = np.asarray(t, dtype=float)
        taus = self.taus()
        tt = torch.as_tensor(t)
        j = torch.clamp(torch.searchsorted(taus[1:self.J + 1].contiguous(), tt, right=True), 0, self.J)
        s = (tt - taus[j]) / (taus[j + 1] - taus[j])
        S = torch.zeros(self.J + 1, 1, len(t))
        S[j, 0, torch.arange(len(t))] = s
        with torch.no_grad():
            xi, _ = self.m._eval(S, self.mu_t)
        return xi[j, 0, torch.arange(len(t))].numpy(), j.numpy()

    def defect(self, n_fine=4001):
        """The defect components (16) and the defect (17) at this parameter value."""
        fam = self.family
        with torch.no_grad():
            muf = self.m.mu_full(self.mu_t)[0]
            P = self.J + 1
            sf = torch.linspace(0.0, 1.0, n_fine)
            xi, xidot = self.m._eval(sf.view(1, 1, -1).expand(P, 1, -1), self.mu_t)
            xi, xidot = xi[:, 0], xidot[:, 0]                                # (P, n_fine, n)
            d = self.m.deltas(self.mu_t)[0]
            w = torch.full((n_fine,), 1.0 / (n_fine - 1))
            w[0] = w[-1] = 0.5 / (n_fine - 1)
            d_flow, d_C = 0.0, 0.0
            for j in range(P):
                e = (xidot[j] - fam.f(self.modes[j], xi[j], muf)).norm(dim=-1)
                d_flow += float(d[j] * (e * w).sum())
                for i in fam.guards.get(self.modes[j], ()):
                    d_C = max(d_C, float(torch.relu(-fam.gamma(self.modes[j], i, xi[j], muf)).max()))
            d_init = float((xi[0, 0] - self.m.xi0).norm())
            d_jump = d_guard = d_D = 0.0
            for j in range(1, self.J + 1):
                i, m = self.guard_seq[j - 1], self.modes[j - 1]
                xm, xp = xi[j - 1, -1], xi[j, 0]
                d_jump = max(d_jump, float((xp - fam.reset(m, i, xm, muf)).norm()))
                d_guard = max(d_guard, float(fam.gamma(m, i, xm, muf).abs()))
                d_D = max(d_D, float(torch.relu(fam.gamma_dot(m, i, xm, muf))))
        out = dict(init=d_init, flow=d_flow, jump=d_jump, guard=d_guard, C=d_C, D=d_D)
        out["delta"] = max(out.values())
        return out


# =============================================================================
# Training
# =============================================================================
def horizon():
    return T_SUR if HOOK == "ramp" else pm.T_WINDOW


def time_grid():
    """The 4 kHz grid of the simulated pull on [0, T]."""
    t = pm.measurements(0)["truth"]["t"]
    return np.asarray(t[t <= horizon() + 1e-9])


def hook_input():
    """The hook height of the surrogate: the commanded ramp (a spline through its samples, as for the
    recorded signal), or None for the recorded hook height."""
    if HOOK != "ramp":
        return None
    t = pm.measurements(0)["truth"]["t"]
    return pm.HookInput(t, PULL_SPEED * t, slope0=PULL_SPEED)


def reference(mu_k, t=None):
    """Event-driven solution of the model at (mu_s, mu_k) with the hook height of the surrogate."""
    t = time_grid() if t is None else np.asarray(t)
    hook = hook_input()
    if hook is None:
        return pm.reference_solution((MU_S, float(mu_k)), t, fam=pm.PinExtraction())
    lift = pm.PinLift(T=horizon(), hook=hook)
    ref_fam = pm.PinExtraction(T=horizon(), hook=hook)
    return pm.reference_solution((MU_S, float(mu_k)), t, fam=ref_fam, T=horizon(),
                                 delta0=float(hook.numpy(0.0)) - lift.x0)


def build(t_unit, n_mu=N_MU, seed=SEED, mu_range=MU_RANGE, arch=None):
    fam = pm.PinLift(t_unit=t_unit, T=horizon(), hook=hook_input())
    arch = dict(ARCH if arch is None else arch)
    model = PinSurrogate(fam, GUARDS, mu_base=pm.MU_TRUE, mu_index=1, mu_range=mu_range, n_mu=n_mu,
                         weights=cf.weights(data=False), seed=seed, **arch)
    return fam, model


def march(model, fam, n_adam, n_lbfgs, stick_unit=T2):
    """Time marching over the flow intervals, for all training values of mu at once.  For interval j:
    (i)   an initial value problem: the interval gets a guessed length -- pi / omega for a slip (the
          half period of the pin on its spring), and for another interval all of the remaining time
          except pi / omega for every later slip -- and network j is trained on the flow equation from
          the reset of the end state of network j-1 (Adam, then L-BFGS);
    (ii)  where the triggering guard vanishes along this network before the end of the interval, the
          interval is cut at the first such time, for each training value of mu, and (i) is repeated;
    (iii) the guard term is added, and the interval length is trained together with the network (L-BFGS).
    `model` (with its family `fam`) has the time in units of T1 = 10 ms, which balances the loss within
    a slip.  A stick is trained with the time in units of `stick_unit` (0.1 s): the flow residual of a
    stuck pin that creeps is proportional to the unit of time, and with 10 ms a creep of 10 um over a
    stick of 0.5 s costs a loss of only 1e-6, while it shifts the breakaway by 0.5 ms.
    Returns the number of loss evaluations."""
    n_evals = 0
    kw = dict(lr=cf.TRAIN["lr"], lr_final=cf.TRAIN["lr_final"], n_lbfgs_fixed=0)
    fam_s, model_s = build(stick_unit, n_mu=len(model.mu_grid))
    for a in range(1, model.J + 2):
        t0 = time.perf_counter()
        last = a == model.J + 1
        stick = model.modes[a - 1] == "S"
        mdl, fm = (model_s, fam_s) if stick else (model, fam)
        if stick:
            copy_state(model, model_s)
        half = np.pi / np.sqrt(fm.k / fm.m) / fm.t_unit
        guess, u = None, None
        if not last:
            with torch.no_grad():
                left = (mdl.T - mdl.taus(mdl.mu_grid)[:, a - 1]).numpy()
            if mdl.modes[a - 1] == "K":
                guess = np.minimum(half, 0.5 * left)
            else:
                n_k = sum(m == "K" for m in mdl.modes[a:])
                guess = np.maximum(left - n_k * half, 0.5 * left) * 0.98
        mdl.start_step(a, guess)
        mdl.guard_last = False
        mdl.train_lengths(False)
        h = hp.train(mdl, n_adam=n_adam, n_lbfgs=n_lbfgs, **kw)
        n_evals += h["n_evals"]
        if not last:
            u = mdl.first_guard_zero(a)
            cut = np.isfinite(u) & (u < U_SHRINK)
            if cut.any():
                mdl.start_step(a, np.where(cut, u * guess, guess))
                mdl.guard_last = False
                mdl.train_lengths(False)
                h = hp.train(mdl, n_adam=n_adam // 3, n_lbfgs=n_lbfgs, **kw)
                n_evals += h["n_evals"]
            mdl.guard_last = True
            mdl.train_lengths(True)
            h = hp.train(mdl, n_adam=0, n_lbfgs=n_lbfgs, **kw)
            n_evals += h["n_evals"]
        mdl.train_lengths(True)
        mdl.end_march()
        if stick:
            copy_state(model_s, model)
        with torch.no_grad():
            tm = model.taus(torch.tensor([model.mu_lo, 0.5 * (model.mu_lo + model.mu_hi), model.mu_hi]))
        log(f"march {a}/{model.J + 1} ({model.modes[a - 1]}): guard vanishes inside the guess for "
            f"{0 if u is None else int(np.isfinite(u).sum())} values, loss {h['total'][-1]:.3e}; tau_{min(a, model.J)} "
            f"at mu_k = lo, mid, hi: {np.round(tm[:, min(a, model.J)].numpy() * fam.t_unit, 5)} "
            f"[{time.perf_counter() - t0:.0f} s]")
    return n_evals


def copy_state(src, dst):
    """Copy the networks; the training values of mu (buffer mu_grid) are kept."""
    dst.load_state_dict({k: v for k, v in src.state_dict().items() if k != "mu_grid"}, strict=False)


def ckpt(name, tag=TAG):
    d = os.path.join(OUT, tag + "_ckpt")
    os.makedirs(d, exist_ok=True)
    return os.path.join(d, name + ".pt")


# =============================================================================
# Evaluation
# =============================================================================
def evaluate(model, fam, mus, with_reference=True):
    """Defect of the surrogate at each mu_k and, with the event-driven solution of the model at the same
    parameter, the errors of the jump times and of the trajectory."""
    rows = []
    t = time_grid()
    for mu in mus:
        fr = model.frozen(mu)
        d = fr.defect()
        taus = fr.tau_value() * fam.t_unit
        row = dict(mu_k=float(mu), defect=d, tau=taus.tolist(), in_range=bool(MU_RANGE[0] - 1e-9 <= mu <= MU_RANGE[1] + 1e-9))
        if with_reference:
            ref = reference(mu, t)
            row.update(ref_modes="".join(ref["modes"]), ref_tau=np.asarray(ref["taus"]).tolist(),
                       match=tuple(ref["guards"]) == tuple(model.guard_seq))
            xi, j = fr.predict(np.asarray(t) / fam.t_unit)
            y, v, _ = fam.si_state(xi)
            row.update(rel_L2_y=pm.rel_l2(y, ref["delta"]), rel_L2_v=pm.rel_l2(v, ref["v"]))
            if row["match"]:
                dtau = taus - np.asarray(ref["taus"])
                row.update(tau_err=float(np.abs(dtau).max()), tau_err_j=dtau.tolist())
        rows.append(row)
    return rows


def curves(model, fam, mus):
    t = time_grid()
    out = dict(t=np.asarray(t), mu=np.asarray(mus, dtype=float))
    for k, mu in enumerate(mus):
        fr = model.frozen(mu)
        xi, j = fr.predict(np.asarray(t) / fam.t_unit)
        y, v, _ = fam.si_state(xi)
        ref = reference(mu, t)
        out.update({f"y{k}": y, f"v{k}": v, f"x{k}": fam.lift(xi), f"j{k}": j, f"ref_y{k}": ref["delta"],
                    f"ref_v{k}": ref["v"], f"ref_x{k}": ref["x"], f"tau{k}": fr.tau_value() * fam.t_unit,
                    f"ref_tau{k}": np.asarray(ref["taus"])})
    return out


def summarize(rows):
    sel = [r for r in rows if r["in_range"]]
    out = dict(n=len(sel), delta_min=min(r["defect"]["delta"] for r in sel), delta_max=max(r["defect"]["delta"] for r in sel),
               n_below_tol=int(sum(r["defect"]["delta"] <= cf.DELTA_TOL for r in sel)))
    if all("tau_err" in r for r in sel):
        te = np.array([r["tau_err"] for r in sel])
        out.update(tau_err_max=float(te.max()), tau_err_median=float(np.median(te)),
                   rel_L2_y_max=max(r["rel_L2_y"] for r in sel), rel_L2_v_max=max(r["rel_L2_v"] for r in sel),
                   rel_L2_y_median=float(np.median([r["rel_L2_y"] for r in sel])),
                   rel_L2_v_median=float(np.median([r["rel_L2_v"] for r in sel])))
    return out


def report(tag=TAG, name="final", info=None):
    st = torch.load(ckpt(name, tag), weights_only=False)
    fam, model = build(T2, n_mu=len(st["state"]["mu_grid"]))
    model.load_state_dict(st["state"])
    info = st.get("info", {}) if info is None else info
    t0 = time.perf_counter()
    rows = evaluate(model, fam, TEST_MU)
    t_eval = time.perf_counter() - t0
    t0 = time.perf_counter()
    tq = np.linspace(0.0, fam.T, 2001)
    for mu in TEST_MU:
        fr = model.frozen(mu)
        fr.tau_value()
        fr.predict(tq)
    query = (time.perf_counter() - t0) / len(TEST_MU)
    np.savez(os.path.join(OUT, tag + "_curves.npz"), **curves(model, fam, MU_SHOW))
    res = dict(settings=dict(mu_s=MU_S, mu_range=list(MU_RANGE), n_mu=N_MU, test_mu=TEST_MU.tolist(), guards=list(GUARDS),
                             arch=ARCH, march=MARCH, n_joint=N_JOINT, n_mu_joint=int(len(model.mu_grid)), T1=T1, T2=T2,
                             seed=SEED, hook=HOOK,
                             pull_speed=PULL_SPEED, T=horizon(),
                             weights=cf.weights(data=False), delta_tol=cf.DELTA_TOL,
                             n_params=int(sum(p.numel() for p in model.parameters()))),
               environment=hp.environment(), training=info, test=rows, summary=summarize(rows),
               query_seconds=query, eval_seconds=t_eval)
    hp.save_json(res, os.path.join(OUT, tag + ".json"))
    s = res["summary"]
    log(f"report ({name}): on the training range delta {s['delta_min']:.2e} to {s['delta_max']:.2e} "
        f"({s['n_below_tol']}/{s['n']} below the tolerance), tau_err max {s.get('tau_err_max')}, median "
        f"{s.get('tau_err_median')}, rel L2 y max {s.get('rel_L2_y_max')}, v max {s.get('rel_L2_v_max')}; query {query * 1e3:.0f} ms", tag)
    return res


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--report", action="store_true")
    ap.add_argument("--name", default="final", help="checkpoint evaluated by --report")
    ap.add_argument("--n-joint", type=int, default=N_JOINT)
    ap.add_argument("--from-march", action="store_true", help="continue from the checkpoint of the march")
    ap.add_argument("--n-mu-joint", type=int, default=N_MU_JOINT, help="training values of mu_k in the last stage")
    ap.add_argument("--free-lengths", action="store_true",
                    help="train the interval lengths too in the last stage (default: jump times fixed)")
    args = ap.parse_args()
    torch.set_num_threads(1)
    if args.report:
        report(name=args.name)
        return
    t_start = time.perf_counter()
    info = {}
    fam1, m1 = build(T1)
    if args.from_march and os.path.exists(ckpt("march")):
        st = torch.load(ckpt("march"), weights_only=False)
        m1.load_state_dict(st["state"])
        info = st["info"]
        log("loaded the checkpoint of the march")
    else:
        log(f"exp_pin_surrogate: mu_k in {MU_RANGE}, {N_MU} training values, {sum(p.numel() for p in m1.parameters())} "
            f"parameters; march {MARCH}, joint {args.n_joint}")
        n = march(m1, fam1, **MARCH)
        info = dict(march_evals=n, march_seconds=time.perf_counter() - t_start)
        torch.save(dict(state=m1.state_dict(), info=info), ckpt("march"))
        rows = evaluate(m1, fam1, [MU_RANGE[0], 0.5 * sum(MU_RANGE), MU_RANGE[1]])
        info["after_march"] = rows
        for r in rows:
            log(f"after the march, mu_k = {r['mu_k']}: delta {r['defect']['delta']:.3e} (flow {r['defect']['flow']:.1e}, "
                f"jump {r['defect']['jump']:.1e}, guard {r['defect']['guard']:.1e}, C {r['defect']['C']:.1e}), tau_err "
                f"{r.get('tau_err')}, rel L2 y {r['rel_L2_y']:.2e} v {r['rel_L2_v']:.2e}")
        torch.save(dict(state=m1.state_dict(), info=info), ckpt("march"))
    fam2, m2 = build(T2, n_mu=args.n_mu_joint)
    copy_state(m1, m2)
    info["n_mu_joint"] = args.n_mu_joint
    if args.n_joint > 0:
        t0 = time.perf_counter()
        m2.train_lengths(args.free_lengths)
        h = hp.train(m2, n_adam=0, n_lbfgs=args.n_joint, n_lbfgs_fixed=0)
        m2.train_lengths(True)
        info.update(joint_evals=h["n_evals"], joint_seconds=time.perf_counter() - t0, loss=h["total"][-1],
                    terms=h["terms"][-1])
        log(f"joint training: {h['n_evals']} evaluations, loss {h['total'][0]:.3e} -> {h['total'][-1]:.3e} "
            f"[{time.perf_counter() - t0:.0f} s]")
    info["seconds"] = time.perf_counter() - t_start
    torch.save(dict(state=m2.state_dict(), info=info), ckpt("final"))
    report(name="final", info=info)


if __name__ == "__main__":
    main()
