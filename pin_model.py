"""pin_model.py -- the robotic-disassembly example: the press-fitted pin of pin_sim.py as a
family of hybrid systems H_mu (Section 2), with its data, its measured input, an
event-driven reference solution and the error measures of the experiment.

The pull (pin_sim.py, MuJoCo 3.14)
----------------------------------
A gantry robot pulls a press-fitted steel pin out of its housing through a series-elastic
puller: a hook joined to the pin by a spring (k = 2000 N/m, c = 2 N s/m) whose deflection
delta the puller measures.  Pin mass m = 0.05 kg, fit length L = 19.5 mm, normal force of
the fit N = 40 N, mu_s = 0.45, mu_k = 0.30, g = 9.81 m/s^2.  The hook is raised at 20 mm/s
by a position servo, so the hook height U(t) read from the robot's encoder is not a ramp:
the loaded axis lags, and it springs back when the pin slips.  The pin sticks, slips,
sticks, ..., and leaves the fit on its fourth slip (modes S K S K S K S K R).
pin/pin_pull.npz holds every physics step (4 kHz) of the pull, all signals at one state.

The hybrid model
----------------
Physical variables xi = (delta, v, t): spring deflection delta = U(t) - x (x the lift of the
pin), pin velocity v, and the time t.  U(t) is a known (measured) function of time, so t is
appended to xi with t' = 1 (the system is then autonomous as in Section 2); HybridPINN
inserts it exactly instead of learning it (HybridFamily.time_index = 2).  Spring force
F = k delta + c (U'(t) - v).

    every mode:   delta' = U'(t) - v,   t' = 1
    S (stick):    m v' = 0
    K (slip):     m v' = F - m g - mu_k N
    R (released): m v' = F - m g
    guards        S: breakaway  mu_s N + m g - F        -> K
                  K: arrest     v                       -> S
                  K: exit       L - (U(t) - delta)      -> R   (the pin has left the fit)
                  R: none
    resets identity; output y = delta; xi_0 = (delta(0), 0, 0), sigma_0 = S;
    mu = (mu_s, mu_k) in M = [0.2, 0.8] x [0.1, 0.6].

With the direction rule of Section 2 (a guard is active when gamma <= 0 and its rate along
the flow is <= 0) the arrest is active exactly when v <= 0 and v' <= 0, i.e. the pin has
stopped while the kinetic friction decelerates it; right after a breakaway, v = 0 but
v' > 0 (mu_s > mu_k), so the arrest is not active.

Scaled units
------------
PinExtraction works in scaled variables, so that the components of the defect (17) are
comparable and the tolerances of the paper (DELTA_TOL = 1e-2, LAMBDA_PHYS = 1e4) keep their
meaning, about 1% of the natural size of each quantity:

    delta_s = delta / ell    (ell = 10 mm),        v_s = v / v_ref   (v_ref = 1 m/s),
    t_s = t / t_unit         (t_unit = 1 s),       breakaway guard in units of F_ref = 10 N,
    exit guard in units of ell, arrest guard = v_s.

All four are constructor arguments.  The data y = delta must be passed as y / ell, the noise
level as noise / ell and the sample times as t / t_unit (PinExtraction.scaled_data); with
ell = 10 mm the noise of 25 um is 2.5e-3, above config.NOISE_FLOOR = 1e-3, so lambda_1 =
1 / (2.5e-3)^2, and the rms tolerance of the acceptance test is KAPPA * 2.5e-3 = 3.75e-3
(37.5 um), above config.RMS_FLOOR = 2e-3.

Measured input
--------------
HookInput is the C^2 cubic spline of U(t) through the 4 kHz encoder samples on [0, T]
(scipy CubicSpline), evaluated in numpy (reference solution) and in torch, where U, U' and
U'' are differentiable functions of t (piecewise cubic with stored coefficients; the piece
is found with searchsorted on the detached t, and its index is clamped to the window, so a
time slightly outside [0, T] is evaluated on the first or last piece).  A C^2 input keeps
the vector field (which contains U') and the guards and their rates (which contain U'')
Lipschitz, as Assumption 1 requires; a piecewise-linear U would make U' discontinuous.
End conditions: at t = 0 the slope is clamped to the recorded hook speed (the hook starts
the pull at rest, Ud(0) = -4.8e-7 m/s, |U''| ~ 2.5e-4 m/s^2 there); at t = T 'not-a-knot',
because the recorded speed Ud_n is the mean speed over the last physics step
(U_n = U_{n-1} + dt Ud_n, MuJoCo's semi-implicit Euler step), i.e. the speed at T - dt/2,
which is up to |U''| dt / 2 = 1.4 mm/s away from U'(T) when the axis springs back.

Usage
-----
    KMP_DUPLICATE_LIB_OK=TRUE python3 pin_model.py            # model checks -> results/pin_model.json
    KMP_DUPLICATE_LIB_OK=TRUE python3 pin_model.py --floor    # ... and the defect-floor fits (FLOOR_RUNS)
    (with --floor: 2 worker processes, about 6 minutes per fit on an Apple M2)

    import pin_model as pm
    meas = pm.measurements(seed=0)                 # 1 kHz deflection data + truth + events (SI)
    fam = pm.PinExtraction()                       # the family, scaled units
    t_s, y_s, noise_s = fam.scaled_data(meas)
    model = hpinn.HybridPINN(fam, pm.TRUE_GUARDS, t_s, y_s, **pm.model_kwargs(fam, seed=0))
    ref = pm.reference_solution((0.45, 0.30), fam=fam)
    pm.candidate_errors(model, fam, meas)          # event-time, trajectory and mu errors
"""
from __future__ import annotations

import os

os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")

import argparse
import functools
import json
import math
import time

import numpy as np
import torch
from scipy.integrate import solve_ivp
from scipy.interpolate import CubicSpline

import config as cf          # settings of the method (networks, weights, training); one torch thread
import hpinn as hp

CODE = os.path.dirname(os.path.abspath(__file__))
PULL = os.path.join(CODE, "pin", "pin_pull.npz")
SUMMARY = os.path.join(CODE, "results", "pin_model.json")

# ---------------------------------------------------------------------------
# The experiment (units: m, s, N)
# ---------------------------------------------------------------------------
T_WINDOW = 1.48                    # s, observation window [0, T]
EVERY = 4                          # 4 kHz physics steps -> 1 kHz measurements
NOISE = 25e-6                      # m, standard deviation of the measurement noise
MU_TRUE = (0.45, 0.30)             # (mu_s, mu_k) of the simulation
MU_BOX = ((0.2, 0.8), (0.1, 0.6))  # the known box M
TRUE_GUARDS = ("breakaway", "arrest") * 3 + ("breakaway", "exit")     # S K S K S K S K R
SCALES = dict(ell=0.01, v_ref=1.0, F_ref=10.0, t_unit=1.0)           # defaults of PinExtraction
MODE_CODE = {"S": 0, "K": 1, "R": 2}                                  # as pin_pull.npz 'state'


# =============================================================================
# Data
# =============================================================================
@functools.lru_cache(maxsize=None)
def _load(path):
    d = np.load(path)
    arrays = {k: np.array(d[k]) for k in ("t", "U", "Ud", "x", "v", "delta", "F", "state")}
    for a in arrays.values():
        a.setflags(write=False)
    events = tuple((float(te), str(name)) for te, name in json.loads(str(d["events"])))
    return arrays, json.dumps(json.loads(str(d["constants"]))), events


def load_pull(path=PULL):
    """The MuJoCo pull of pin_sim.py: (arrays, constants, events).

    arrays     t, U, Ud, x, v, delta, F (float64) and state (int: 0 stick, 1 slip, 2 free),
               one entry per physics step (4 kHz), read-only
    constants  dict: g, m, k, c, N, mu_s, mu_k, L, timestep, ... (see pin_sim.py)
    events     list of (time, name), name in breakaway / arrest / exit (the guard labels)
    """
    arrays, const, events = _load(os.path.abspath(path))
    return dict(arrays), json.loads(const), list(events)


def measurements(seed=0, noise=NOISE, T=T_WINDOW, every=EVERY, path=PULL):
    """The data of the experiment, in SI units.

    Returns a dict with
      t, y      the K = 1481 sampling times (every `every`-th physics step from t = 0, i.e.
                1 kHz on [0, T]) and the measured deflection y_k = delta(t_k) + zeta_k,
                zeta_k ~ N(0, noise^2) drawn with numpy.random.default_rng(seed); y has shape (K, 1)
      noise, seed, T
      truth     the noise-free MuJoCo signals on the 4 kHz grid in [0, T]: t, delta, v, x, F,
                state (0 S, 1 K, 2 R; the state of the physics step that ends at t), U, Ud
      events    the MuJoCo events in [0, T] as (time, guard label)
      constants the constants of the simulation
    """
    arrays, const, events = load_pull(path)
    w = arrays["t"] <= T + 1e-9
    truth = {k: np.array(arrays[k][w]) for k in ("t", "delta", "v", "x", "F", "state", "U", "Ud")}
    tk = truth["t"][::every].copy()
    rng = np.random.default_rng(seed)
    yk = truth["delta"][::every] + rng.normal(0.0, noise, len(tk))
    return dict(t=tk, y=yk.reshape(-1, 1), noise=float(noise), seed=seed, T=float(T), truth=truth,
                events=[e for e in events if e[0] <= T + 1e-9], constants=const)


# =============================================================================
# Measured input: the hook height U(t)
# =============================================================================
class HookInput:
    """The hook height U(t) as a C^2 cubic spline through the encoder samples (t_i, U_i).

    On [t_i, t_{i+1}]:  U = ((c0 s + c1) s + c2) s + c3,  s = t - t_i  (scipy's coefficients).
    numpy(t, nu) and torch(t, nu) return the derivative of order nu = 0, 1, 2 with the same
    coefficients; in torch the result is differentiable in t (the piece index is computed
    from the detached t and is locally constant).  The index is clamped to the window, so
    times outside [t_0, t_end] are evaluated on the first or the last piece.
    """

    def __init__(self, t, U, slope0=None):
        t = np.asarray(t, dtype=float)
        U = np.asarray(U, dtype=float)
        bc = ((1, float(slope0)), "not-a-knot") if slope0 is not None else "not-a-knot"
        self.spline = CubicSpline(t, U, bc_type=bc)
        self.bc = bc
        self.knots = t.copy()
        self.coef = np.array(self.spline.c)            # (4, n-1)
        self.knots_t = torch.as_tensor(self.knots)
        self.coef_t = torch.as_tensor(self.coef)
        self.n = len(t)

    @classmethod
    def from_pull(cls, arrays, T=T_WINDOW):
        """The spline of the recorded hook height on [0, T], clamped at t = 0 to the recorded
        hook speed and not-a-knot at t = T (see the module docstring)."""
        w = arrays["t"] <= T + 1e-9
        return cls(arrays["t"][w], arrays["U"][w], slope0=arrays["Ud"][0])

    @staticmethod
    def _poly(c, s, nu):
        if nu == 0:
            return ((c[0] * s + c[1]) * s + c[2]) * s + c[3]
        if nu == 1:
            return (3.0 * c[0] * s + 2.0 * c[1]) * s + c[2]
        if nu == 2:
            return 6.0 * c[0] * s + 2.0 * c[1]
        raise ValueError(f"derivative of order {nu} is not provided")

    def numpy(self, t, nu=0):
        t = np.asarray(t, dtype=float)
        i = np.clip(np.searchsorted(self.knots, t, side="right") - 1, 0, self.n - 2)
        return self._poly(self.coef[:, i], t - self.knots[i], nu)

    def torch(self, t, nu=0):
        i = torch.clamp(torch.searchsorted(self.knots_t, t.detach().contiguous(), right=True) - 1, 0, self.n - 2)
        return self._poly(self.coef_t[:, i], t - self.knots_t[i], nu)


# =============================================================================
# The family {H_mu} in scaled units
# =============================================================================
class PinExtraction(hp.HybridFamily):
    """The pin of pin_sim.py as a family of hybrid systems (module docstring), in the scaled
    variables xi = (delta_s, v_s, t_s) = (delta / ell, v / v_ref, t / t_unit).

    Vector field (d/dt_s):  delta_s' = t_unit (U'(t) - v_ref v_s) / ell,
                            v_s'     = t_unit a_sigma / (m v_ref),          t_s' = 1,
    with t = t_unit t_s, F = k ell delta_s + c (U'(t) - v_ref v_s), a_S = 0,
    a_K = F - m g - mu_k N, a_R = F - m g (a_sigma = m v' in newtons).
    Guards: breakaway (mu_s N + m g - F) / F_ref, arrest v_s, exit (L - (U(t) - ell delta_s)) / ell.
    Resets: identity.  Output h = delta_s.  gamma_dot is analytic (checked against the
    autograd default of HybridFamily in tests/test_pin_model.py).

    Arguments: T (s), the scales ell (m), v_ref (m/s), F_ref (N), t_unit (s), the box M,
    state_scale (typical sizes of delta_s, v_s for the network outputs; default from the
    physics at the centre of M: the deflection at breakaway (mu_s N + m g)/(k ell) and the
    speed amplitude of a slip (mu_s - mu_k) N / (sqrt(k m) v_ref)), the data file, and
    optionally a HookInput.  The SI versions of f and of the guards (field_si, guard_si)
    are written separately in numpy and drive reference_solution.
    """

    modes = ("S", "K", "R")
    guards = {"S": ("breakaway",), "K": ("arrest", "exit"), "R": ()}
    nu = {("S", "breakaway"): "K", ("K", "arrest"): "S", ("K", "exit"): "R"}
    n_state = 3
    mu_names = ("mu_s", "mu_k")
    time_index = 2

    def __init__(self, T=T_WINDOW, ell=SCALES["ell"], v_ref=SCALES["v_ref"], F_ref=SCALES["F_ref"],
                 t_unit=SCALES["t_unit"], mu_box=MU_BOX, state_scale=None, path=PULL, hook=None):
        arrays, const, events = load_pull(path)
        self.const = const
        self.m, self.k, self.c = float(const["m"]), float(const["k"]), float(const["c"])
        self.N, self.L, self.g = float(const["N"]), float(const["L"]), float(const["g"])
        self.ell, self.v_ref, self.F_ref, self.t_unit = float(ell), float(v_ref), float(F_ref), float(t_unit)
        self.T_si = float(T)
        self.T = self.T_si / self.t_unit
        self.hook = HookInput.from_pull(arrays, self.T_si) if hook is None else hook
        self.mu_box = tuple((float(lo), float(hi)) for lo, hi in mu_box)
        self.sigma0 = "S"
        self.delta0 = float(arrays["delta"][0])                       # m, from the simulation
        self.xi0 = np.array([self.delta0 / self.ell, 0.0, 0.0])
        if state_scale is None:
            ms, mk = (0.5 * (lo + hi) for lo, hi in self.mu_box)
            state_scale = ((ms * self.N + self.m * self.g) / (self.k * self.ell),
                           (ms - mk) * self.N / math.sqrt(self.k * self.m) / self.v_ref, 1.0)
        self.state_scale = np.asarray(state_scale, dtype=float)     # entry 2 (time) is not used
        self.events = [e for e in events if e[0] <= self.T_si + 1e-9]

    # ------------------------------------------------------------- scaled (torch)
    def _parts(self, xi):
        """t [s], U'(t) [m/s], v [m/s], F [N] from scaled states (..., 3)."""
        t = self.t_unit * xi[..., 2]
        U1 = self.hook.torch(t, 1)
        v = self.v_ref * xi[..., 1]
        F = self.k * self.ell * xi[..., 0] + self.c * (U1 - v)
        return t, U1, v, F

    def accel(self, mode, F, mu):
        """a_sigma = m v' [N] for the spring force F [N] (torch or numpy)."""
        if mode == "S":
            return 0.0 * F
        if mode == "K":
            return F - self.m * self.g - mu[..., 1] * self.N
        if mode == "R":
            return F - self.m * self.g
        raise ValueError(f"unknown mode {mode!r}")

    def f(self, mode, xi, mu):
        t, U1, v, F = self._parts(xi)
        a = self.accel(mode, F, mu)
        return torch.stack([self.t_unit * (U1 - v) / self.ell,
                            self.t_unit * a / (self.m * self.v_ref),
                            torch.ones_like(t)], -1)

    def gamma(self, mode, i, xi, mu):
        if i == "breakaway":
            t, U1, v, F = self._parts(xi)
            return (mu[..., 0] * self.N + self.m * self.g - F) / self.F_ref
        if i == "arrest":
            return xi[..., 1]
        if i == "exit":
            t = self.t_unit * xi[..., 2]
            return (self.L - (self.hook.torch(t, 0) - self.ell * xi[..., 0])) / self.ell
        raise ValueError(f"unknown guard {i!r}")

    def gamma_dot(self, mode, i, xi, mu):
        """Rate of guard i along the flow of `mode`, d gamma / d t_s (analytic):
        breakaway -t_unit (k (U' - v) + c (U'' - v')) / F_ref with v' = a_sigma / m (= 0 in S),
        arrest t_unit a_sigma / (m v_ref), exit -t_unit v / ell."""
        if i == "breakaway":
            t, U1, v, F = self._parts(xi)
            vdot = self.accel(mode, F, mu) / self.m
            return -self.t_unit * (self.k * (U1 - v) + self.c * (self.hook.torch(t, 2) - vdot)) / self.F_ref
        if i == "arrest":
            t, U1, v, F = self._parts(xi)
            return self.t_unit * self.accel(mode, F, mu) / (self.m * self.v_ref)
        if i == "exit":
            return -self.t_unit * self.v_ref * xi[..., 1] / self.ell
        raise ValueError(f"unknown guard {i!r}")

    def reset(self, mode, i, xi, mu):
        return xi

    def h(self, xi):
        return xi[..., :1]

    # --------------------------------------------------------- the model in SI (numpy)
    def field_si(self, mode, t, delta, v, mu):
        """(delta', v') in m/s and m/s^2 (numpy; mu = (mu_s, mu_k))."""
        mu = np.asarray(mu, dtype=float)
        U1 = self.hook.numpy(t, 1)
        F = self.k * delta + self.c * (U1 - v)
        return U1 - v, self.accel(mode, F, mu) / self.m

    def guard_si(self, mode, i, t, delta, v, mu):
        """Guard values in SI units: breakaway [N], arrest [m/s], exit [m] (numpy)."""
        mu = np.asarray(mu, dtype=float)
        if i == "breakaway":
            F = self.k * delta + self.c * (self.hook.numpy(t, 1) - v)
            return mu[0] * self.N + self.m * self.g - F
        if i == "arrest":
            return v + 0.0 * delta
        if i == "exit":
            return self.L - (self.hook.numpy(t, 0) - delta)
        raise ValueError(f"unknown guard {i!r}")

    # ------------------------------------------------------------- conversions
    def scaled_data(self, meas):
        """(t_k / t_unit, y_k / ell, noise / ell): the data of measurements() in scaled units."""
        return (np.asarray(meas["t"], dtype=float) / self.t_unit, np.asarray(meas["y"], dtype=float) / self.ell,
                float(meas["noise"]) / self.ell)

    def scaled_state(self, delta, v, t):
        """Scaled states (..., 3) from SI arrays (numpy)."""
        return np.stack(np.broadcast_arrays(np.asarray(delta, float) / self.ell, np.asarray(v, float) / self.v_ref,
                                            np.asarray(t, float) / self.t_unit), -1)

    def si_state(self, xi):
        """(delta [m], v [m/s], t [s]) from scaled states (..., 3) (numpy)."""
        xi = np.asarray(xi, dtype=float)
        return xi[..., 0] * self.ell, xi[..., 1] * self.v_ref, xi[..., 2] * self.t_unit

    def describe(self):
        return dict(ell=self.ell, v_ref=self.v_ref, F_ref=self.F_ref, t_unit=self.t_unit, T=self.T_si,
                    T_scaled=self.T, state_scale=self.state_scale.tolist(), xi0=self.xi0.tolist(),
                    delta0=self.delta0, mu_box=[list(b) for b in self.mu_box],
                    constants={k: self.const[k] for k in ("m", "k", "c", "N", "L", "g")},
                    hook=dict(knots=self.hook.n, bc=str(self.hook.bc)))


class PinLift(PinExtraction):
    """The family used in the paper: the pin with the mechanical state xi = (x, v, t), the lift
    and the velocity of the pin and the time (known, time_index = 2).

        S (stick):    x' = 0,   m v' = 0
        K (slip):     x' = v,   m v' = F - m g - mu_k N
        R (released): x' = v,   m v' = F - m g,          F = k (U(t) - x) + c (U'(t) - v)
        guards        S: breakaway  mu_s N + m g - F  -> K
                      K: arrest     v                 -> S,    exit  L - x  -> R
        resets        breakaway, arrest: (x, v, t) -> (x, 0, t)  (the pin is at rest);
                      exit: identity
        output        y = delta = U(t) - x  (the deflection that the puller measures)

    On a solution, v = 0 in S and at both events, so these resets and the identity agree there,
    and the solutions are those of PinExtraction with x = U - delta (reference_solution serves
    both).  The two families differ off solutions, which is what matters for training:
      * a stick network represents constants; the fast transients of U(t) (the start of the
        pull, the spring-back of the robot's axis after each arrest) stay in the known input,
        whereas with xi = (delta, v) every stick network had to reproduce them;
      * a velocity that a candidate leaves in a stick does not carry over into the next slip;
        with identity resets the slips 'borrowed' a starting velocity from the sticks (MuJoCo
        switches to kinetic friction only when the pin moves faster than 1 mm/s, 1.75 ms after
        the load reaches mu_s N) and the stick velocities drifted.
    Scaled variables x_s = x / ell, v_s = v / v_ref, t_s = t / t_unit; breakaway guard in units
    of F_ref, exit guard in units of ell, arrest guard = v_s.  Defaults: the natural units of
    the pin on its spring, ell = L (19.5 mm), v_ref = omega L (3.9 m/s) and F_ref = k L (39 N),
    with omega = sqrt(k / m) = 200 / s.  The unit of time sets the weight of the flow term in the
    loss (13); of the defect (17) it changes only delta_D, which is proportional to it (see
    exp_pin.py for the training stages).
    """

    def __init__(self, ell=None, v_ref=None, F_ref=None, t_unit=0.1, **kw):
        super().__init__(t_unit=t_unit, **kw)          # constants, hook spline, box, events
        omega = math.sqrt(self.k / self.m)
        self.ell = float(self.L if ell is None else ell)
        self.v_ref = float(omega * self.L if v_ref is None else v_ref)
        self.F_ref = float(self.k * self.L if F_ref is None else F_ref)
        arrays, _, _ = load_pull(kw.get("path", PULL))
        self.x0 = float(arrays["x"][0])                 # m, lift at the start of the pull (MuJoCo)
        self.xi0 = np.array([self.x0 / self.ell, 0.0, 0.0])
        ms, mk = (0.5 * (lo + hi) for lo, hi in self.mu_box)
        self.state_scale = np.array([self.L / self.ell,
                                     (ms - mk) * self.N / math.sqrt(self.k * self.m) / self.v_ref, 1.0])

    def _lift_parts(self, xi):
        """t [s], x [m], v [m/s], U' [m/s], F [N] from scaled states (..., 3)."""
        t = self.t_unit * xi[..., 2]
        U0, U1 = self.hook.torch(t, 0), self.hook.torch(t, 1)
        x, v = self.ell * xi[..., 0], self.v_ref * xi[..., 1]
        return t, x, v, U1, self.k * (U0 - x) + self.c * (U1 - v)

    def f(self, mode, xi, mu):
        t, x, v, U1, F = self._lift_parts(xi)
        one = torch.ones_like(t)
        if mode == "S":
            return torch.stack([0.0 * t, 0.0 * t, one], -1)
        a = self.accel(mode, F, mu)
        return torch.stack([self.t_unit * v / self.ell, self.t_unit * a / (self.m * self.v_ref), one], -1)

    def gamma(self, mode, i, xi, mu):
        if i == "breakaway":
            F = self._lift_parts(xi)[4]
            return (mu[..., 0] * self.N + self.m * self.g - F) / self.F_ref
        if i == "arrest":
            return xi[..., 1]
        if i == "exit":
            return (self.L - self.ell * xi[..., 0]) / self.ell
        raise ValueError(f"unknown guard {i!r}")

    def gamma_dot(self, mode, i, xi, mu):
        """Rate of guard i along the flow of `mode`, d gamma / d t_s (analytic; checked against
        the autograd default): breakaway -t_unit (k (U' - x') + c (U'' - v')) / F_ref, arrest
        t_unit a_sigma / (m v_ref), exit -t_unit x' / ell, with x' = 0 (S) or v and v' = a_sigma / m."""
        t, x, v, U1, F = self._lift_parts(xi)
        xdot = 0.0 * v if mode == "S" else v
        vdot = self.accel(mode, F, mu) / self.m
        if i == "breakaway":
            return -self.t_unit * (self.k * (U1 - xdot) + self.c * (self.hook.torch(t, 2) - vdot)) / self.F_ref
        if i == "arrest":
            return self.t_unit * vdot / self.v_ref
        if i == "exit":
            return -self.t_unit * xdot / self.ell
        raise ValueError(f"unknown guard {i!r}")

    def reset(self, mode, i, xi, mu):
        if i in ("breakaway", "arrest"):
            return torch.stack([xi[..., 0], 0.0 * xi[..., 1], xi[..., 2]], -1)
        return xi

    def h(self, xi):
        t = self.t_unit * xi[..., 2]
        return ((self.hook.torch(t, 0) - self.ell * xi[..., 0]) / self.ell).unsqueeze(-1)

    def si_state(self, xi):
        """(delta [m], v [m/s], t [s]) from scaled states (numpy), as PinExtraction.si_state."""
        xi = np.asarray(xi, dtype=float)
        t = xi[..., 2] * self.t_unit
        return self.hook.numpy(t, 0) - xi[..., 0] * self.ell, xi[..., 1] * self.v_ref, t

    def lift(self, xi):
        """x [m] from scaled states (numpy)."""
        return np.asarray(xi, dtype=float)[..., 0] * self.ell

    def describe(self):
        out = super().describe()
        out.update(state="(x, v, t)", x0=self.x0, ell=self.ell, v_ref=self.v_ref, F_ref=self.F_ref,
                   resets="breakaway, arrest: v+ = 0; exit: identity", output="U(t) - x")
        out.pop("delta0", None)
        return out


def model_kwargs(fam: PinExtraction, noise=NOISE, seed=0, **extra):
    """Keyword arguments of hpinn.HybridPINN with the settings of the paper (config.py) for
    data of noise level `noise` [m]: networks, collocation points, the weights of (13) with
    lambda_1 = 1/max(noise/ell, NOISE_FLOOR)^2.  `extra` overrides (e.g. mu_fixed, mu_init)."""
    kw = dict(width=cf.WIDTH, depth=cf.DEPTH, act=cf.ACT, n_colloc=cf.N_COLLOC,
              weights=cf.weights(noise=noise / fam.ell), seed=seed)
    kw.update(extra)
    return kw


# =============================================================================
# Event-driven reference solution of the model
# =============================================================================
def reference_solution(mu, t_eval=None, fam: PinExtraction = None, T=None, delta0=None, rtol=1e-11,
                       atol=(1e-14, 1e-12), max_step=2.5e-4, method="DOP853", max_events=200,
                       t0=0.0, y0=None, sigma0=None, stop_after=None):
    """Solution of H_mu (SI units) by event detection: scipy.integrate.solve_ivp in each
    mode, with the guards of the mode as terminal events with direction -1 (the guard
    crosses zero while it decreases), identity resets, and the spline input fam.hook.

    mu      (mu_s, mu_k);  t_eval: times in [t0, T] (default: the 4 kHz grid of the pull)
    delta0  initial deflection [m] (default: the simulation's, fam.delta0); v(0) = 0, mode S
    rtol, atol (delta [m], v [m/s]), max_step [s], method: settings of solve_ivp
    t0, y0 = (delta, v), sigma0: another initial time, state and mode (phase restarts);
    stop_after: stop at that many events (the solution then ends at the last event)

    Returns a dict with t, delta, v, x = U - delta, F, mode (labels), mode_code, segment
    (j_t = number of events <= t, the convention of HybridPINN.predict), events [(time,
    guard)], taus, guards (the guard sequence), modes (the mode sequence), x_minus (delta, v
    just before each event), mu, delta0.
    """
    fam = PinExtraction() if fam is None else fam
    T = fam.T_si if T is None else float(T)
    mu = np.array([float(mu[0]), float(mu[1])])
    delta0 = fam.delta0 if delta0 is None else float(delta0)
    if t_eval is None:
        arrays, _, _ = load_pull()
        t_eval = arrays["t"][(arrays["t"] >= t0 - 1e-9) & (arrays["t"] <= T + 1e-9)]
    t_eval = np.asarray(t_eval, dtype=float)

    def rhs(mode):
        def fun(t, y):
            d1, d2 = fam.field_si(mode, t, y[0], y[1], mu)
            return np.array([d1, d2])
        return fun

    def event(mode, i):
        def ev(t, y):
            return float(fam.guard_si(mode, i, t, y[0], y[1], mu))
        ev.terminal, ev.direction = True, -1
        return ev

    t0 = float(t0)
    y0 = np.array([delta0, 0.0]) if y0 is None else np.array([float(y0[0]), float(y0[1])])
    mode = fam.sigma0 if sigma0 is None else sigma0
    segments, events, x_minus, modes = [], [], [], [mode]
    while True:
        gl = fam.guards.get(mode, ())
        sol = solve_ivp(rhs(mode), (t0, T), y0, method=method, events=[event(mode, i) for i in gl] or None,
                        rtol=rtol, atol=list(atol), max_step=max_step, dense_output=True)
        if sol.status < 0:
            raise RuntimeError(f"solve_ivp failed in mode {mode} after t = {t0}: {sol.message}")
        segments.append((t0, float(sol.t[-1]), mode, sol.sol))
        if sol.status != 1:
            break
        found = [(float(sol.t_events[q][0]), q) for q in range(len(gl)) if len(sol.t_events[q])]
        te, q = min(found)
        ye = np.array(sol.y_events[q][0], dtype=float)
        events.append((te, gl[q]))
        x_minus.append(ye.copy())
        mode = fam.nu[(mode, gl[q])]
        modes.append(mode)
        t0, y0 = te, ye                         # identity reset
        if stop_after is not None and len(events) >= stop_after:
            break
        if len(events) > max_events:
            raise RuntimeError("too many events")
    taus = np.array([te for te, _ in events])
    seg = np.searchsorted(taus, t_eval, side="right")
    y = np.full((len(t_eval), 2), np.nan)              # NaN outside the integrated time span
    for j, (a, b, m, dense) in enumerate(segments):
        msk = (seg == j) & (t_eval >= a - 1e-12) & (t_eval <= b + 1e-12)
        if msk.any():
            y[msk] = dense(t_eval[msk]).T
    labels = np.array([modes[j] for j in seg])
    U = fam.hook.numpy(t_eval)
    F = fam.k * y[:, 0] + fam.c * (fam.hook.numpy(t_eval, 1) - y[:, 1])
    return dict(t=t_eval, delta=y[:, 0], v=y[:, 1], x=U - y[:, 0], F=F, mode=labels,
                mode_code=np.array([MODE_CODE[m] for m in labels]), segment=seg, events=events, taus=taus,
                guards=tuple(i for _, i in events), modes=modes, x_minus=x_minus, mu=mu.tolist(), delta0=delta0)


def event_sensitivities(mu=MU_TRUE, h_mu=1e-6, h_delta0=1e-8, fam: PinExtraction = None, **kw):
    """Central finite differences of the event times of reference_solution with respect to
    mu_s, mu_k and the initial deflection delta0, at mu (the guard sequence must not change).

    Returns dict(events, d_mu_s [s per unit mu_s], d_mu_k, d_delta0 [s/m], same_structure,
    h_mu, h_delta0).  d_delta0 isolates the propagation from one slip to the next: a
    perturbed delta0 only moves the first breakaway directly; every later shift is carried
    over by the dynamics and the measured input."""
    fam = PinExtraction() if fam is None else fam
    t1 = np.array([0.0])
    base = reference_solution(mu, t1, fam=fam, **kw)
    out = dict(events=base["events"], h_mu=h_mu, h_delta0=h_delta0, same_structure=True)
    for q, name in enumerate(("mu_s", "mu_k")):
        p, m = list(map(float, mu)), list(map(float, mu))
        p[q] += h_mu
        m[q] -= h_mu
        rp, rm = reference_solution(p, t1, fam=fam, **kw), reference_solution(m, t1, fam=fam, **kw)
        if rp["guards"] == rm["guards"] == base["guards"]:
            out["d_" + name] = ((rp["taus"] - rm["taus"]) / (2 * h_mu)).tolist()
        else:
            out["same_structure"] = False
            out["d_" + name] = None
    rp = reference_solution(mu, t1, fam=fam, delta0=fam.delta0 + h_delta0, **kw)
    rm = reference_solution(mu, t1, fam=fam, delta0=fam.delta0 - h_delta0, **kw)
    if rp["guards"] == rm["guards"] == base["guards"]:
        out["d_delta0"] = ((rp["taus"] - rm["taus"]) / (2 * h_delta0)).tolist()
    else:
        out["same_structure"] = False
        out["d_delta0"] = None
    return out


# =============================================================================
# Errors with respect to the MuJoCo pull
# =============================================================================
def event_errors(guard_seq, taus, events):
    """Event-time errors against the MuJoCo events, when the guard sequence matches the
    sequence of MuJoCo events: dict(match, per_event = tau_j - t_j [s], max_abs [s])."""
    names = tuple(name for _, name in events)
    match = tuple(guard_seq) == names
    if not match:
        return dict(match=False, per_event=None, max_abs=None)
    d = np.asarray(taus, dtype=float) - np.array([te for te, _ in events])
    return dict(match=True, per_event=d.tolist(), max_abs=float(np.abs(d).max()) if len(d) else 0.0)


def rel_l2(a, b):
    """||a - b|| / ||b||."""
    return float(np.linalg.norm(np.asarray(a) - np.asarray(b)) / np.linalg.norm(b))


def trajectory_errors(model, fam: PinExtraction, truth, events=None):
    """Relative L2 errors of delta and v of a candidate (HybridPINN.predict, converted back
    to SI units) against the noise-free MuJoCo truth on the 4 kHz grid in [0, T], and the
    max abs errors; with the MuJoCo events, also the share of the grid where the
    candidate's mode equals MuJoCo's."""
    xi, j = model.predict(np.asarray(truth["t"]) / fam.t_unit)
    delta, v, _ = fam.si_state(xi)
    out = dict(rel_L2_delta=rel_l2(delta, truth["delta"]), rel_L2_v=rel_l2(v, truth["v"]),
               max_abs_delta=float(np.abs(delta - truth["delta"]).max()),
               max_abs_v=float(np.abs(v - truth["v"]).max()))
    if events is not None:
        modes = np.array([MODE_CODE[model.modes[k]] for k in j])
        out["mode_agreement"] = float(np.mean(modes == mode_codes_at(truth["t"], events)))
    return out


def mode_codes_at(t, events, sigma0="S"):
    """MuJoCo mode at times t from the event list (j_t = number of events <= t)."""
    fam_nu = PinExtraction.nu
    modes = [sigma0]
    for _, name in events:
        modes.append(fam_nu[(modes[-1], name)])
    j = np.searchsorted(np.array([te for te, _ in events]), np.asarray(t), side="right")
    return np.array([MODE_CODE[modes[k]] for k in j])


def mu_errors(mu, mu_true=MU_TRUE):
    """Relative errors |mu_i - mu_i*| / mu_i* of (mu_s, mu_k)."""
    mu, mt = np.asarray(mu, dtype=float), np.asarray(mu_true, dtype=float)
    rel = np.abs(mu - mt) / np.abs(mt)
    return dict(mu=mu.tolist(), rel_mu_s=float(rel[0]), rel_mu_k=float(rel[1]), max_rel=float(rel.max()))


def candidate_errors(model, fam: PinExtraction, meas):
    """All error measures of a trained candidate: guard sequence, mode sequence, whether
    it matches MuJoCo's, event-time errors, trajectory errors (4 kHz, [0, T]) and mu errors."""
    taus = np.asarray(model.tau_value()) * fam.t_unit
    out = dict(J=model.J, guards=list(model.guard_seq), modes="".join(model.modes),
               taus=taus.tolist())
    out["events"] = event_errors(model.guard_seq, taus, meas["events"])
    out["trajectory"] = trajectory_errors(model, fam, meas["truth"], meas["events"])
    out["mu"] = mu_errors(model.mu_value())
    return out


# =============================================================================
# Checks of the model against the MuJoCo pull
# =============================================================================
def phases(events, T=T_WINDOW, sigma0="S"):
    """The phases of the pull from the events: (mode, t_start, t_end, end event or None)."""
    out, t0, mode = [], 0.0, sigma0
    for te, name in events:
        out.append((mode, t0, te, name))
        t0, mode = te, PinExtraction.nu[(mode, name)]
    out.append((mode, t0, T, None))
    return out


def guards_along_truth(fam: PinExtraction = None, mu=MU_TRUE, T=T_WINDOW):
    """The guards of the model along the noise-free MuJoCo trajectory (scaled units).

    For every phase of the pull (between MuJoCo events, both event rows included): the
    minimum of each guard of the current MuJoCo mode, and where it occurs.  For every event:
    the value of the triggering guard (old mode) at the event row and its rate gamma_dot
    (the transversality margin, d/dt_s), also at the row before.  Rates use the spline U'
    and U'' and the model's acceleration of the old mode at the MuJoCo state."""
    fam = PinExtraction() if fam is None else fam
    arrays, const, events = load_pull()
    w = arrays["t"] <= T + 1e-9
    t = arrays["t"][w]
    xi = torch.as_tensor(fam.scaled_state(arrays["delta"][w], arrays["v"][w], t))
    mu_t = torch.as_tensor(np.asarray(mu, dtype=float))
    dt = float(const["timestep"])
    events = [e for e in events if e[0] <= T + 1e-9]
    out = dict(mu=list(map(float, mu)), phases=[], events=[])
    with torch.no_grad():
        for mode, a, b, end in phases(events, T):
            rows = (t >= a - 0.5 * dt) & (t <= b + 0.5 * dt)
            idx = np.nonzero(rows)[0]
            ph = dict(mode=mode, start=a, end=b, end_event=end, guards={})
            for i in fam.guards[mode]:
                g = fam.gamma(mode, i, xi[idx], mu_t).numpy()
                k = int(np.argmin(g))
                interior = (t[idx] > a + 0.5 * dt) & (t[idx] < b - 0.5 * dt)
                neg = np.nonzero(g < 0)[0]
                ph["guards"][i] = dict(min=float(g[k]), t_min=float(t[idx][k]),
                                       min_interior=float(g[interior].min()) if interior.any() else None,
                                       n_negative_rows=int(len(neg)),
                                       t_first_negative=float(t[idx][neg[0]]) if len(neg) else None)
            out["phases"].append(ph)
        for (te, name), (mode, a, b, end) in zip(events, phases(events, T)):
            r = int(round(te / dt))
            assert abs(t[r] - te) < 0.5 * dt and end == name
            x = xi[[r - 1, r]]
            g = fam.gamma(mode, name, x, mu_t).numpy()
            gd = fam.gamma_dot(mode, name, x, mu_t).numpy()
            out["events"].append(dict(time=te, guard=name, mode=mode, gamma=float(g[1]), gamma_dot=float(gd[1]),
                                      gamma_row_before=float(g[0]), gamma_dot_row_before=float(gd[0])))
    return out


def hook_spline_errors(fam: PinExtraction = None, T=T_WINDOW):
    """The spline against the recorded hook signals on [0, T]: interpolation error at the
    knots; U'_spline - Ud at the sample times t_n and at t_n - dt/2 (Ud_n is the mean speed
    over [t_{n-1}, t_n], since U_n = U_{n-1} + dt Ud_n); max |U''|; continuity of U, U', U''
    across the knots; numpy vs torch evaluation."""
    fam = PinExtraction() if fam is None else fam
    arrays, const, _ = load_pull()
    w = arrays["t"] <= T + 1e-9
    t, U, Ud = arrays["t"][w], arrays["U"][w], arrays["Ud"][w]
    dt = float(const["timestep"])
    hk = fam.hook
    mid = t[1:] - 0.5 * dt
    e_knot = hk.numpy(t, 1) - Ud
    e_mid = hk.numpy(mid, 1) - Ud[1:]
    tf = np.linspace(0.0, T, 400001)
    jumps = {}
    i = np.arange(1, hk.n - 1)
    for nu in (0, 1, 2):          # left piece at its right end vs right piece at its left end
        left = hk._poly(hk.coef[:, i - 1], hk.knots[i] - hk.knots[i - 1], nu)
        right = hk._poly(hk.coef[:, i], 0.0, nu)
        jumps[f"max_jump_d{nu}"] = float(np.abs(left - right).max())
    tt = torch.as_tensor(tf)
    torch_vs_numpy = max(float(np.abs(hk.torch(tt, nu).numpy() - hk.numpy(tf, nu)).max()) for nu in (0, 1, 2))
    return dict(bc=str(hk.bc), knots=int(hk.n), max_abs_interp_error=float(np.abs(hk.numpy(t) - U).max()),
                max_abs_dU_minus_Ud_at_samples=float(np.abs(e_knot).max()),
                t_max_at_samples=float(t[np.argmax(np.abs(e_knot))]),
                max_abs_dU_minus_Ud_at_midpoints=float(np.abs(e_mid).max()),
                t_max_at_midpoints=float(mid[np.argmax(np.abs(e_mid))]),
                rms_dU_minus_Ud_at_midpoints=float(np.sqrt(np.mean(e_mid ** 2))),
                max_abs_ddU=float(np.abs(hk.numpy(tf, 2)).max()), half_step_bound=float(np.abs(hk.numpy(tf, 2)).max() * dt / 2),
                torch_vs_numpy=torch_vs_numpy, **jumps)


def reference_vs_mujoco(mu, fam: PinExtraction = None, **kw):
    """reference_solution at mu against the MuJoCo pull: events, event-time errors, relative
    L2 errors of delta and v on the 4 kHz grid of [0, T], mode agreement."""
    fam = PinExtraction() if fam is None else fam
    meas = measurements()
    tr = meas["truth"]
    ref = reference_solution(mu, tr["t"], fam=fam, **kw)
    mj_modes = mode_codes_at(tr["t"], meas["events"])
    return dict(mu=list(map(float, mu)), events=[[te, i] for te, i in ref["events"]],
                modes="".join(ref["modes"]), errors=event_errors(ref["guards"], ref["taus"], meas["events"]),
                rel_L2_delta=rel_l2(ref["delta"], tr["delta"]), rel_L2_v=rel_l2(ref["v"], tr["v"]),
                max_abs_delta=float(np.abs(ref["delta"] - tr["delta"]).max()),
                rms_delta=float(np.sqrt(np.mean((ref["delta"] - tr["delta"]) ** 2))),
                mode_agreement=float(np.mean(ref["mode_code"] == mj_modes)))


def phase_restarts(mu, fam: PinExtraction = None, T=T_WINDOW, **kw):
    """The model's error in one phase at a time.  Every phase of the pull except the last is
    started from MuJoCo's own state at its start -- the event row, MuJoCo's delta and v, with
    v = 0 at the start of a stick as in the model; the first phase from xi_0 -- and integrated
    in the phase's mode (reference_solution) until a guard fires.  Returns, per phase, the
    model's event against MuJoCo's (time, guard), and the spring force F and the lift x at
    the model's event and at MuJoCo's event row.  This separates the error made within one
    phase from the propagation of earlier timing errors through the measured input U(t)."""
    fam = PinExtraction() if fam is None else fam
    arrays, const, events = load_pull()
    dt = float(const["timestep"])
    events = [e for e in events if e[0] <= T + 1e-9]
    out = []
    for k, (mode, a, b, end) in enumerate(phases(events, T)):
        if end is None:
            break
        r, rb = int(round(a / dt)), int(round(b / dt))
        y0 = (fam.delta0, 0.0) if k == 0 else (float(arrays["delta"][r]), 0.0 if mode == "S" else float(arrays["v"][r]))
        ref = reference_solution(mu, np.array([a]), fam=fam, T=T, t0=a, y0=y0, sigma0=mode, stop_after=1, **kw)
        row = dict(mode=mode, start=a, y0=list(y0), mujoco_event=[b, end], F_mujoco=float(arrays["F"][rb]),
                   x_mujoco=float(arrays["x"][rb]))
        if ref["events"]:
            te, g = ref["events"][0]
            dm, vm = ref["x_minus"][0]
            row.update(model_event=[te, g], error=(te - b) if g == end else None,
                       F_model=float(fam.k * dm + fam.c * (fam.hook.numpy(te, 1) - vm)),
                       x_model=float(fam.hook.numpy(te) - dm))
        else:
            row.update(model_event=None, error=None)
        out.append(row)
    return out


def defect_floor(train_mu=False, train_tau=False, seed=0, every=1, train_kwargs=None, fam: PinExtraction = None,
                 noise_weight=NOISE, data="mujoco", verbose=False, return_model=False):
    """The smallest defect of a candidate for MuJoCo data: a HybridPINN for the true
    structure (TRUE_GUARDS), fitted to the dense noise-free deflection (every `every`-th
    physics step in [0, T]; every = 1: 4 kHz) with the physics terms and the settings of
    config.py (lambda_1 for the noise level noise_weight; training train_kwargs, default
    config.TRAIN).

    train_mu   False: mu fixed at MU_TRUE (forward problem); True: mu trained from MU_TRUE
    train_tau  False: the jump times fixed at the events; True: trained from them
    data       'mujoco': the MuJoCo deflection and events.  'model' (control): the reference
               solution of the model at MU_TRUE, with its own events -- data that satisfy
               the model exactly, so that what remains is the method's own floor
    fam        the family (its scales, e.g. t_unit, enter the loss)
    Returns the defect (17) and its components, the rms misfit (scaled and in m), mu, the
    jump times, the error measures against the data's source (candidate_errors), the
    initial and final loss, the residuals by interval (and the trained model, if
    return_model)."""
    fam = PinExtraction() if fam is None else fam
    meas = measurements()
    tr = meas["truth"]
    if data == "model":
        ref = reference_solution(MU_TRUE, tr["t"], fam=fam)
        target = dict(truth=dict(tr, delta=ref["delta"], v=ref["v"], x=ref["x"], F=ref["F"], state=ref["mode_code"]),
                      events=list(ref["events"]))
    elif data == "mujoco":
        target = dict(truth=tr, events=meas["events"])
    else:
        raise ValueError(f"unknown data {data!r}")
    t = tr["t"][::every] / fam.t_unit
    y = (target["truth"]["delta"][::every] / fam.ell).reshape(-1, 1)
    extra = dict(mu_init=MU_TRUE) if train_mu else dict(mu_fixed=MU_TRUE)
    model = hp.HybridPINN(fam, TRUE_GUARDS, t, y, **model_kwargs(fam, noise=noise_weight, seed=seed, **extra))
    model.set_jump_times(np.array([te for te, _ in target["events"]]) / fam.t_unit)
    tau_start = model.tau_value() * fam.t_unit
    if not train_tau:
        model.alpha.requires_grad_(False)
    hist = hp.train(model, **(train_kwargs or cf.TRAIN), verbose=verbose)
    d = model.defect()
    out = dict(data=data, train_mu=train_mu, train_tau=train_tau, seed=seed, every=every, n_data=int(len(t)),
               scales=dict(ell=fam.ell, v_ref=fam.v_ref, F_ref=fam.F_ref, t_unit=fam.t_unit),
               weights=model.weights, defect=d, rms_m=d["rms"] * fam.ell, tau_start=tau_start.tolist(),
               loss_initial=hist["total"][0], loss=hist["total"][-1], terms=hist["terms"][-1],
               n_evals=hist["n_evals"], seconds=hist["seconds"], train=dict(train_kwargs or cf.TRAIN))
    out.update(candidate_errors(model, fam, target))
    out["max_abs_tau_shift"] = float(np.abs(np.asarray(out["taus"]) - tau_start).max())
    out["by_interval"] = residuals_by_interval(model)
    return (out, model) if return_model else out


def residuals_by_interval(model, n_fine=4001):
    """Where the loss and the defect of a candidate come from: per flow interval j the mode,
    the length, the mean squared flow residual at the collocation points per component (the
    L_flow of the interval), the integral of |flow residual| (its share of delta_flow), the
    rms data misfit of its samples, and per jump the reset and guard residuals (scaled)."""
    fam, P = model.family, model.J + 1
    with torch.no_grad():
        mu = model.mu()
        xi, xd = model.intervals(model.s_colloc.expand(P, -1))
        e = xd - model._flow_field(xi, mu)
        sf = torch.linspace(0.0, 1.0, n_fine)
        xf, xdf = model.intervals(sf.expand(P, -1))
        ef = (xdf - model._flow_field(xf, mu)).norm(dim=-1)
        w = torch.full((n_fine,), 1.0 / (n_fine - 1))
        w[0] = w[-1] = 0.5 / (n_fine - 1)
        d = model.deltas()
        jk = model.data_assignment().numpy()
        xk, _ = model.predict(model.t_data.numpy())
        yk = fam.h(torch.as_tensor(xk)).numpy() - model.y_data.numpy()
        x0, x1 = model.endpoints()
        rows = []
        for j in range(P):
            m = jk == j
            rows.append(dict(mode=model.modes[j], length=float(d[j]),
                             flow_ms=[float(v) for v in (e[j] ** 2).mean(0)[:2]],
                             flow_l1=float(d[j] * (ef[j] * w).sum()),
                             data_rms=float(np.sqrt(np.mean(yk[m] ** 2))) if m.any() else None,
                             n_data=int(m.sum())))
        jumps = []
        for j in range(1, model.J + 1):
            i, m = model.guard_seq[j - 1], model.modes[j - 1]
            jumps.append(dict(guard=i, reset=[float(v) for v in (x0[j] - fam.reset(m, i, x1[j - 1], mu))[:2]],
                              gamma=float(fam.gamma(m, i, x1[j - 1], mu)),
                              gamma_dot=float(fam.gamma_dot(m, i, x1[j - 1], mu))))
    return dict(intervals=rows, jumps=jumps, init=[float(v) for v in (x0[0] - model.xi0)[:2]])


FLOOR_RUNS = {   # name: (train_mu, train_tau, data, t_unit)
    "mujoco_fixed_mu_fixed_tau": (False, False, "mujoco", 1.0),
    "mujoco_trained_mu_trained_tau": (True, True, "mujoco", 1.0),
    "model_data_fixed_mu_fixed_tau": (False, False, "model", 1.0),
    "mujoco_fixed_mu_fixed_tau_t_unit_0.1": (False, False, "mujoco", 0.1),
}


def _floor_task(args):
    """One defect-floor fit in a worker process: args = (train_mu, train_tau, data, t_unit)."""
    torch.set_num_threads(1)
    train_mu, train_tau, data, t_unit = args
    return defect_floor(train_mu=train_mu, train_tau=train_tau, data=data, fam=PinExtraction(t_unit=t_unit))


# =============================================================================
# Summary of the model checks
# =============================================================================
def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--floor", action="store_true",
                        help="also run the defect-floor fits of FLOOR_RUNS (2 worker processes)")
    args = parser.parse_args()
    t_start = time.perf_counter()
    pool = None
    if args.floor:
        from concurrent.futures import ProcessPoolExecutor
        pool = ProcessPoolExecutor(max_workers=2)
        futures = {name: pool.submit(_floor_task, a) for name, a in FLOOR_RUNS.items()}
    fam = PinExtraction()
    meas = measurements()
    out = dict(description="pin_model.py: the pin family, its input spline, the reference solution and the "
                           "model checks against the MuJoCo pull",
               family=fam.describe(), mujoco_events=meas["events"],
               candidates={J: len(fam.candidates(J)) for J in range(10)},
               true_modes="".join(fam.mode_sequence(TRUE_GUARDS)),
               data=dict(K=int(len(meas["t"])), noise=NOISE, noise_scaled=NOISE / fam.ell, T=T_WINDOW,
                         lambda_data=cf.weights(noise=NOISE / fam.ell)["data"],
                         rms_tolerance_scaled=max(cf.KAPPA * NOISE / fam.ell, cf.RMS_FLOOR)))
    out["spline"] = hook_spline_errors(fam)
    print("spline:", json.dumps(out["spline"]), flush=True)
    out["guards_along_mujoco"] = guards_along_truth(fam)
    print("guards along MuJoCo:", json.dumps(out["guards_along_mujoco"]), flush=True)
    out["reference"] = {}
    for mu in (MU_TRUE, (0.4515, 0.302)):
        r = reference_vs_mujoco(mu, fam)
        out["reference"][f"{mu[0]}, {mu[1]}"] = r
        print("reference", mu, json.dumps(r), flush=True)
    out["phase_restarts"] = {}
    for mu in (MU_TRUE, (0.4515, 0.302)):
        out["phase_restarts"][f"{mu[0]}, {mu[1]}"] = pr = phase_restarts(mu, fam)
        print("phase restarts", mu, json.dumps([(p["mode"], p["model_event"], p["mujoco_event"], p["error"])
                                                for p in pr]), flush=True)
    tight = reference_vs_mujoco(MU_TRUE, fam, rtol=1e-13, atol=(1e-16, 1e-14), max_step=1e-4)
    base = out["reference"][f"{MU_TRUE[0]}, {MU_TRUE[1]}"]
    out["reference_tolerance_check"] = dict(
        settings="rtol 1e-13, atol (1e-16, 1e-14), max_step 1e-4 s vs rtol 1e-11, atol (1e-14, 1e-12), max_step 2.5e-4 s",
        max_abs_event_time_diff=float(np.max(np.abs(np.array([e[0] for e in tight["events"]])
                                                     - np.array([e[0] for e in base["events"]])))))
    sens = {}
    for mu in (MU_TRUE, (0.4515, 0.302)):
        s = event_sensitivities(mu, fam=fam)
        s10 = event_sensitivities(mu, h_mu=1e-5, h_delta0=1e-7, fam=fam)
        s["d_mu_s_h1e-5"], s["d_mu_k_h1e-5"], s["d_delta0_h1e-7"] = s10["d_mu_s"], s10["d_mu_k"], s10["d_delta0"]
        b = [k for k, (_, n) in enumerate(s["events"]) if n == "breakaway"]
        if s["d_delta0"] is not None:
            dd = np.asarray(s["d_delta0"])
            s["breakaway_amplification_delta0"] = (dd[b[1:]] / dd[b[:-1]]).tolist()
        if s["d_mu_s"] is not None:
            ds = np.asarray(s["d_mu_s"])
            s["breakaway_amplification_mu_s"] = (ds[b[1:]] / ds[b[:-1]]).tolist()
        sens[f"{mu[0]}, {mu[1]}"] = s
        print("sensitivities", mu, json.dumps(s), flush=True)
    out["sensitivities"] = sens
    if pool is not None:
        out["defect_floor"] = {}
        for name, fut in futures.items():
            r = fut.result()
            out["defect_floor"][name] = r
            print("defect floor", name, json.dumps({k: r[k] for k in ("defect", "rms_m", "mu", "events", "trajectory",
                                                                      "loss", "seconds", "n_evals")}), flush=True)
        pool.shutdown()
    out["seconds"] = time.perf_counter() - t_start
    out["environment"] = hp.environment()
    if os.path.exists(SUMMARY) and not args.floor:      # keep the floor of an earlier run with --floor
        try:
            with open(SUMMARY) as fh:
                old = json.load(fh)
            if "defect_floor" in old:
                out["defect_floor"] = old["defect_floor"]
        except (OSError, ValueError):
            pass
    hp.save_json(out, SUMMARY)
    print("saved", SUMMARY, f"({out['seconds']:.0f} s)")


if __name__ == "__main__":
    main()
