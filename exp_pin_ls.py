#!/usr/bin/env python3
"""exp_pin_ls.py -- reference estimator for the pin extraction (the robotic-disassembly
example of pin_model.py): output-error least squares with the event-driven solution of the
hybrid model, the analogue of the least-squares estimator with the exact solution that
Section 5.4 uses for the ball (exp_inverse.py).

    mu_LS = argmin_{mu in M} sum_k (delta(t_k; mu) - y_k)^2,      M = [0.2, 0.8] x [0.1, 0.6],

with delta(t; mu) the spring deflection of the solution of H_mu driven by the measured hook
height U(t) (pin_model.reference_solution) and y_k the 1 kHz data of
pin_model.measurements(seed) (K = 1481 samples on [0, 1.48] s, noise 25 um).  The forward
solution does not depend on the noise, so one solve serves all five noise realizations.

Least squares
-------------
scipy.optimize.least_squares: trust-region reflective with the bounds M, residuals
(delta(t_k; mu) - y_k) / noise, 2-point finite-difference Jacobian, and scipy's default
tolerances (ftol = xtol = gtol = 1e-8) and cap (100 n = 200 trial points; scipy's nfev does
not count the Jacobian's evaluations, n_solves below counts every forward solve), and a
safety cap of 300 s per run (status -2; reported in the run's message if it is reached).  Starts:
  (i)   the centre of M, (0.5, 0.35): the initial guess of the HT-PINN;
  (ii)  (0.37, 0.24): the initial guess of the earlier paper;
  (iii) the centres of the cells of a 4 x 4 partition of M;
  (iv)  two starts near the answer, (0.452, 0.302) and (0.4515, 0.300).
Seed 0 from all starts; seeds 1-4 from (i), (ii) and (iv).

Where the model has no solution
-------------------------------
For mu_k >= mu_s the model has no execution beyond the first breakaway: at the breakaway
v = 0 and v' = (mu_s - mu_k) N / m <= 0 in the slip mode, so the arrest guard is active at
once (gamma = v = 0, gamma_dot = v' <= 0), and back in the stick mode the breakaway guard is
active again -- infinitely many jumps at one instant (Zeno).  reference_solution then either
stops with 'too many events' or, when rounding leaves the breakaway guard slightly negative
after the arrest, returns a pin stuck for good, an artefact.  Such mu (27% of M) are
infeasible here: no solve, NaN residuals (least_squares then shrinks its trust region), and
a start there is reported as infeasible.  A solve that stops with 'too many events'
(more than 200 events, reference_solution's default) is treated the same way.

Forward solver
--------------
Two measures make the forward solve fast enough for many starts and dense maps:
  * FastPinExtraction: PinExtraction with field_si and guard_si evaluated in Python floats
    for scalar arguments (the same spline coefficients, piece index and order of
    operations), so reference_solution returns bitwise the same solution (checked at the
    start of every run: checks.fast_family_identical), about twice as fast.
  * stick_exact_solution: the event-driven solution with the stick phases in closed form --
    in mode S, v' = 0, so v = v(t_a) and delta(t) = delta(t_a) + U(t) - U(t_a) - v(t_a)(t - t_a),
    and the breakaway is the first downward zero of its guard (sign change at t_a or at a
    spline knot, then brentq inside the piece with xtol 4 eps, as solve_ivp's event
    location) -- while every slip and the released phase are integrated by
    reference_solution itself, restarted at the phase's first instant (t0, y0, sigma0,
    stop_after=1).  Compared with reference_solution from t = 0 at the start of every run
    (checks.stick_exact_vs_reference: guard sequences, event times, deflections, misfits).
All least-squares runs and maps use stick_exact_solution; the end point of every run is
re-evaluated with reference_solution (runs[*].reference_check), and the run from the centre
on seed 0 is repeated with reference_solution throughout (run_reference_solver).

Misfit maps
-----------
rms misfit / noise for seeds 0-4 on grids of mu, with the noise-free misfit against the
MuJoCo deflection, the number of events and of breakaways, whether the pin leaves the fit,
the mode sequence, and the event-time errors where the guard sequence is MuJoCo's
(S K S K S K S K R): 'coarse' 41 x 41 over M, 'fine' 41 x 41 over [0.44, 0.46] x [0.29, 0.31],
'zoom' 41 x 41 over mu_LS +- (6e-4, 1.5e-3) around the least-squares minimum of seed 0, and
three profiles of 401 points through that minimum: 'prof_s' along mu_s (+- 1e-3), 'prof_k'
along mu_k (+- 2.5e-3) and 'prof_valley' along the valley of the misfit (+- 3e-3 along the
eigenvector of the smallest eigenvalue of J^T J at the minimum).

Usage (from the code directory):
    KMP_DUPLICATE_LIB_OK=TRUE python3 exp_pin_ls.py             # about 25 min on one core
    KMP_DUPLICATE_LIB_OK=TRUE python3 exp_pin_ls.py --smoke     # pipeline test, about 1 min
Outputs: results/pin_ls.json (settings, checks, every least-squares run, map summaries,
answers) and results/pin_ls_map.npz (maps and profiles; the arrays are listed in
pin_ls.json['npz_arrays']).  Progress goes to stdout.
"""
import os

for _v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ.setdefault(_v, "1")
os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")

import argparse  # noqa: E402
import bisect  # noqa: E402
import math  # noqa: E402
import sys  # noqa: E402
import time  # noqa: E402
from collections import OrderedDict  # noqa: E402

CODE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, CODE)

import numpy as np  # noqa: E402
import scipy  # noqa: E402
import torch  # noqa: E402
from scipy.optimize import brentq, least_squares  # noqa: E402

import config as cf  # noqa: E402  (one torch thread)
import pin_model as pm  # noqa: E402
from hpinn import environment, save_json  # noqa: E402

torch.set_num_threads(1)

NAME = "pin_ls"
RESULTS = os.path.join(CODE, "results")
EPS = np.finfo(float).eps
NOISE = pm.NOISE                                   # 25 um
MU_TRUE = pm.MU_TRUE                               # (0.45, 0.30), the MuJoCo parameters
LB = np.array([pm.MU_BOX[0][0], pm.MU_BOX[1][0]])
UB = np.array([pm.MU_BOX[0][1], pm.MU_BOX[1][1]])
SEEDS = (0, 1, 2, 3, 4)
MAX_EVENTS = 200                                   # reference_solution's default

START_CENTRE = (0.5, 0.35)                         # centre of M: the HT-PINN's initial guess
START_EARLIER = (0.37, 0.24)                       # initial guess of the earlier paper
STARTS_NEAR = ((0.452, 0.302), (0.4515, 0.300))
GRID_MU_S = tuple(round(0.2 + 0.15 * (i + 0.5), 12) for i in range(4))    # 0.275 0.425 0.575 0.725
GRID_MU_K = tuple(round(0.1 + 0.125 * (j + 0.5), 12) for j in range(4))   # 0.1625 0.2875 0.4125 0.5375
LS_OPTIONS = dict(method="trf", jac="2-point", ftol=1e-8, xtol=1e-8, gtol=1e-8, x_scale=1.0, max_nfev=None)
MAX_RUN_SECONDS = 300.0                            # safety cap per run (callback -> status -2); not reached normally

MAPS = dict(coarse=((0.2, 0.8, 41), (0.1, 0.6, 41)),
            fine=((0.44, 0.46, 41), (0.29, 0.31, 41)))
ZOOM = dict(half=(6e-4, 1.5e-3), n=(41, 41))
PROFILES = dict(prof_s=dict(direction=(1.0, 0.0), half=1e-3, n=401),       # across the valley, along mu_s
                prof_k=dict(direction=(0.0, 1.0), half=2.5e-3, n=401),     # across the valley, along mu_k
                prof_valley=dict(direction="valley", half=3e-3, n=401))    # along the valley (soft direction)
N_RANDOM_CHECK = 6                                 # random feasible mu in the solver check
RMS_TOL = cf.KAPPA                                 # rms / noise of an acceptable fit (1.5, as in the acceptance test)

SMOKE = dict(MAPS=dict(coarse=((0.2, 0.8, 4), (0.1, 0.6, 4)), fine=((0.44, 0.46, 3), (0.29, 0.31, 3))),
             ZOOM=dict(half=(6e-4, 1.5e-3), n=(3, 3)),
             PROFILES={k: dict(v, n=5) for k, v in PROFILES.items()},
             N_RANDOM_CHECK=1, max_nfev=4)


def log(*a):
    print(f"[{time.strftime('%H:%M:%S')}]", *a, flush=True)


# =============================================================================
# Forward solvers
# =============================================================================
class FastPinExtraction(pm.PinExtraction):
    """PinExtraction whose field_si and guard_si take a fast path for scalar arguments
    (the calls made by reference_solution's right-hand side and event functions): Python
    floats, the piece index by bisect (= searchsorted side='right', clamped to the window)
    and the spline coefficients and order of operations of PinExtraction/HookInput, hence
    bitwise the same values.  Array arguments use the numpy methods of PinExtraction."""

    def __init__(self, **kw):
        super().__init__(**kw)
        self._knots = self.hook.knots.tolist()
        self._coef = [tuple(c) for c in self.hook.coef.T.tolist()]
        self._imax = self.hook.n - 2

    def _piece(self, t):
        i = bisect.bisect_right(self._knots, t) - 1
        return 0 if i < 0 else (self._imax if i > self._imax else i)

    def field_si(self, mode, t, delta, v, mu):
        if not (isinstance(t, float) and isinstance(delta, float) and isinstance(v, float)):
            return super().field_si(mode, t, delta, v, mu)
        t, delta, v = float(t), float(delta), float(v)
        i = self._piece(t)
        c0, c1, c2, _ = self._coef[i]
        s = t - self._knots[i]
        U1 = (3.0 * c0 * s + 2.0 * c1) * s + c2
        F = self.k * delta + self.c * (U1 - v)
        if mode == "S":
            a = 0.0 * F
        elif mode == "K":
            a = F - self.m * self.g - float(mu[1]) * self.N
        elif mode == "R":
            a = F - self.m * self.g
        else:
            raise ValueError(f"unknown mode {mode!r}")
        return U1 - v, a / self.m

    def guard_si(self, mode, i, t, delta, v, mu):
        if not (isinstance(t, float) and isinstance(delta, float) and isinstance(v, float)):
            return super().guard_si(mode, i, t, delta, v, mu)
        t, delta, v = float(t), float(delta), float(v)
        if i == "breakaway":
            p = self._piece(t)
            c0, c1, c2, _ = self._coef[p]
            s = t - self._knots[p]
            U1 = (3.0 * c0 * s + 2.0 * c1) * s + c2
            F = self.k * delta + self.c * (U1 - v)
            return float(mu[0]) * self.N + self.m * self.g - F
        if i == "arrest":
            return v + 0.0 * delta
        if i == "exit":
            p = self._piece(t)
            c0, c1, c2, c3 = self._coef[p]
            s = t - self._knots[p]
            U = ((c0 * s + c1) * s + c2) * s + c3
            return self.L - (U - delta)
        raise ValueError(f"unknown guard {i!r}")


def stick_exact_solution(mu, t_eval, fam, T=None, max_events=MAX_EVENTS):
    """The solution of H_mu (SI units) with the stick phases in closed form and every other
    phase integrated by pm.reference_solution (module docstring).  Returns the fields t,
    delta, v, events [(time, guard)], taus, guards, modes, x_minus of reference_solution
    (delta, v at t_eval; segment convention: a time t belongs to the phase that starts at
    the last event <= t)."""
    T = fam.T_si if T is None else float(T)
    mu = np.array([float(mu[0]), float(mu[1])])
    t_eval = np.asarray(t_eval, dtype=float)
    hk, knots = fam.hook, fam.hook.knots
    delta = np.full(len(t_eval), np.nan)
    v = np.full(len(t_eval), np.nan)
    events, x_minus, modes = [], [], [fam.sigma0]
    t0, y0, mode = 0.0, np.array([fam.delta0, 0.0]), fam.sigma0
    threshold = mu[0] * fam.N + fam.m * fam.g              # breakaway when F reaches mu_s N + m g
    while True:
        if mode == "S":
            d0, v0 = float(y0[0]), float(y0[1])
            U0 = float(hk.numpy(t0))

            def guard(t, d0=d0, v0=v0, U0=U0, t0=t0):      # mu_s N + m g - F along the stick
                return threshold - (fam.k * (d0 + (hk.numpy(t) - U0) - v0 * (t - t0)) + fam.c * (hk.numpy(t, 1) - v0))

            pts = knots[(knots > t0) & (knots <= T)]
            if len(pts) == 0 or pts[-1] < T:
                pts = np.append(pts, T)
            pts = np.concatenate([[t0], pts])
            g = guard(pts)
            down = np.nonzero((g[:-1] >= 0.0) & (g[1:] <= 0.0))[0]
            te = None
            if len(down):
                q = int(down[0])
                te = float(brentq(lambda s: float(guard(np.float64(s))), float(pts[q]), float(pts[q + 1]),
                                  xtol=4 * EPS, rtol=4 * EPS))
            inside = (t_eval >= t0) & ((t_eval < te) if te is not None else (t_eval <= T + 1e-12))
            delta[inside] = d0 + (hk.numpy(t_eval[inside]) - U0) - v0 * (t_eval[inside] - t0)
            v[inside] = v0
            if te is None:
                break
            name = "breakaway"
            ye = np.array([d0 + (float(hk.numpy(te)) - U0) - v0 * (te - t0), v0])
        else:
            later = np.nonzero(t_eval >= t0)[0]
            sub = t_eval[later] if len(later) else np.array([t0])
            r = pm.reference_solution(mu, sub, fam=fam, T=T, t0=t0, y0=y0, sigma0=mode, stop_after=1)
            te = None
            if r["events"]:
                te, name = r["events"][0]
                te = float(te)
                ye = np.array(r["x_minus"][0], dtype=float)
            if len(later):
                keep = (sub < te) if te is not None else np.ones(len(sub), dtype=bool)
                delta[later[keep]] = r["delta"][keep]
                v[later[keep]] = r["v"][keep]
            if te is None:
                break
        events.append((te, name))
        x_minus.append(ye.copy())
        mode = fam.nu[(mode, name)]
        modes.append(mode)
        t0, y0 = te, ye
        if len(events) > max_events:
            raise RuntimeError("too many events")
    taus = np.array([te for te, _ in events])
    return dict(t=t_eval, delta=delta, v=v, events=events, taus=taus, guards=tuple(i for _, i in events),
                modes=modes, x_minus=x_minus, mu=mu.tolist())


def feasible(mu):
    """The model has an execution on [0, T] only for mu_k < mu_s (module docstring)."""
    return float(mu[1]) < float(mu[0])


class Forward:
    """delta(t_k; mu) at the sample times, with a cache and counters.
    solver: 'stick_exact' (stick_exact_solution) or 'reference' (pm.reference_solution)."""

    def __init__(self, fam, t, solver="stick_exact", cache_size=4096):
        self.fam, self.t, self.solver = fam, np.asarray(t, dtype=float), solver
        self.cache, self.cache_size = OrderedDict(), cache_size
        self.n_solves = self.n_failed = self.n_infeasible = 0
        self.seconds = 0.0

    def counters(self):
        return dict(n_solves=self.n_solves, n_failed=self.n_failed, n_infeasible=self.n_infeasible,
                    seconds=self.seconds)

    def solve(self, mu, cache=True):
        key = (float(mu[0]), float(mu[1]))
        if key in self.cache:
            self.cache.move_to_end(key)
            return self.cache[key]
        out = dict(mu=key, ok=False, error=None, delta=None, events=[], guards=(), modes=[])
        if not feasible(key):
            self.n_infeasible += 1
            out["error"] = "no solution: mu_k >= mu_s (Zeno execution at the first breakaway)"
        else:
            self.n_solves += 1
            t0 = time.perf_counter()
            try:
                if self.solver == "reference":
                    r = pm.reference_solution(key, self.t, fam=self.fam, max_events=MAX_EVENTS)
                else:
                    r = stick_exact_solution(key, self.t, self.fam, max_events=MAX_EVENTS)
                if np.all(np.isfinite(r["delta"])):
                    out.update(ok=True, delta=r["delta"], events=[(float(a), b) for a, b in r["events"]],
                               guards=tuple(r["guards"]), modes=list(r["modes"]))
                else:
                    self.n_failed += 1
                    out["error"] = "no solution: the solution does not cover all samples"
            except RuntimeError as e:
                self.n_failed += 1
                out["error"] = f"no solution: {e}"
            self.seconds += time.perf_counter() - t0
        if cache:
            self.cache[key] = out
            if len(self.cache) > self.cache_size:
                self.cache.popitem(last=False)
        return out


# =============================================================================
# Measures of a solution
# =============================================================================
def rms(x):
    return float(np.sqrt(np.mean(np.square(x))))


def describe(sol, y, truth_k, events_mj):
    """Events, structure, event-time errors against MuJoCo and misfits of a forward solve."""
    out = dict(ok=bool(sol["ok"]), error=sol["error"])
    if not sol["ok"]:
        return out
    taus = [te for te, _ in sol["events"]]
    out.update(n_events=len(taus), n_breakaways=int(sum(g == "breakaway" for g in sol["guards"])),
               exits="exit" in sol["guards"], modes="".join(sol["modes"]),
               events=[[te, g] for te, g in sol["events"]],
               event_errors=pm.event_errors(sol["guards"], taus, events_mj),
               rms_over_noise=rms(sol["delta"] - y) / NOISE,
               rms_truth_over_noise=rms(sol["delta"] - truth_k) / NOISE)
    return out


def compare_solutions(a, b, y):
    """stick_exact vs reference solve (dicts of Forward.solve)."""
    if not (a["ok"] and b["ok"]):
        return dict(both_ok=False, ok_stick_exact=bool(a["ok"]), ok_reference=bool(b["ok"]),
                    error_stick_exact=a["error"], error_reference=b["error"])
    same = tuple(a["guards"]) == tuple(b["guards"])
    ta, tb = np.array([e[0] for e in a["events"]]), np.array([e[0] for e in b["events"]])
    return dict(both_ok=True, same_guards=bool(same), n_events=len(ta),
                max_abs_dtau=float(np.max(np.abs(ta - tb))) if same and len(ta) else (0.0 if same else None),
                max_abs_ddelta=float(np.max(np.abs(a["delta"] - b["delta"]))),
                rms_over_noise_stick_exact=rms(a["delta"] - y) / NOISE,
                rms_over_noise_reference=rms(b["delta"] - y) / NOISE)


# =============================================================================
# Least squares
# =============================================================================
def run_ls(fwd, y, x0, label, seed, truth_k, events_mj, max_nfev=None):
    """One least-squares run from x0 (module docstring); the path is the accepted iterate
    after every iteration, as (mu_s, mu_k, rms/noise)."""
    K = len(y)
    c0 = fwd.counters()
    wall0 = time.perf_counter()
    rec = dict(label=label, seed=seed, start=[float(x0[0]), float(x0[1])], solver=fwd.solver)
    s0 = fwd.solve(x0)
    rec["start_solution"] = describe(s0, y, truth_k, events_mj)
    if not s0["ok"]:
        rec.update(feasible_start=False, mu=None, status=None,
                   message="start not feasible -- " + str(s0["error"]), seconds=time.perf_counter() - wall0)
        log(f"  {label:14s} seed {seed}: start ({x0[0]:.4f}, {x0[1]:.4f}) infeasible ({s0['error']})")
        return rec
    path = [[float(x0[0]), float(x0[1]), rms(s0["delta"] - y) / NOISE]]

    def fun(mu):
        s = fwd.solve(mu)
        return (s["delta"] - y) / NOISE if s["ok"] else np.full(K, np.nan)

    def callback(intermediate_result):
        x = intermediate_result.x
        path.append([float(x[0]), float(x[1]), math.sqrt(2.0 * float(intermediate_result.cost) / K)])
        if time.perf_counter() - wall0 > MAX_RUN_SECONDS:      # safety net on a shared machine (status -2)
            raise StopIteration

    opts = dict(LS_OPTIONS)
    if max_nfev is not None:
        opts["max_nfev"] = max_nfev
    try:
        res = least_squares(fun, np.asarray(x0, dtype=float), bounds=(LB, UB), callback=callback, **opts)
    except (ValueError, np.linalg.LinAlgError) as e:    # e.g. a NaN Jacobian next to the Zeno region
        c1 = fwd.counters()
        x = np.array(path[-1][:2])
        sol = fwd.solve(x)
        rec.update(feasible_start=True, mu=x.tolist(), rms_over_noise=path[-1][2], status=None, success=False,
                   message=f"least_squares stopped with {type(e).__name__}: {e} (mu = last accepted iterate)",
                   n_solves=c1["n_solves"] - c0["n_solves"], n_failed_solves=c1["n_failed"] - c0["n_failed"],
                   n_infeasible_points=c1["n_infeasible"] - c0["n_infeasible"],
                   solver_seconds=c1["seconds"] - c0["seconds"], seconds=time.perf_counter() - wall0,
                   solution=describe(sol, y, truth_k, events_mj), path=path,
                   mu_rel_err_vs_mujoco=[abs(float(x[q]) - MU_TRUE[q]) / MU_TRUE[q] for q in (0, 1)])
        log(f"  {label:14s} seed {seed}: ({x0[0]:.4f}, {x0[1]:.4f}) STOPPED: {rec['message']}")
        return rec
    c1 = fwd.counters()
    sol = fwd.solve(res.x)
    message = str(res.message) + (f" (time cap of {MAX_RUN_SECONDS:g} s per run)" if res.status == -2 else "")
    rec.update(feasible_start=True, mu=[float(res.x[0]), float(res.x[1])], cost=float(res.cost),
               rms_over_noise=math.sqrt(2.0 * float(res.cost) / K), status=int(res.status), message=message,
               success=bool(res.success), nfev=int(res.nfev), njev=int(res.njev),
               n_solves=c1["n_solves"] - c0["n_solves"], n_failed_solves=c1["n_failed"] - c0["n_failed"],
               n_infeasible_points=c1["n_infeasible"] - c0["n_infeasible"],
               solver_seconds=c1["seconds"] - c0["seconds"], seconds=time.perf_counter() - wall0,
               optimality=float(res.optimality), active_mask=[int(a) for a in res.active_mask],
               gauss_newton=gauss_newton(np.asarray(res.jac, dtype=float)),
               solution=describe(sol, y, truth_k, events_mj), path=path,
               mu_rel_err_vs_mujoco=[abs(float(res.x[q]) - MU_TRUE[q]) / MU_TRUE[q] for q in (0, 1)])
    d = rec["solution"]
    ee = d.get("event_errors", {}) or {}
    log(f"  {label:14s} seed {seed}: ({x0[0]:.4f}, {x0[1]:.4f}) -> ({res.x[0]:.6f}, {res.x[1]:.6f}) "
        f"rms/noise {rec['rms_over_noise']:.4f}  {d.get('modes')}  "
        f"max|event err| {('%.2e s' % ee['max_abs']) if ee.get('match') else 'n/a (other structure)'}  "
        f"status {res.status} nfev {res.nfev} njev {res.njev} solves {rec['n_solves']} {rec['seconds']:.0f}s")
    return rec


def gauss_newton(J):
    """Linearized statistics at an end point from the Jacobian of the residuals (in units of
    the noise): covariance of mu (J^T J)^-1 for unit-variance noise, eigen-directions of J^T J."""
    J = np.asarray(J, dtype=float)
    if not np.all(np.isfinite(J)):
        return None
    JTJ = J.T @ J
    w, V = np.linalg.eigh(JTJ)
    if w[0] <= 0:
        return dict(eig_JTJ=w.tolist(), singular=True)
    cov = np.linalg.inv(JTJ)
    v0 = V[:, 0] * (1.0 if V[0, 0] >= 0 else -1.0)
    return dict(std_mu=np.sqrt(np.diag(cov)).tolist(), corr=float(cov[0, 1] / math.sqrt(cov[0, 0] * cov[1, 1])),
                eig_JTJ=w.tolist(), cond_JTJ=float(w[-1] / w[0]), valley_direction=v0.tolist(),
                note="covariance for unit-variance residuals (the residuals are in units of the noise); "
                     "valley_direction = eigenvector (mu_s, mu_k) of the smallest eigenvalue of J^T J")


def reference_check(ffam, t, y, mu, sol_se):
    """Re-evaluate an end point with pm.reference_solution itself."""
    t0 = time.perf_counter()
    fr = Forward(ffam, t, solver="reference")
    sr = fr.solve(mu, cache=False)
    out = compare_solutions(sol_se, sr, y)
    out["seconds_reference_solve"] = time.perf_counter() - t0
    return out


def cluster_endpoints(runs, tol=1e-5):
    """Distinct end points (|mu - mu'|_inf < tol) of a list of runs."""
    groups = []
    for r in runs:
        if r.get("mu") is None:
            continue
        for g in groups:
            if max(abs(r["mu"][0] - g["mu"][0]), abs(r["mu"][1] - g["mu"][1])) < tol:
                g["labels"].append(r["label"])
                break
        else:
            groups.append(dict(mu=r["mu"], rms_over_noise=r["rms_over_noise"], modes=r["solution"].get("modes"),
                               labels=[r["label"]]))
    return sorted(groups, key=lambda g: g["rms_over_noise"])


# =============================================================================
# Maps
# =============================================================================
def evaluate_points(fwd, pts, Y, truth_k, events_mj, label=""):
    """Misfits (seeds = rows of Y) and structure at the points pts [(mu_s, mu_k), ...]."""
    n = len(pts)
    out = dict(rms=np.full((len(Y), n), np.nan), rms_truth=np.full(n, np.nan),
               ok=np.zeros(n, bool), zeno=np.zeros(n, bool), failed=np.zeros(n, bool),
               n_events=np.full(n, -1, int), n_breakaways=np.full(n, -1, int),
               exits=np.zeros(n, bool), match=np.zeros(n, bool),
               event_err=np.full((n, len(events_mj)), np.nan), max_abs_event_err=np.full(n, np.nan),
               modes=np.full(n, "", dtype=f"<U{2 * MAX_EVENTS + 4}"), seconds=np.zeros(n))
    t_start = time.perf_counter()
    for q, (a, b) in enumerate(pts):
        s0 = time.perf_counter()
        s = fwd.solve((a, b), cache=False)
        out["seconds"][q] = time.perf_counter() - s0
        if not feasible((a, b)):
            out["zeno"][q] = True
            continue
        if not s["ok"]:
            out["failed"][q] = True
            continue
        out["ok"][q] = True
        out["rms"][:, q] = np.sqrt(np.mean((s["delta"][None, :] - Y) ** 2, axis=1)) / NOISE
        out["rms_truth"][q] = rms(s["delta"] - truth_k) / NOISE
        out["n_events"][q] = len(s["events"])
        out["n_breakaways"][q] = sum(g == "breakaway" for g in s["guards"])
        out["exits"][q] = "exit" in s["guards"]
        out["modes"][q] = "".join(s["modes"])
        e = pm.event_errors(s["guards"], [te for te, _ in s["events"]], events_mj)
        if e["match"]:
            out["match"][q] = True
            out["event_err"][q] = e["per_event"]
            out["max_abs_event_err"][q] = e["max_abs"]
    log(f"  {label}: {n} points in {time.perf_counter() - t_start:.0f}s "
        f"(zeno {int(out['zeno'].sum())}, failed {int(out['failed'].sum())})")
    return out


def misfit_map(fwd, ms, mk, Y, truth_k, events_mj, label=""):
    """evaluate_points on the grid ms x mk; arrays indexed [i_mu_s, j_mu_k] (rms: [seed, i, j])."""
    ev = evaluate_points(fwd, [(a, b) for a in ms for b in mk], Y, truth_k, events_mj, label=f"map {label}")
    shape = (len(ms), len(mk))
    out = dict(mu_s=np.asarray(ms, float), mu_k=np.asarray(mk, float))
    for key, val in ev.items():
        if key == "rms":
            out[key] = val.reshape((val.shape[0],) + shape)
        elif val.ndim == 2:
            out[key] = val.reshape(shape + (val.shape[1],))
        else:
            out[key] = val.reshape(shape)
    return out


def grid_local_minima(R):
    """Strict local minima of a 2-D array among its valid (finite) 8 neighbours."""
    n, m = R.shape
    found = []
    for i in range(n):
        for j in range(m):
            r = R[i, j]
            if not np.isfinite(r):
                continue
            nb = [R[a, b] for a in range(max(i - 1, 0), min(i + 2, n)) for b in range(max(j - 1, 0), min(j + 2, m))
                  if (a, b) != (i, j) and np.isfinite(R[a, b])]
            if nb and r < min(nb):
                found.append((i, j))
    return found


def map_summary(mp, seed_index=0, n_list=12):
    R = mp["rms"][seed_index]
    ms, mk = mp["mu_s"], mp["mu_k"]
    out = dict(shape=list(R.shape), mu_s_range=[float(ms[0]), float(ms[-1])], mu_k_range=[float(mk[0]), float(mk[-1])],
               n_points=int(R.size), n_zeno=int(mp["zeno"].sum()), n_failed=int(mp["failed"].sum()),
               n_ok=int(mp["ok"].sum()), n_mujoco_structure=int(mp["match"].sum()),
               n_distinct_mode_sequences=int(len(set(mp["modes"][mp["ok"]].tolist()))),
               n_breakaways_range=([int(mp["n_breakaways"][mp["ok"]].min()), int(mp["n_breakaways"][mp["ok"]].max())]
                                   if mp["ok"].any() else None),
               seconds=float(mp["seconds"].sum()))
    if np.isfinite(R).any():
        i, j = np.unravel_index(np.nanargmin(R), R.shape)
        out["min"] = dict(rms_over_noise=float(R[i, j]), mu=[float(ms[i]), float(mk[j])], modes=str(mp["modes"][i, j]),
                          max_abs_event_err=(float(mp["max_abs_event_err"][i, j])
                                             if np.isfinite(mp["max_abs_event_err"][i, j]) else None),
                          rms_truth_over_noise=float(mp["rms_truth"][i, j]),
                          min_over_seeds=[float(np.nanmin(mp["rms"][s])) for s in range(mp["rms"].shape[0])])
        loc = grid_local_minima(R)
        out["n_grid_local_minima"] = len(loc)
        loc.sort(key=lambda ij: R[ij])
        out["grid_local_minima"] = [dict(mu=[float(ms[a]), float(mk[b])], rms_over_noise=float(R[a, b]),
                                         modes=str(mp["modes"][a, b])) for a, b in loc[:n_list]]
        out["fraction_below"] = {str(c): float(np.mean(R[np.isfinite(R)] <= c)) for c in (1.5, 2, 5, 10, 20, 50)}
    return out


def profile_summary(pf, seed_index=0):
    """A 1-D profile mu(x) = origin + x * direction: minimum, the interval around it with
    rms/noise <= RMS_TOL, 2 and 5, the structure changes and the largest jump between
    neighbouring points."""
    R = pf["rms"][seed_index]
    x = pf["x"]
    out = dict(n=int(len(x)), x_range=[float(x[0]), float(x[-1])], step=float(x[1] - x[0]) if len(x) > 1 else None,
               origin=[float(v) for v in pf["origin"]], direction=[float(v) for v in pf["direction"]],
               parameter=pf["parameter"])
    if np.isfinite(R).any():
        k = int(np.nanargmin(R))
        out["min"] = dict(x=float(x[k]), mu=[float(v) for v in pf["mu"][k]], rms_over_noise=float(R[k]),
                          modes=str(pf["modes"][k]))
        for c in (RMS_TOL, 2.0, 5.0):
            lo = hi = k
            while lo - 1 >= 0 and np.isfinite(R[lo - 1]) and R[lo - 1] <= c:
                lo -= 1
            while hi + 1 < len(R) and np.isfinite(R[hi + 1]) and R[hi + 1] <= c:
                hi += 1
            out[f"interval_rms_le_{c:g}"] = ([float(x[lo]), float(x[hi]), float(x[hi] - x[lo])]
                                            if R[k] <= c else None)
        dR = np.abs(np.diff(R))
        if np.isfinite(dR).any():
            q = int(np.nanargmax(dR))
            out["largest_jump"] = dict(between=[float(x[q]), float(x[q + 1])], d_rms_over_noise=float(dR[q]),
                                       modes=[str(pf["modes"][q]), str(pf["modes"][q + 1])])
        changes = [[float(x[q]), float(x[q + 1]), str(pf["modes"][q]), str(pf["modes"][q + 1])]
                   for q in range(len(x) - 1) if pf["modes"][q] != pf["modes"][q + 1]]
        out["structure_changes"] = changes
    return out


# =============================================================================
# Driver
# =============================================================================
def clean(o):
    """JSON-safe copy: numpy -> python, NaN/inf -> None, tuples -> lists."""
    if isinstance(o, dict):
        return {str(k): clean(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [clean(v) for v in o]
    if isinstance(o, np.ndarray):
        return clean(o.tolist())
    if isinstance(o, (np.bool_,)):
        return bool(o)
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, (float, np.floating)):
        return float(o) if math.isfinite(o) else None
    return o


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--smoke", action="store_true", help="tiny grids and evaluation caps (pipeline test)")
    parser.add_argument("--outdir", default=RESULTS, help="directory of the outputs (default: results/)")
    args = parser.parse_args()
    maps_cfg, zoom_cfg, prof_cfg, n_random = MAPS, ZOOM, PROFILES, N_RANDOM_CHECK
    max_nfev = None
    if args.smoke:
        maps_cfg, zoom_cfg, prof_cfg = SMOKE["MAPS"], SMOKE["ZOOM"], SMOKE["PROFILES"]
        n_random, max_nfev = SMOKE["N_RANDOM_CHECK"], SMOKE["max_nfev"]
    tag = "_smoke" if args.smoke else ""
    json_path = os.path.join(args.outdir, f"{NAME}{tag}.json")
    npz_path = os.path.join(args.outdir, f"{NAME}_map{tag}.npz")
    wall0 = time.perf_counter()
    stage_seconds = {}

    # ---------------------------------------------------------------- data
    meas = {s: pm.measurements(seed=s) for s in SEEDS}
    t = meas[0]["t"]
    truth_k = meas[0]["truth"]["delta"][::pm.EVERY]
    assert np.array_equal(meas[0]["truth"]["t"][::pm.EVERY], t)
    events_mj = meas[0]["events"]
    Y = np.stack([meas[s]["y"][:, 0] for s in SEEDS])
    fam0 = pm.PinExtraction()
    ffam = FastPinExtraction()
    fwd = Forward(ffam, t, solver="stick_exact")
    out = dict(study=NAME, script=os.path.basename(__file__), smoke=args.smoke, environment=environment(),
               scipy=scipy.__version__,
               description="output-error least squares for mu = (mu_s, mu_k) of the pin extraction with the "
                           "event-driven solution of the hybrid model (pin_model.reference_solution); reference "
                           "estimator analogous to the ball's least squares with the exact solution",
               settings=dict(seeds=list(SEEDS), noise=NOISE, K=int(len(t)), T=pm.T_WINDOW, mu_box=[list(b) for b in pm.MU_BOX],
                             mu_mujoco=list(MU_TRUE), mujoco_events=events_mj, residual="(delta(t_k; mu) - y_k) / noise",
                             least_squares=dict(LS_OPTIONS, bounds=[LB.tolist(), UB.tolist()],
                                                max_nfev_used=max_nfev if max_nfev is not None else "scipy default 100*n = 200",
                                                max_run_seconds=MAX_RUN_SECONDS,
                                                diff_step="scipy default (2-point: sqrt(eps) * max(1, |mu|))"),
                             starts=dict(centre=list(START_CENTRE), earlier_paper=list(START_EARLIER),
                                         near=[list(s) for s in STARTS_NEAR],
                                         grid=dict(mu_s=list(GRID_MU_S), mu_k=list(GRID_MU_K),
                                                   rule="centres of the cells of a 4 x 4 partition of M")),
                             feasible_set="mu_k < mu_s (otherwise no execution beyond the first breakaway: Zeno)",
                             max_events=MAX_EVENTS,
                             reference_solution=dict(method="DOP853", rtol=1e-11, atol=[1e-14, 1e-12], max_step=2.5e-4),
                             maps={k: dict(mu_s=list(v[0]), mu_k=list(v[1])) for k, v in maps_cfg.items()},
                             zoom=zoom_cfg, profiles=prof_cfg, rms_tol=RMS_TOL))
    out["data"] = dict(realized_noise_rms_over_noise={str(s): rms(Y[q] - truth_k) / NOISE for q, s in enumerate(SEEDS)},
                       note="rms of y_k - delta_MuJoCo(t_k) / noise: the misfit of the MuJoCo deflection itself")
    log(f"data: K = {len(t)}, realized noise rms / noise {out['data']['realized_noise_rms_over_noise']}")

    # ---------------------------------------------------------------- checks of the solvers
    t_stage = time.perf_counter()
    checks = dict(fast_family_identical=[], stick_exact_vs_reference=[])
    for mu in (MU_TRUE, START_CENTRE, (0.6123, 0.4567))[: (1 if args.smoke else 3)]:
        a0 = time.perf_counter()
        ra = pm.reference_solution(mu, t, fam=fam0)
        a1 = time.perf_counter()
        rb = pm.reference_solution(mu, t, fam=ffam)
        a2 = time.perf_counter()
        same = (np.array_equal(ra["delta"], rb["delta"]) and np.array_equal(ra["v"], rb["v"])
                and np.array_equal(ra["taus"], rb["taus"]) and ra["guards"] == rb["guards"])
        checks["fast_family_identical"].append(dict(mu=list(mu), bitwise_identical=bool(same),
                                                    seconds_PinExtraction=a1 - a0, seconds_FastPinExtraction=a2 - a1))
        log(f"check FastPinExtraction at {mu}: bitwise identical {same} ({a1 - a0:.2f}s vs {a2 - a1:.2f}s)")
    rng = np.random.default_rng(0)
    pts = [MU_TRUE, (0.4515, 0.302), START_CENTRE, START_EARLIER, *STARTS_NEAR]
    pts += [(a, b) for a in GRID_MU_S for b in GRID_MU_K if feasible((a, b))]
    while len(pts) < 6 + 12 + n_random:
        p = tuple(float(x) for x in rng.uniform(LB, UB))
        if feasible(p):
            pts.append(p)
    pts += [(0.32, 0.325), (0.5, 0.55)]                    # infeasible: what the solvers do there
    if args.smoke:
        pts = pts[:3] + pts[-1:]
    fref = Forward(ffam, t, solver="reference")
    for mu in pts:
        a0 = time.perf_counter()
        se = fwd.solve(mu, cache=False) if feasible(mu) else None
        a1 = time.perf_counter()
        if feasible(mu):
            rf = fref.solve(mu, cache=False)
            row = dict(mu=list(mu), **compare_solutions(se, rf, Y[0]), seconds_stick_exact=a1 - a0,
                       seconds_reference=time.perf_counter() - a1)
            if rf["ok"]:
                row["reference"] = describe(rf, Y[0], truth_k, events_mj)
        else:                                               # raw behaviour of both solvers (not used)
            raw = {}
            for name, fn in (("reference", lambda m: pm.reference_solution(m, t, fam=ffam)),
                             ("stick_exact", lambda m: stick_exact_solution(m, t, ffam))):
                try:
                    r = fn(mu)
                    raw[name] = dict(n_events=len(r["events"]), first_events=[[a, b] for a, b in r["events"][:4]])
                except RuntimeError as e:
                    raw[name] = dict(error=str(e))
            row = dict(mu=list(mu), infeasible=True, raw=raw)
        checks["stick_exact_vs_reference"].append(row)
        log(f"check stick_exact vs reference at ({mu[0]:.4f}, {mu[1]:.4f}): "
            + (f"same guards {row.get('same_guards')} max|dtau| {row.get('max_abs_dtau')} max|ddelta| "
               f"{row.get('max_abs_ddelta')} rms/noise {row.get('rms_over_noise_reference')}"
               if not row.get("infeasible") else f"infeasible, raw {row['raw']}"))
    ok_rows = [r for r in checks["stick_exact_vs_reference"] if r.get("both_ok")]
    checks["stick_exact_summary"] = dict(
        n_points=len(ok_rows), all_same_guards=all(r["same_guards"] for r in ok_rows),
        max_abs_dtau=max((r["max_abs_dtau"] for r in ok_rows if r["max_abs_dtau"] is not None), default=None),
        max_abs_ddelta=max((r["max_abs_ddelta"] for r in ok_rows), default=None),
        max_abs_drms_over_noise=max((abs(r["rms_over_noise_stick_exact"] - r["rms_over_noise_reference"])
                                     for r in ok_rows), default=None),
        mean_seconds_stick_exact=float(np.mean([r["seconds_stick_exact"] for r in ok_rows])) if ok_rows else None,
        mean_seconds_reference=float(np.mean([r["seconds_reference"] for r in ok_rows])) if ok_rows else None,
        n_failed_both=sum(1 for r in checks["stick_exact_vs_reference"]
                          if not r.get("infeasible") and not r.get("both_ok") and not r.get("ok_stick_exact")
                          and not r.get("ok_reference")),
        n_disagree_ok=sum(1 for r in checks["stick_exact_vs_reference"]
                          if not r.get("infeasible") and not r.get("both_ok")
                          and (r.get("ok_stick_exact") != r.get("ok_reference"))))
    out["checks"] = checks
    log("solver check summary:", checks["stick_exact_summary"])
    ref_points = {}
    for r in checks["stick_exact_vs_reference"]:
        if r.get("reference") and tuple(r["mu"]) in (tuple(MU_TRUE), (0.4515, 0.302)):
            ref_points[f"{r['mu'][0]}, {r['mu'][1]}"] = r["reference"]
    out["reference_points"] = ref_points
    stage_seconds["checks"] = time.perf_counter() - t_stage
    save_json(clean(out), json_path)

    # ---------------------------------------------------------------- least squares, seed 0, all starts
    t_stage = time.perf_counter()
    starts0 = ([("centre", START_CENTRE), ("earlier_paper", START_EARLIER)]
               + [(f"grid_s{i}_k{j}", (a, b)) for i, a in enumerate(GRID_MU_S) for j, b in enumerate(GRID_MU_K)]
               + [("near_1", STARTS_NEAR[0]), ("near_2", STARTS_NEAR[1])])
    if args.smoke:
        starts0 = [starts0[0], starts0[-1], ("grid_s0_k1", (GRID_MU_S[0], GRID_MU_K[1]))]
    log(f"least squares, seed 0, {len(starts0)} starts")
    runs = []
    for label, x0 in starts0:
        runs.append(run_ls(fwd, Y[0], x0, label, 0, truth_k, events_mj, max_nfev=max_nfev))
    stage_seconds["ls_seed0"] = time.perf_counter() - t_stage

    # ---------------------------------------------------------------- seeds 1-4, the starts that matter
    t_stage = time.perf_counter()
    named = [("centre", START_CENTRE), ("earlier_paper", START_EARLIER), ("near_1", STARTS_NEAR[0]),
             ("near_2", STARTS_NEAR[1])]
    seeds_other = SEEDS[1:] if not args.smoke else SEEDS[1:2]
    if args.smoke:
        named = named[:1]
    log(f"least squares, seeds {list(seeds_other)}, starts {[n for n, _ in named]}")
    for s in seeds_other:
        for label, x0 in named:
            runs.append(run_ls(fwd, Y[s], x0, label, s, truth_k, events_mj, max_nfev=max_nfev))
    stage_seconds["ls_seeds_1_4"] = time.perf_counter() - t_stage

    # ---------------------------------------------------------------- end points with reference_solution
    t_stage = time.perf_counter()
    for r in runs:
        if r.get("mu") is not None:
            se = fwd.solve(r["mu"])
            r["reference_check"] = reference_check(ffam, t, Y[r["seed"]], r["mu"], se)
    bad = [r["label"] + f"/seed{r['seed']}" for r in runs
           if r.get("reference_check") and not (r["reference_check"].get("both_ok") and r["reference_check"]["same_guards"])]
    log(f"end points re-evaluated with reference_solution ({time.perf_counter() - t_stage:.0f}s); "
        f"disagreements: {bad or 'none'}; max |drms/noise| "
        f"{max((abs(r['reference_check']['rms_over_noise_stick_exact'] - r['reference_check']['rms_over_noise_reference']) for r in runs if r.get('reference_check', {}).get('both_ok')), default=None)}")
    stage_seconds["reference_checks"] = time.perf_counter() - t_stage
    out["runs"] = runs
    save_json(clean(out), json_path)

    # ---------------------------------------------------------------- the centre start with reference_solution
    t_stage = time.perf_counter()
    log("least squares from the centre, seed 0, with reference_solution throughout")
    fref_ls = Forward(ffam, t, solver="reference")
    rr = run_ls(fref_ls, Y[0], START_CENTRE, "centre", 0, truth_k, events_mj, max_nfev=max_nfev)
    se_run = next(r for r in runs if r["label"] == "centre" and r["seed"] == 0)
    if rr.get("mu") is not None and se_run.get("mu") is not None:
        rr["vs_stick_exact_run"] = dict(abs_dmu=[abs(rr["mu"][q] - se_run["mu"][q]) for q in (0, 1)],
                                        d_rms_over_noise=rr["rms_over_noise"] - se_run["rms_over_noise"])
    out["run_reference_solver"] = rr
    stage_seconds["ls_reference_solver"] = time.perf_counter() - t_stage
    save_json(clean(out), json_path)

    # ---------------------------------------------------------------- summaries of the runs
    runs0 = [r for r in runs if r["seed"] == 0]
    best0 = min((r for r in runs0 if r.get("mu") is not None), key=lambda r: r["rms_over_noise"])
    mu_best = np.array(best0["mu"])
    groups0 = cluster_endpoints(runs0)
    summ = dict(seed0_best=dict(label=best0["label"], mu=best0["mu"], rms_over_noise=best0["rms_over_noise"],
                                modes=best0["solution"].get("modes"), event_errors=best0["solution"].get("event_errors"),
                                rms_truth_over_noise=best0["solution"].get("rms_truth_over_noise"),
                                gauss_newton=best0.get("gauss_newton")),
                seed0_distinct_end_points=groups0,
                seed0_n_starts=len(runs0), seed0_n_infeasible_starts=sum(1 for r in runs0 if not r["feasible_start"]),
                seed0_n_reaching_best=sum(1 for r in runs0 if r.get("mu") is not None
                                          and max(abs(r["mu"][0] - mu_best[0]), abs(r["mu"][1] - mu_best[1])) < 1e-5))
    per_start = {}
    for label, _ in named:
        rs = [r for r in runs if r["label"] == label and r.get("mu") is not None]
        if not rs:
            continue
        mus = np.array([r["mu"] for r in rs])
        per_start[label] = dict(seeds=[r["seed"] for r in rs], mu=mus.tolist(),
                                rms_over_noise=[r["rms_over_noise"] for r in rs],
                                modes=[r["solution"].get("modes") for r in rs],
                                max_abs_event_err=[(r["solution"].get("event_errors") or {}).get("max_abs") for r in rs],
                                acceptable=[bool(r["rms_over_noise"] <= RMS_TOL
                                                 and (r["solution"].get("event_errors") or {}).get("match", False))
                                            for r in rs],
                                mu_mean=mus.mean(0).tolist(), mu_std=(mus.std(0, ddof=1).tolist() if len(rs) > 1 else None),
                                n_solves=[r["n_solves"] for r in rs], seconds=[r["seconds"] for r in rs])
    summ["by_start_over_seeds"] = per_start
    out["runs_summary"] = summ
    log(f"seed 0 best: {best0['label']} mu = {best0['mu']} rms/noise {best0['rms_over_noise']:.4f}; "
        f"{summ['seed0_n_reaching_best']} of {len(runs0)} starts reach it; {len(groups0)} distinct end points")

    # ---------------------------------------------------------------- maps
    t_stage = time.perf_counter()
    npz = {}
    maps_out = {}
    grids = {k: (np.linspace(*v[0]), np.linspace(*v[1])) for k, v in maps_cfg.items()}
    grids["zoom"] = (np.linspace(mu_best[0] - zoom_cfg["half"][0], mu_best[0] + zoom_cfg["half"][0], zoom_cfg["n"][0]),
                     np.linspace(mu_best[1] - zoom_cfg["half"][1], mu_best[1] + zoom_cfg["half"][1], zoom_cfg["n"][1]))
    for name, (ms, mk) in grids.items():
        mp = misfit_map(fwd, ms, mk, Y, truth_k, events_mj, label=name)
        maps_out[name] = map_summary(mp)
        for key, val in mp.items():
            npz[f"{name}_{key}"] = val
        log(f"  {name}: min rms/noise {maps_out[name].get('min')} ; grid local minima "
            f"{maps_out[name].get('n_grid_local_minima')}")
        out["maps"] = maps_out
        save_json(clean(out), json_path)
    gn = best0.get("gauss_newton") or {}
    for name, cfg in prof_cfg.items():
        if cfg["direction"] == "valley":
            if not gn.get("valley_direction"):
                log(f"  {name}: skipped (no Gauss-Newton direction at the minimum)")
                continue
            direction = np.array(gn["valley_direction"], dtype=float)
            parameter = "x = signed distance along the soft eigenvector of J^T J at the seed-0 minimum"
        else:
            direction = np.array(cfg["direction"], dtype=float)
            parameter = "x = mu_s - mu_s(LS)" if direction[0] else "x = mu_k - mu_k(LS)"
        x = np.linspace(-cfg["half"], cfg["half"], cfg["n"])
        mus = mu_best[None, :] + x[:, None] * direction[None, :]
        pf = dict(x=x, origin=mu_best, direction=direction, parameter=parameter, mu=mus,
                  **evaluate_points(fwd, [tuple(m) for m in mus], Y, truth_k, events_mj, label=f"profile {name}"))
        maps_out[name] = profile_summary(pf)
        for key, val in pf.items():
            if key != "parameter":
                npz[f"{name}_{key}"] = np.asarray(val)
        log(f"  {name}: {maps_out[name].get('min')}; rms/noise <= {RMS_TOL:g} over "
            f"{maps_out[name].get(f'interval_rms_le_{RMS_TOL:g}')}")
        out["maps"] = maps_out
    npz["seeds"] = np.array(SEEDS)
    npz["noise"] = np.array(NOISE)
    npz["mu_mujoco"] = np.array(MU_TRUE)
    npz["mu_ls_seed0"] = mu_best
    npz["mujoco_event_times"] = np.array([te for te, _ in events_mj])
    for r in runs0:
        if r.get("path"):
            npz[f"path_seed0_{r['label']}"] = np.array(r["path"])
    os.makedirs(args.outdir, exist_ok=True)
    np.savez_compressed(npz_path, **npz)
    out["npz_arrays"] = dict(
        file=os.path.relpath(npz_path, CODE),
        maps="<name>_<array> for name in coarse, fine, zoom: mu_s (n_s,), mu_k (n_k,), rms (5 seeds, n_s, n_k) = rms "
             "misfit / noise, rms_truth (n_s, n_k) = rms(delta(t_k; mu) - delta_MuJoCo(t_k)) / noise, ok / zeno "
             "(mu_k >= mu_s, not solved) / failed (too many events), n_events, n_breakaways, exits, match (guard "
             "sequence = MuJoCo's), event_err (n_s, n_k, 8) [s] model - MuJoCo where match, max_abs_event_err, "
             "modes (mode sequence string), seconds",
        profiles="<name>_<array> for name in prof_s (along mu_s), prof_k (along mu_k), prof_valley (along the soft "
                 "eigenvector of J^T J): points mu = origin + x * direction with origin = mu_ls_seed0; x (n,), origin, "
                 "direction, mu (n, 2), rms (5, n), rms_truth, ok, zeno, failed, n_events, n_breakaways, exits, "
                 "match, event_err (n, 8), max_abs_event_err, modes, seconds",
        paths="path_seed0_<label> (n_iter + 1, 3): accepted iterates (mu_s, mu_k, rms/noise) of the seed-0 runs",
        other="seeds, noise, mu_mujoco, mu_ls_seed0, mujoco_event_times")
    stage_seconds["maps"] = time.perf_counter() - t_stage

    # ---------------------------------------------------------------- answers
    cen = next(r for r in runs0 if r["label"] == "centre")
    all_pts = [(r["rms_over_noise"], r["mu"], "least squares " + r["label"]) for r in runs0 if r.get("mu") is not None]
    for name in grids:
        mn = maps_out[name].get("min")
        if mn:
            all_pts.append((mn["rms_over_noise"], mn["mu"], f"map {name}"))
    for name in prof_cfg:
        mn = maps_out.get(name, {}).get("min")
        if mn:
            all_pts.append((mn["rms_over_noise"], mn["mu"], f"profile {name}"))
    smallest = min(all_pts, key=lambda p: p[0])
    cen_ok = bool(cen.get("mu") is not None and cen["rms_over_noise"] <= RMS_TOL
                  and (cen["solution"].get("event_errors") or {}).get("match", False))
    out["answers"] = dict(
        q1_centre_start_seed0=dict(finds_answer=cen_ok, mu=cen.get("mu"), rms_over_noise=cen.get("rms_over_noise"),
                                   modes=cen["solution"].get("modes"),
                                   max_abs_event_err=(cen["solution"].get("event_errors") or {}).get("max_abs"),
                                   mu_rel_err_vs_mujoco=cen.get("mu_rel_err_vs_mujoco"),
                                   criterion=f"rms/noise <= {RMS_TOL} and the guard sequence of MuJoCo"),
        q1_centre_start_all_seeds=per_start.get("centre"),
        q2_smallest_misfit_seed0=dict(rms_over_noise=smallest[0], mu=smallest[1], found_by=smallest[2],
                                      realized_noise_rms_over_noise=out["data"]["realized_noise_rms_over_noise"]["0"]),
        q3_diagnostics=dict(
            # area of {mu_k >= mu_s} in M (this box: lo_k <= lo_s and hi_k <= hi_s) over the area of M
            fraction_of_M_without_solution=float(0.5 * (UB[1] - LB[0]) ** 2 / ((UB[0] - LB[0]) * (UB[1] - LB[1]))),
            at_mujoco_mu=ref_points.get(f"{MU_TRUE[0]}, {MU_TRUE[1]}"),
            at_mu_0p4515_0p302=ref_points.get("0.4515, 0.302"),
            maps={name: {k: maps_out[name].get(k) for k in ("n_points", "n_zeno", "n_failed", "n_mujoco_structure",
                                                            "n_distinct_mode_sequences", "n_breakaways_range",
                                                            "n_grid_local_minima", "min", "fraction_below")}
                  for name in grids},
            profiles={name: {k: maps_out[name].get(k) for k in ("direction", "min", f"interval_rms_le_{RMS_TOL:g}",
                                                                "interval_rms_le_2", "interval_rms_le_5",
                                                                "largest_jump")} for name in prof_cfg if name in maps_out},
            seed0_distinct_end_points=len(groups0), seed0_n_reaching_best=summ["seed0_n_reaching_best"],
            seed0_gauss_newton_at_best=best0.get("gauss_newton")))
    stage_seconds["total"] = time.perf_counter() - wall0
    out["stage_seconds"] = stage_seconds
    out["forward_counters"] = fwd.counters()
    save_json(clean(out), json_path)
    log(f"saved {json_path} and {npz_path} ({stage_seconds['total']:.0f}s)")


if __name__ == "__main__":
    main()
