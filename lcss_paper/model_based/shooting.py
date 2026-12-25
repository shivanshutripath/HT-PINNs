#!/usr/bin/env python3
"""shooting.py - model-based baseline for the revision (Reviewers 7 and 8):
single shooting with event detection.

The known hybrid model H_theta is simulated forward from an initial state, with
each guard located inside the integration step, the mode switched and the reset
applied. theta and the initial state are fitted directly to the same
measurements as the HT-PINN. Every residual is divided by the same data scale
as in the HT-PINN's data term, so the normalized cost mean_k r_k^2 can be
compared with L_data of the HT-PINN.

  bouncing ball   closed-form event-driven solution in (h0, v0, e), g known.
                  (i)  local: least squares (TRF, 2-point finite-difference
                       Jacobian) from e = 0.5 (the HT-PINN's initial guess),
                       h0 = y at the earliest sample, v0 = 0;
                  (ii) global: the same from 15 values e0 in [0.3, 1]; keep the best.
  pin extraction  eq. (11) of the paper (= dapinn_pin.StickSlip), simulated with
                  fixed-step RK4 on the 4 kHz grid of the measured input U, U'
                  (dt = 0.25 ms, linear interpolation inside a step). Events are
                  located by linear interpolation of the guard inside the step,
                  the mode is switched, and the rest of the step is integrated in
                  the new mode. Resets are the identity, and v is set to 0 at an
                  arrest. Fits of (mu_s, mu_k, delta0):
                  (i)   least squares (TRF) from the HT-PINN's initial theta
                        (0.37, 0.24) and delta0 = y_1;
                  (ii)  Nelder-Mead from the same start;
                  (iii) grid over Theta (step 0.01) at delta0 = y_1, then least
                        squares from the best grid point.

  For mu_k >= mu_s, eq. (11) has no solution on [0, T]: at the breakaway, the
  slip mode K starts with v = 0 and m v' = (mu_s - mu_k) N <= 0, so the arrest
  guard holds at once, and S -> K -> S -> ... repeats at one instant (Zeno). The
  simulator then uses the limit of that chattering: the pin stays stuck until
  F - m g reaches max(mu_s, mu_k) N. For mu_s > mu_k, which includes the truth
  and every estimate, the simulator is exactly eq. (11).

Usage (inside lcss_paper/model_based; prefix KMP_DUPLICATE_LIB_OK=TRUE):
  python3 shooting.py ball                 # seeds 0, 1, 2: local and multistart
  python3 shooting.py pin-validate         # simulator at theta* against MuJoCo
  python3 shooting.py pin --methods ls nm grid --seeds 0 1 2
  python3 shooting.py landscape            # local minima and jumps of the seed-0 grid
  python3 shooting.py summary              # results/summary.json, comparison with the HT-PINN
  python3 shooting.py all
  Add --quick to any command for a tiny test configuration (writes results/quick/).

Writes one JSON per (example, seed, method) to results/ as soon as that run is
done, the grids as results/pin_grid_seed{s}.npz, and results/summary.json.
Only numpy/scipy are used; torch is imported only through dapinn_pin and
run_ball, for their data functions.
"""
import argparse
import json
import math
import os
import platform
import subprocess
import sys
import time
from pathlib import Path

for _var in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ.setdefault(_var, "1")
os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")

import numpy as np  # noqa: E402
import scipy  # noqa: E402
from scipy.optimize import least_squares, minimize  # noqa: E402

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent                      # lcss_paper
RESULTS = HERE / "results"
QUICK = False


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------
def out_dir():
    d = RESULTS / "quick" if QUICK else RESULTS
    d.mkdir(parents=True, exist_ok=True)
    return d


def to_json(obj):
    if isinstance(obj, dict):
        return {str(k): to_json(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [to_json(v) for v in obj]
    if isinstance(obj, np.ndarray):
        return to_json(obj.tolist())
    if isinstance(obj, np.bool_):
        return bool(obj)
    if isinstance(obj, np.integer):
        return int(obj)
    if isinstance(obj, (float, np.floating)):
        obj = float(obj)
        return obj if math.isfinite(obj) else None
    return obj


def save_json(name, obj):
    path = out_dir() / name
    with open(path, "w") as f:
        json.dump(to_json(obj), f, indent=1)
    print("saved", path, flush=True)
    return path


def environment():
    env = dict(python=sys.version.split()[0], numpy=np.__version__, scipy=scipy.__version__,
               platform=platform.platform(), machine=platform.machine())
    try:
        env["cpu"] = subprocess.run(["sysctl", "-n", "machdep.cpu.brand_string"], capture_output=True,
                                    text=True, timeout=5).stdout.strip()
    except Exception:  # noqa: BLE001
        env["cpu"] = platform.processor()
    try:
        env["load_average"] = list(os.getloadavg())
    except OSError:
        pass
    return env


class Timer:
    """Wall-clock and CPU time of the process (the machine may be shared)."""

    def __enter__(self):
        self.w0, self.c0 = time.perf_counter(), time.process_time()
        return self

    def __exit__(self, *exc):
        self.wall = time.perf_counter() - self.w0
        self.cpu = time.process_time() - self.c0


def rel_l2(a, b):
    return float(np.linalg.norm(np.asarray(a) - np.asarray(b)) / np.linalg.norm(b))


def sims_to_reach(trace, final_cost, rel=0.01):
    """Number of simulations after which the best cost so far is within `rel` of the final cost."""
    for n, c in trace:
        if c <= final_cost * (1 + rel):
            return int(n)
    return None


# =============================================================================
# Bouncing ball
# =============================================================================
G = 9.81
BALL = dict(T=2.5, sigma=0.01, e_true=0.8, h0_true=1.0, v0_true=0.0, seeds=[0, 1, 2],
            bounds=([0.0, -10.0, 0.3], [3.0, 10.0, 1.0]),            # (h0, v0, e)
            e_init=0.5, e_starts=np.linspace(0.3, 1.0, 15).tolist())


def ball_exact(t, h0, v0, e, T=2.5, v_rest=1e-9, max_impacts=100000):
    """Height, velocity and impact times of H_theta^ball from (h0, v0), in closed form.

    The loop of run_ball.exact, line for line, with the initial state and the
    restitution e as arguments (run_ball uses module constants). One addition:
    if the rebound speed drops below v_rest (impacts accumulating before T,
    which happens for e below about 0.7), the ball rests on the ground from
    then on (the Zeno point); `rest` reports that."""
    t = np.asarray(t, dtype=float)
    h, v, taus = np.zeros_like(t), np.zeros_like(t), []
    tj, hj, vj = 0.0, float(h0), float(v0)
    while True:
        tf = (vj + math.sqrt(vj ** 2 + 2 * G * hj)) / G      # time of flight
        m = (t >= tj) & (t <= tj + tf)
        s = t[m] - tj
        h[m], v[m] = hj + vj * s - G * s ** 2 / 2, vj - G * s
        if tj + tf > T:
            return h, v, np.array(taus), False
        taus.append(tj + tf)
        vj, hj, tj = -e * (vj - G * tf), 0.0, tj + tf
        if vj <= v_rest or len(taus) >= max_impacts:
            m = t > tj
            h[m], v[m] = 0.0, 0.0
            return h, v, np.array(taus), True


def ball_problem(seed):
    """The data of run_ball.make_data(seed), and checks that ball_exact is run_ball.exact."""
    sys.path.insert(0, str(ROOT / "bouncing_ball"))
    import run_ball as rb
    tk, yk = rb.make_data(seed)
    yk = yk[:, 0]
    t_fine = np.linspace(0, rb.T, 2001)
    h_ref, v_ref, tau_ref = rb.exact(t_fine)
    h_me, v_me, tau_me, _ = ball_exact(t_fine, rb.H0, rb.V0, rb.E_TRUE)
    assert np.array_equal(h_ref, h_me) and np.array_equal(v_ref, v_me) and np.array_equal(tau_ref, tau_me)
    rng = np.random.default_rng(seed)                     # make_data, replicated without torch
    tk2 = np.sort(rng.uniform(0, rb.T, rb.K))
    y2 = ball_exact(tk2, rb.H0, rb.V0, rb.E_TRUE)[0] + rng.normal(0, rb.SIGMA, rb.K)
    assert np.array_equal(tk, tk2) and np.array_equal(yk, y2)
    assert (rb.G, rb.T, rb.SIGMA, rb.E_TRUE) == (G, BALL["T"], BALL["sigma"], BALL["e_true"])
    return tk, yk, t_fine, h_ref, v_ref, tau_ref


def ball_least_squares(tk, yk, x0, counter, max_nfev=None):
    lb, ub = BALL["bounds"]

    def fun(p):
        counter[0] += 1
        return (ball_exact(tk, p[0], p[1], p[2])[0] - yk) / BALL["sigma"]

    return least_squares(fun, x0, jac="2-point", bounds=(lb, ub), method="trf", max_nfev=max_nfev)


def ball_report(p, tk, yk, t_fine, h_ref, v_ref, tau_ref):
    h0, v0, e = (float(x) for x in p)
    r = (ball_exact(tk, h0, v0, e)[0] - yk) / BALL["sigma"]
    hf, vf, taus, rest = ball_exact(t_fine, h0, v0, e)
    match = len(taus) == len(tau_ref)
    err = 1e3 * np.abs(taus - tau_ref) if match else None
    return dict(h0=h0, v0=v0, e=e, e_rel_error_pct=100 * abs(e - BALL["e_true"]) / BALL["e_true"],
                impacts=len(taus), zeno_rest=rest, impact_times=taus[:20],
                impact_time_error_ms=err, max_impact_time_error_ms=float(err.max()) if match else None,
                cost=float(np.mean(r ** 2)), rel_l2_h=rel_l2(hf, h_ref), rel_l2_v=rel_l2(vf, v_ref))


def run_ball(seeds):
    e_starts = BALL["e_starts"] if not QUICK else [0.3, 0.65, 1.0]
    max_nfev = None if not QUICK else 5
    for seed in seeds:
        tk, yk, t_fine, h_ref, v_ref, tau_ref = ball_problem(seed)
        h_first = float(min(max(yk[0], BALL["bounds"][0][0]), BALL["bounds"][1][0]))  # y at the earliest t_k
        out = dict(example="ball", seed=seed, environment=environment(),
                   settings=dict(BALL, quick=QUICK, residual="(h_sim(t_k) - y_k) / 0.01",
                                 cost="mean of squared residuals (comparable with the HT-PINN's L_data)",
                                 solver="scipy.optimize.least_squares(method='trf', jac='2-point', default tolerances)",
                                 n_sim="every evaluation of the closed-form solution, incl. the finite-difference Jacobian"),
                   true_impact_times=tau_ref, data=dict(K=len(tk), t_first=float(tk[0]), y_first=float(yk[0])))
        out["truth_cost"] = float(np.mean(((ball_exact(tk, 1.0, 0.0, 0.8)[0] - yk) / BALL["sigma"]) ** 2))
        # (i) local, from the HT-PINN's initial guess e = 0.5
        counter = [0]
        x0 = [h_first, 0.0, BALL["e_init"]]
        with Timer() as tm:
            res = ball_least_squares(tk, yk, x0, counter, max_nfev)
        out["local"] = dict(x0=x0, **ball_report(res.x, tk, yk, t_fine, h_ref, v_ref, tau_ref),
                            n_sim=counter[0], nfev=int(res.nfev), njev=int(res.njev) if res.njev is not None else None,
                            status=int(res.status), message=res.message, wall_s=tm.wall, cpu_s=tm.cpu)
        # (ii) global: multistart over e0
        counter, starts = [0], []
        with Timer() as tm:
            for e0 in e_starts:
                c0 = counter[0]
                res = ball_least_squares(tk, yk, [h_first, 0.0, e0], counter, max_nfev)
                r = res.fun
                starts.append(dict(e0=e0, h0=float(res.x[0]), v0=float(res.x[1]), e=float(res.x[2]),
                                   cost=float(np.mean(r ** 2)), n_sim=counter[0] - c0, status=int(res.status),
                                   impacts=len(ball_exact(t_fine, *res.x)[2])))
        best = min(starts, key=lambda s: s["cost"])
        out["global"] = dict(**ball_report([best["h0"], best["v0"], best["e"]], tk, yk, t_fine, h_ref, v_ref, tau_ref),
                             best_start_e0=best["e0"], n_starts=len(starts),
                             n_starts_within_1pct_of_best_cost=sum(s["cost"] <= 1.01 * best["cost"] for s in starts),
                             n_sim=counter[0], wall_s=tm.wall, cpu_s=tm.cpu, starts=starts)
        lo, gl = out["local"], out["global"]
        print(f"[ball seed {seed}] local: e = {lo['e']:.4f}, impacts {lo['impacts']}, cost {lo['cost']:.4g}, "
              f"{lo['n_sim']} sims | multistart: e = {gl['e']:.4f}, impacts {gl['impacts']}, max tau err "
              f"{gl['max_impact_time_error_ms']} ms, cost {gl['cost']:.4g}, {gl['n_sim']} sims, "
              f"{gl['n_starts_within_1pct_of_best_cost']}/{gl['n_starts']} starts at the best", flush=True)
        save_json(f"ball_seed{seed}.json", out)


# =============================================================================
# Pin extraction
# =============================================================================
S, K, R = 0, 1, 2
TO_MODE = {"breakaway": "K", "arrest": "S", "exit": "R"}
PIN = dict(y_scale=5e-5, theta0=(0.37, 0.24), theta_true=(0.45, 0.30), seeds=[0, 1, 2],
           bounds=([0.2, 0.1, -5e-3], [0.8, 0.6, 5e-3]),              # (mu_s, mu_k, delta0 [m])
           z_scale=[1.0, 1.0, 1e-3],              # the optimizers see (mu_s, mu_k, delta0 in mm)
           grid_step=0.01, nm_options=dict(maxiter=3000, maxfev=3000, xatol=1e-6, fatol=1e-6))


def _rk4(d, v, ua, um, ub, h, k, c, m, Fr):
    """One RK4 step of delta' = U' - v, m v' = k delta + c (U' - v) - Fr, with U'
    given at the start, middle and end of the step (Fr = mu_k N + m g in K, m g in R)."""
    k1d = ua - v
    k1v = (k * d + c * k1d - Fr) / m
    d2, v2 = d + 0.5 * h * k1d, v + 0.5 * h * k1v
    k2d = um - v2
    k2v = (k * d2 + c * k2d - Fr) / m
    d3, v3 = d + 0.5 * h * k2d, v + 0.5 * h * k2v
    k3d = um - v3
    k3v = (k * d3 + c * k3d - Fr) / m
    d4, v4 = d + h * k3d, v + h * k3v
    k4d = ub - v4
    k4v = (k * d4 + c * k4d - Fr) / m
    return (d + h / 6.0 * (k1d + 2.0 * k2d + 2.0 * k3d + k4d),
            v + h / 6.0 * (k1v + 2.0 * k2v + 2.0 * k3v + k4v))


def _arrest_fraction(a0, b0, a1, b1):
    """Arrest guard max(v, F - m g - mu_k N) <= 0 (a = v, b = net force), each part
    linearly interpolated over the step: the first fraction s in [0, 1] at which
    both parts are <= 0, or 2 if there is none or if the guard already held at s = 0."""
    if a0 <= 0.0 and b0 <= 0.0:
        return 2.0
    lo, hi = 0.0, 1.0
    for x0, x1 in ((a0, a1), (b0, b1)):
        if x0 <= 0.0:
            if x1 > 0.0:
                hi = min(hi, x0 / (x0 - x1))
        elif x1 <= 0.0:
            lo = max(lo, x0 / (x0 - x1))
        else:
            return 2.0
    return lo if lo <= hi else 2.0


class PinSimulator:
    """H_theta^pin of eq. (11) (= dapinn_pin.StickSlip), simulated forward.

    State xi = (delta, v), modes S (stick), K (slip), R (released), input U(t),
    U'(t) on the uniform 4 kHz grid t (linear interpolation inside a step):
      S: delta' = U'(t),  v = 0           guard S->K: mu_s N - (F - m g) <= 0
      K: delta' = U' - v, m v' = F - m g - mu_k N
                                          guard K->S: v <= 0 and F - m g - mu_k N <= 0 (v := 0)
                                          guard K->R: L - (U(t) - delta) <= 0
      R: delta' = U' - v, m v' = F - m g  (no guard)
    with F = k delta + c (U' - v). Fixed-step RK4, dt = grid spacing. A guard
    that changes sign inside a step is located by linear interpolation of its
    values at the two ends of the step; the state at the event is recomputed by
    an RK4 substep to the event time, the mode is switched, and the rest of the
    step is integrated in the new mode. In S, RK4 on delta' = U' (linear in t)
    is the exact integral, so a stick phase is computed on the whole grid at
    once (np.cumsum) and its breakaway step found with one vector comparison.
    For mu_k >= mu_s the breakaway threshold is max(mu_s, mu_k) N (see the module
    docstring)."""

    def __init__(self, t, U, Ud, const, max_events=5000):
        self.t = np.asarray(t, dtype=float)
        self.n = len(self.t)
        self.dt = float((self.t[-1] - self.t[0]) / (self.n - 1))
        if np.max(np.abs(np.diff(self.t) - self.dt)) > 1e-9:
            raise ValueError("the input grid must be uniform")
        self.U = np.asarray(U, dtype=float)
        self.Ud = np.asarray(Ud, dtype=float)
        self.m, self.k, self.c = float(const["pin_mass"]), float(const["puller_k"]), float(const["puller_c"])
        self.mg = float(const["pin_mass"] * const["g"])
        self.N, self.L = float(const["fit_normal"]), float(const["fit_length"])
        self.C = np.concatenate([[0.0], np.cumsum(0.5 * self.dt * (self.Ud[1:] + self.Ud[:-1]))])
        self._t, self._U, self._Ud = self.t.tolist(), self.U.tolist(), self.Ud.tolist()
        self.max_events = max_events
        self.n_calls = 0

    def simulate(self, mu_s, mu_k, delta0, v0=0.0, mode0=S, n0=0, stop_after=None):
        """Trajectory on the grid from (delta0, v = 0) in mode S at t = 0 (the
        estimator). The validation also restarts it at grid time t[n0] in mode0
        from (delta0, v0), and may stop after `stop_after` events.
        Returns dict(delta, v, modes (0/1/2 = S/K/R at each grid time), events [(t, kind)])."""
        self.n_calls += 1
        k, c, m, L, dt = self.k, self.c, self.m, self.L, self.dt
        tl, Ul, Udl, C, Udn = self._t, self._U, self._Ud, self.C, self.Ud
        last = self.n - 1
        F_break = max(mu_s, mu_k) * self.N + self.mg       # S -> K when F >= F_break
        F_kin = mu_k * self.N + self.mg                     # K: m v' = F - F_kin
        F_free = self.mg                                    # R: m v' = F - F_free
        delta = np.full(self.n, np.nan)
        vel = np.zeros(self.n)
        modes = np.full(self.n, -1, dtype=np.int8)
        events = []
        mode, d, v, n, f = mode0, float(delta0), (0.0 if mode0 == S else float(v0)), int(n0), 0.0  # time = t[n] + f dt
        delta[n], vel[n], modes[n] = d, v, mode
        while n < last:
            if stop_after is not None and len(events) >= stop_after:
                break
            if len(events) > self.max_events:
                raise RuntimeError(f"more than {self.max_events} events at theta = ({mu_s}, {mu_k})")
            if mode == S:
                if f == 0.0:          # a whole stick phase from the grid time t[n]
                    dd = d + (C[n:] - C[n])
                    g = F_break - k * dd - c * Udn[n:]      # breakaway guard (F - m g = k delta + c U' - m g)
                    if g[0] <= 0.0:
                        events.append((tl[n], "breakaway"))
                        mode = K
                        continue
                    hit = np.flatnonzero(g[1:] <= 0.0)
                    if hit.size == 0:
                        delta[n:], modes[n:] = dd, S
                        break
                    j = n + int(hit[0])                     # the guard changes sign in step j -> j+1
                    delta[n:j + 1], modes[n:j + 1] = dd[:j + 1 - n], S
                    g0, g1 = float(g[j - n]), float(g[j + 1 - n])
                    s = g0 / (g0 - g1)
                    u0 = Udl[j]
                    d = float(dd[j - n]) + dt * s * (u0 + 0.5 * s * (Udl[j + 1] - u0))
                    n, f, mode = j, s, K
                    events.append((tl[j] + s * dt, "breakaway"))
                    continue
                # the rest of step n in S, after an arrest at fraction f
                u0 = Udl[n]
                du = Udl[n + 1] - u0
                ua, ub = u0 + f * du, u0 + du
                g0 = F_break - k * d - c * ua
                if g0 <= 0.0:
                    events.append((tl[n] + f * dt, "breakaway"))
                    mode = K
                    continue
                d1 = d + (1.0 - f) * dt * 0.5 * (ua + ub)
                g1 = F_break - k * d1 - c * ub
                if g1 <= 0.0:
                    s = g0 / (g0 - g1)
                    fe = f + s * (1.0 - f)
                    d = d + (fe - f) * dt * 0.5 * (ua + u0 + fe * du)
                    f, mode = fe, K
                    events.append((tl[n] + fe * dt, "breakaway"))
                    continue
                n, f, d = n + 1, 0.0, d1
                delta[n], modes[n] = d, S
                continue
            # K or R: RK4 over the rest of step n
            Fr = F_kin if mode == K else F_free
            u0 = Udl[n]
            du = Udl[n + 1] - u0
            ua, ub = u0 + f * du, u0 + du
            d1, v1 = _rk4(d, v, ua, 0.5 * (ua + ub), ub, (1.0 - f) * dt, k, c, m, Fr)
            if mode == K:
                U0 = Ul[n]
                e0 = L - (U0 + f * (Ul[n + 1] - U0) - d)    # exit guard L - x, x = U - delta
                e1 = L - (Ul[n + 1] - d1)
                s_ex = 0.0 if e0 <= 0.0 else (e0 / (e0 - e1) if e1 <= 0.0 else 2.0)
                s_ar = _arrest_fraction(v, k * d + c * (ua - v) - F_kin, v1, k * d1 + c * (ub - v1) - F_kin)
                s = min(s_ar, s_ex)
                if s <= 1.0:
                    fe = f + s * (1.0 - f)
                    ue = u0 + fe * du
                    d, v = _rk4(d, v, ua, 0.5 * (ua + ue), ue, (fe - f) * dt, k, c, m, Fr)
                    f = fe
                    if s_ar <= s_ex:
                        v, mode = 0.0, S
                        events.append((tl[n] + fe * dt, "arrest"))
                    else:
                        mode = R
                        events.append((tl[n] + fe * dt, "exit"))
                    continue
            n, f, d, v = n + 1, 0.0, d1, v1
            delta[n], vel[n], modes[n] = d, v, mode
        return dict(delta=delta, v=vel, modes=modes, events=events)


def sequence_of(events):
    return "S" + "".join(TO_MODE[kind] for _, kind in events)


_PIN = {}


def pin_setup():
    """Data and constants exactly as in dapinn_pin (the HT-PINN's experiment)."""
    if not _PIN:
        sys.path.insert(0, str(ROOT / "pin_extraction"))
        import dapinn_pin as P
        t, U, Ud, truth, c, ref = P.window()
        assert P.CFG["y_scale"][0] == PIN["y_scale"] and P.SUBSAMPLE == 4
        _PIN.update(P=P, t=t, U=U, Ud=Ud, truth=truth, c=c, ref=ref, sim=PinSimulator(t, U, Ud, c))
    return _PIN


def pin_data(seed):
    st = pin_setup()
    tk, yk = st["P"].make_data(st["t"], st["truth"], seed)
    assert np.array_equal(tk, st["t"][::4])          # the measurement times are grid times
    return tk, yk[:, 0]


class PinObjective:
    """Residuals (delta_sim(t_k) - y_k) / 5e-5, with a counter of simulations and
    the best mean squared residual so far."""

    def __init__(self, sim, yk):
        self.sim, self.yk = sim, np.asarray(yk, dtype=float)
        self.z_scale = np.asarray(PIN["z_scale"])
        self.n_sim, self.best, self.trace, self.last = 0, np.inf, [], None

    def residuals_p(self, p):                # p = (mu_s, mu_k, delta0 [m])
        self.n_sim += 1
        self.last = self.sim.simulate(float(p[0]), float(p[1]), float(p[2]))
        r = (self.last["delta"][::4] - self.yk) / PIN["y_scale"]
        cost = float(np.mean(r ** 2))
        if cost < self.best:
            self.best = cost
            self.trace.append((self.n_sim, cost))
        return r

    def residuals(self, z):                  # z = (mu_s, mu_k, delta0 [mm])
        return self.residuals_p(np.asarray(z, dtype=float) * self.z_scale)

    def sum_squares(self, z):
        r = self.residuals(z)
        return float(r @ r)


def scaled_bounds():
    zs = np.asarray(PIN["z_scale"])
    return np.asarray(PIN["bounds"][0]) / zs, np.asarray(PIN["bounds"][1]) / zs


def pin_report(p, yk):
    """Accuracy of an estimate p = (mu_s, mu_k, delta0): the simulated events
    against the MuJoCo events, the cost, and the relative L2 errors of delta and v
    on the 4 kHz grid (as in the paper)."""
    st = pin_setup()
    ref, truth = st["ref"], st["truth"]
    out = st["sim"].simulate(*[float(x) for x in p])
    r = (out["delta"][::4] - yk) / PIN["y_scale"]
    ev_t = np.array([e[0] for e in out["events"]])
    ev_k = [e[1] for e in out["events"]]
    tau_ref = np.array(ref["jump_times"])
    match = len(ev_t) == len(tau_ref)
    err = 1e3 * np.abs(ev_t - tau_ref) if match else None
    seq = sequence_of(out["events"])
    return dict(mu_s=float(p[0]), mu_k=float(p[1]), delta0=float(p[2]),
                mu_s_rel_error_pct=100 * abs(p[0] - ref["mu_s"]) / ref["mu_s"],
                mu_k_rel_error_pct=100 * abs(p[1] - ref["mu_k"]) / ref["mu_k"],
                n_events=len(ev_t), sequence=seq if len(seq) <= 60 else seq[:60] + "...",
                sequence_correct=seq == ref["itinerary"],
                event_times=ev_t[:40], event_kinds=ev_k[:40], event_time_error_ms=err,
                max_event_time_error_ms=float(err.max()) if match else None,
                cost=float(np.mean(r ** 2)),
                rel_l2_delta=rel_l2(out["delta"], truth["delta"]), rel_l2_v=rel_l2(out["v"], truth["v"]))


def pin_validate():
    """The simulator at the true theta and the true delta0 against MuJoCo."""
    st = pin_setup()
    sim, truth, ref, P = st["sim"], st["truth"], st["ref"], st["P"]
    fam = P.make_family()
    consts = dict(mass=(fam.mass, sim.m), k=(fam.k, sim.k), c=(fam.c, sim.c), load=(fam.load, sim.mg),
                  normal=(fam.normal, sim.N), exit_at=(fam.exit_at, sim.L))
    assert all(a == b for a, b in consts.values()), consts
    p = (ref["mu_s"], ref["mu_k"], float(truth["delta"][0]))
    reps = 3 if QUICK else 20
    with Timer() as tm:
        for _ in range(reps):
            sim.simulate(*p)
    with Timer() as tm0:
        for _ in range(reps):
            sim.simulate(PIN["theta0"][0], PIN["theta0"][1], float(truth["delta"][0]))
    out = sim.simulate(*p)
    ev_t = np.array([e[0] for e in out["events"]])
    seq = sequence_of(out["events"])
    tau_ref = np.array(ref["jump_times"])
    match = len(ev_t) == len(tau_ref)
    res = dict(example="pin", what="simulator at theta* = (0.45, 0.30), delta0 = truth delta(0), v0 = 0, mode S",
               environment=environment(), theta=p[:2], delta0=p[2],
               constants=dict(m=sim.m, k=sim.k, c=sim.c, mg=sim.mg, N=sim.N, L=sim.L, dt=sim.dt, n_grid=sim.n),
               events=[(float(t), kind) for t, kind in out["events"]], sequence=seq,
               reference_events=list(zip(ref["jump_times"], ref["events"])), reference_sequence=ref["itinerary"],
               sequence_correct=seq == ref["itinerary"],
               event_time_minus_reference_ms=(1e3 * (ev_t - tau_ref)) if match else None,
               max_abs_event_time_error_ms=float(np.max(np.abs(1e3 * (ev_t - tau_ref)))) if match else None,
               rel_l2_delta=rel_l2(out["delta"], truth["delta"]), rel_l2_v=rel_l2(out["v"], truth["v"]),
               max_abs_delta_error_um=float(1e6 * np.max(np.abs(out["delta"] - truth["delta"]))),
               rms_delta_error_um=float(1e6 * np.sqrt(np.mean((out["delta"] - truth["delta"]) ** 2))),
               mode_agreement_on_grid=float(np.mean(out["modes"] == truth["state"].astype(int))),
               seconds_per_simulation=dict(theta_star_wall=tm.wall / reps, theta_star_cpu=tm.cpu / reps,
                                           theta0_wall=tm0.wall / reps, theta0_cpu=tm0.cpu / reps))
    # One phase ahead: restart the simulator from the MuJoCo state at each MuJoCo
    # event (and at t = 0) in the mode that event enters, and predict the next event.
    mode_after = {"breakaway": K, "arrest": S, "exit": R}
    starts = [(0.0, S)] + [(te, mode_after[kind]) for te, kind in zip(ref["jump_times"], ref["events"])]
    ahead = []
    for i, (t0, mode0) in enumerate(starts[:-1]):
        n0 = int(round(t0 / sim.dt))
        o = sim.simulate(ref["mu_s"], ref["mu_k"], float(truth["delta"][n0]), v0=float(truth["v"][n0]),
                         mode0=mode0, n0=n0, stop_after=1)
        te, kind = o["events"][0] if o["events"] else (None, None)
        ahead.append(dict(start_t=t0, start_mode="SKR"[mode0], predicted_t=te, predicted_kind=kind,
                          reference_t=ref["jump_times"][i], reference_kind=ref["events"][i],
                          error_ms=1e3 * (te - ref["jump_times"][i]) if te is not None else None))
    res["one_phase_ahead_from_mujoco_states"] = ahead
    # The recorded hook speed reacts to the load: it jumps during each MuJoCo slip.
    t, Ud = st["t"], st["Ud"]
    stick = (truth["state"] == 0) & (t > 0.1)
    slip = truth["state"] == 1
    res["input_hook_speed"] = dict(mean_during_mujoco_stick=float(Ud[stick].mean()),
                                   mean_during_mujoco_slip=float(Ud[slip].mean()),
                                   max_during_mujoco_slip=float(Ud[slip].max()))
    # truth delta during the first stick against delta(0) + int U' (creep of MuJoCo's soft friction)
    n_b = int(round(ref["jump_times"][0] / sim.dt))
    res["mujoco_creep_first_stick_um"] = dict(
        delta_minus_rigid_stick_at_first_breakaway=float(1e6 * (truth["delta"][n_b] - truth["delta"][0] - sim.C[n_b])),
        pin_lift_change=float(1e6 * (truth["x"][n_b - 4] - truth["x"][0])))
    # cost at theta* and of the MuJoCo truth itself (the noise floor), on the data of each seed
    res["cost_on_data"] = {}
    for seed in PIN["seeds"]:
        tk, yk = pin_data(seed)
        r_sim = (out["delta"][::4] - yk) / PIN["y_scale"]
        r_true = (truth["delta"][::4] - yk) / PIN["y_scale"]
        res["cost_on_data"][str(seed)] = dict(simulator_at_theta_star=float(np.mean(r_sim ** 2)),
                                              mujoco_truth_noise_floor=float(np.mean(r_true ** 2)),
                                              y1=float(yk[0]))
    print(f"[pin validate] events {np.round(ev_t, 5).tolist()} sequence {seq} (reference {ref['itinerary']}), "
          f"errors (ms) {np.round(res['event_time_minus_reference_ms'], 3).tolist() if match else 'n/a'}, "
          f"rel L2 delta {res['rel_l2_delta']:.4g}, v {res['rel_l2_v']:.4g}, "
          f"{1e3 * tm.cpu / reps:.2f} ms CPU per simulation", flush=True)
    save_json("pin_validation.json", res)
    return res


def _pin_result(method, seed, z0, obj, tm, res, yk, extra=None):
    zs = np.asarray(PIN["z_scale"])
    p = np.asarray(res.x) * zs
    rep = pin_report(p, yk)
    out = dict(example="pin", method=method, seed=seed, environment=environment(),
               start=dict(mu_s=float(z0[0] * zs[0]), mu_k=float(z0[1] * zs[1]), delta0=float(z0[2] * zs[2])),
               **rep, n_sim=obj.n_sim, wall_s=tm.wall, cpu_s=tm.cpu,
               sims_to_within_1pct_of_final_cost=sims_to_reach(obj.trace, rep["cost"]),
               optimizer=dict(status=int(res.status) if res.status is not None else None,
                              message=str(res.message), success=bool(getattr(res, "success", False)),
                              nfev=int(res.nfev) if getattr(res, "nfev", None) is not None else None,
                              njev=int(res.njev) if getattr(res, "njev", None) is not None else None,
                              nit=int(res.nit) if getattr(res, "nit", None) is not None else None),
               trace_best_cost=obj.trace)
    if extra:
        out.update(extra)
    print(f"[pin seed {seed} {method}] mu_s {rep['mu_s']:.5f}, mu_k {rep['mu_k']:.5f}, delta0 {1e6 * rep['delta0']:.2f} um, "
          f"{rep['n_events']} events {rep['sequence']}, max event err {rep['max_event_time_error_ms']} ms, "
          f"cost {rep['cost']:.5g}, {obj.n_sim} sims, {tm.wall:.1f} s wall / {tm.cpu:.1f} s CPU", flush=True)
    return out


def pin_grid(obj, delta0, step):
    mus = np.round(np.arange(0.2, 0.8 + 1e-9, step), 10)
    muk = np.round(np.arange(0.1, 0.6 + 1e-9, step), 10)
    cost = np.full((len(mus), len(muk)), np.nan)
    n_ev = np.zeros((len(mus), len(muk)), dtype=int)
    seqs = np.empty((len(mus), len(muk)), dtype=object)
    for i, a in enumerate(mus):
        for j, b in enumerate(muk):
            r = obj.residuals_p((a, b, delta0))
            cost[i, j] = np.mean(r ** 2)
            n_ev[i, j] = len(obj.last["events"])
            seqs[i, j] = sequence_of(obj.last["events"])
    return mus, muk, cost, n_ev, seqs


def run_pin(seeds, methods):
    st = pin_setup()
    lb, ub = scaled_bounds()
    zs = np.asarray(PIN["z_scale"])
    ls_nfev = None if not QUICK else 4
    nm_opts = PIN["nm_options"] if not QUICK else dict(maxiter=40, maxfev=40, xatol=1e-6, fatol=1e-6)
    step = PIN["grid_step"] if not QUICK else 0.1
    settings = dict(PIN, quick=QUICK, residual="(delta_sim(t_k) - y_k) / 5e-5 at the 1481 samples (1 kHz)",
                    cost="mean of squared residuals (comparable with the HT-PINN's L_data)",
                    ls="scipy.optimize.least_squares(method='trf', jac='2-point', default tolerances), "
                       "variables (mu_s, mu_k, delta0 in mm)",
                    nm=f"scipy.optimize.minimize(method='Nelder-Mead', bounds, options={nm_opts}) on the sum of squares",
                    simulator="fixed-step RK4, dt = 0.25 ms on the input grid; events by linear interpolation of the guard",
                    n_sim="every simulation of H_theta, incl. the finite-difference Jacobian and the grid")
    for seed in seeds:
        tk, yk = pin_data(seed)
        y1 = float(yk[0])
        z0 = np.array([PIN["theta0"][0], PIN["theta0"][1], y1 / zs[2]])
        if "ls" in methods:
            obj = PinObjective(st["sim"], yk)
            with Timer() as tm:
                res = least_squares(obj.residuals, z0, jac="2-point", bounds=(lb, ub), method="trf", max_nfev=ls_nfev)
            out = _pin_result("least_squares_local", seed, z0, obj, tm, res, yk, dict(settings=settings))
            save_json(f"pin_seed{seed}_ls.json", out)
        if "nm" in methods:
            obj = PinObjective(st["sim"], yk)
            with Timer() as tm:
                res = minimize(obj.sum_squares, z0, method="Nelder-Mead", bounds=list(zip(lb, ub)), options=nm_opts)
            out = _pin_result("nelder_mead_local", seed, z0, obj, tm, res, yk, dict(settings=settings))
            save_json(f"pin_seed{seed}_nm.json", out)
        if "grid" in methods:
            obj = PinObjective(st["sim"], yk)
            with Timer() as tm:
                mus, muk, cost, n_ev, seqs = pin_grid(obj, y1, step)
                n_grid = obj.n_sim
                i, j = np.unravel_index(np.nanargmin(cost), cost.shape)
                zg = np.array([mus[i], muk[j], y1 / zs[2]])
                res = least_squares(obj.residuals, zg, jac="2-point", bounds=(lb, ub), method="trf", max_nfev=ls_nfev)
            np.savez(out_dir() / f"pin_grid_seed{seed}.npz", mu_s=mus, mu_k=muk, cost=cost, n_events=n_ev,
                     sequences=np.array(seqs.tolist(), dtype=str), delta0=y1, seed=seed)
            extra = dict(settings=settings, grid=dict(step=step, n_mu_s=len(mus), n_mu_k=len(muk), n_sim=n_grid,
                                                      delta0=y1, best_mu_s=float(mus[i]), best_mu_k=float(muk[j]),
                                                      best_cost=float(cost[i, j]), best_n_events=int(n_ev[i, j]),
                                                      best_sequence=str(seqs[i, j])),
                         n_sim_least_squares=obj.n_sim - n_grid)
            out = _pin_result("grid_then_least_squares", seed, zg, obj, tm, res, yk, extra)
            save_json(f"pin_seed{seed}_grid.json", out)


# ---------------------------------------------------------------------------
# The cost landscape (seed 0)
# ---------------------------------------------------------------------------
def grid_local_minima(cost):
    """Strict local minima of a 2-D array in the 8-neighbourhood (boundary points
    compare with their existing neighbours)."""
    c = np.where(np.isfinite(cost), cost, np.inf)
    cp = np.pad(c, 1, constant_values=np.inf)
    centre = cp[1:-1, 1:-1]
    is_min = np.isfinite(centre)
    for di in (-1, 0, 1):
        for dj in (-1, 0, 1):
            if di or dj:
                is_min &= centre < cp[1 + di:cp.shape[0] - 1 + di, 1 + dj:cp.shape[1] - 1 + dj]
    return is_min


def pin_landscape(seed=0):
    st = pin_setup()
    g = np.load(out_dir() / f"pin_grid_seed{seed}.npz")
    mus, muk, cost, n_ev, seqs, delta0 = g["mu_s"], g["mu_k"], g["cost"], g["n_events"], g["sequences"], float(g["delta0"])
    is_min = grid_local_minima(cost)
    phys = mus[:, None] > muk[None, :] + 1e-12
    mins = sorted([(float(cost[i, j]), float(mus[i]), float(muk[j]), int(n_ev[i, j]), str(seqs[i, j]))
                   for i, j in zip(*np.nonzero(is_min))])
    # neighbouring grid points (along mu_s and along mu_k) with the same / a different event sequence
    pairs_same, pairs_diff = [], []
    for axis in (0, 1):
        a = [slice(None), slice(None)]
        b = [slice(None), slice(None)]
        a[axis], b[axis] = slice(0, -1), slice(1, None)
        dc = np.abs(cost[tuple(b)] - cost[tuple(a)])
        same = seqs[tuple(b)] == seqs[tuple(a)]
        pairs_same += dc[same].tolist()
        pairs_diff += dc[~same].tolist()
    # slice mu_k = 0.30 on the grid
    jk = int(np.argmin(np.abs(muk - 0.30)))
    grid_slice = [dict(mu_s=float(mus[i]), cost=float(cost[i, jk]), n_events=int(n_ev[i, jk]), sequence=str(seqs[i, jk]))
                  for i in range(len(mus))]
    # fine slice along mu_s at mu_k = 0.30, and the cost just left and right of each change of the event sequence
    tk, yk = pin_data(seed)
    obj = PinObjective(st["sim"], yk)

    def evaluate(mu):
        r = obj.residuals_p((mu, 0.30, delta0))
        return float(np.mean(r ** 2)), sequence_of(obj.last["events"])

    fine_step = 0.001 if not QUICK else 0.02
    fine_mu = np.round(np.arange(0.2, 0.8 + 1e-12, fine_step), 9)
    fine = [evaluate(mu) for mu in fine_mu]
    transitions = []
    for a in range(len(fine_mu) - 1):
        if fine[a][1] == fine[a + 1][1]:
            continue
        lo, hi, s_lo = float(fine_mu[a]), float(fine_mu[a + 1]), fine[a][1]
        while hi - lo > 1e-10:
            mid = 0.5 * (lo + hi)
            if evaluate(mid)[1] == s_lo:
                lo = mid
            else:
                hi = mid
        (c_lo, q_lo), (c_hi, q_hi) = evaluate(lo), evaluate(hi)
        h = 1e-6
        slope_left = (c_lo - evaluate(lo - h)[0]) / h
        slope_right = (evaluate(hi + h)[0] - c_hi) / h
        jump = c_hi - c_lo
        expected = max(abs(slope_left), abs(slope_right)) * (hi - lo)
        transitions.append(dict(mu_s_left=lo, mu_s_right=hi, sequence_left=q_lo, sequence_right=q_hi,
                                cost_left=c_lo, cost_right=c_hi, cost_jump=jump,
                                slope_left_per_unit_mu_s=slope_left, slope_right_per_unit_mu_s=slope_right,
                                continuous_change_expected=expected, discontinuous=bool(abs(jump) > 1e-3)))
    out = dict(example="pin", what=f"cost landscape of the seed-{seed} grid (delta0 = y_1 = {delta0})",
               grid=dict(step=float(mus[1] - mus[0]), n_points=int(cost.size),
                         n_points_mu_k_ge_mu_s=int((~phys).sum()),
                         min_cost=float(np.nanmin(cost)), max_cost=float(np.nanmax(cost)),
                         median_cost=float(np.nanmedian(cost)),
                         n_points_cost_below_1=int((cost < 1).sum()), n_points_cost_below_10=int((cost < 10).sum()),
                         n_points_8_events=int((n_ev == 8).sum()),
                         n_points_true_sequence=int((seqs == st["ref"]["itinerary"]).sum())),
               local_minima=dict(n_total=len(mins), n_with_mu_s_gt_mu_k=int((is_min & phys).sum()),
                                 n_with_mu_k_ge_mu_s=int((is_min & ~phys).sum()),
                                 n_with_cost_below_10=sum(m[0] < 10 for m in mins),
                                 lowest=[dict(cost=m[0], mu_s=m[1], mu_k=m[2], n_events=m[3], sequence=m[4][:40])
                                         for m in mins[:15]]),
               neighbour_cost_differences=dict(
                   same_sequence=dict(n=len(pairs_same), median=float(np.median(pairs_same)) if pairs_same else None,
                                      p90=float(np.percentile(pairs_same, 90)) if pairs_same else None),
                   different_sequence=dict(n=len(pairs_diff), median=float(np.median(pairs_diff)) if pairs_diff else None,
                                           p90=float(np.percentile(pairs_diff, 90)) if pairs_diff else None)),
               slice_mu_k_030_grid=grid_slice,
               slice_mu_k_030_fine=dict(step=fine_step, mu_s=fine_mu, cost=[c for c, _ in fine],
                                        n_events=[len(q) - 1 for _, q in fine], sequence=[q[:40] for _, q in fine]),
               transitions_mu_k_030=transitions,
               notes="discontinuous = |cost jump| > 1e-3 across a bracket of width <= 1e-10 in mu_s around a change of "
                     "the event sequence (a continuous change over that bracket would be ~slope*1e-10).")
    nd = sum(t["discontinuous"] for t in transitions)
    print(f"[pin landscape] {len(mins)} grid-local minima ({out['local_minima']['n_with_mu_s_gt_mu_k']} with mu_s > mu_k); "
          f"along mu_s at mu_k = 0.30: {len(transitions)} changes of the event sequence, {nd} of them cost jumps", flush=True)
    for t in transitions:
        print(f"   mu_s = {t['mu_s_left']:.7f}: {t['sequence_left'][:24]} -> {t['sequence_right'][:24]}  "
              f"cost {t['cost_left']:.5g} -> {t['cost_right']:.5g}", flush=True)
    save_json(f"pin_landscape_seed{seed}.json", out)


def pin_valley(seed=0):
    """1-D slices of the cost through the minimum found by grid + least squares
    (along mu_s, along mu_k, and along delta0, the other two held at the minimum):
    how wide is the region of small cost?"""
    st = pin_setup()
    tk, yk = pin_data(seed)
    best = json.load(open(out_dir() / f"pin_seed{seed}_grid.json"))
    p_hat = np.array([best["mu_s"], best["mu_k"], best["delta0"]])
    obj = PinObjective(st["sim"], yk)
    n = 2001 if not QUICK else 41
    slices = {}
    for k, (name, half) in enumerate([("mu_s", 0.01), ("mu_k", 0.01), ("delta0", 50e-6)]):
        xs = p_hat[k] + np.linspace(-half, half, n)
        costs, nev = [], []
        for x in xs:
            p = p_hat.copy()
            p[k] = x
            r = obj.residuals_p(p)
            costs.append(float(np.mean(r ** 2)))
            nev.append(len(obj.last["events"]))
        costs = np.array(costs)
        widths = {}
        for level in (1.0, 10.0, 100.0):
            # the connected interval around the minimum where the cost stays below `level`
            i0 = int(np.argmin(np.abs(xs - p_hat[k])))
            if costs[i0] >= level:
                widths[str(level)] = 0.0
                continue
            lo = i0
            while lo > 0 and costs[lo - 1] < level:
                lo -= 1
            hi = i0
            while hi < n - 1 and costs[hi + 1] < level:
                hi += 1
            widths[str(level)] = float(xs[hi] - xs[lo])
        slices[name] = dict(centre=float(p_hat[k]), half_range=half, step=float(xs[1] - xs[0]),
                            width_of_connected_region_below=widths, x=xs, cost=costs, n_events=nev)
    out = dict(example="pin", seed=seed, minimum=dict(mu_s=p_hat[0], mu_k=p_hat[1], delta0=p_hat[2], cost=best["cost"]),
               slices=slices, n_sim=obj.n_sim)
    print(f"[pin valley seed {seed}] width of the cost < 1 / < 10 / < 100 region: " +
          "; ".join(f"{k}: " + "/".join(f"{v['width_of_connected_region_below'][str(l)]:.3g}" for l in (1.0, 10.0, 100.0))
                    for k, v in slices.items()), flush=True)
    save_json(f"pin_valley_seed{seed}.json", out)


def pin_basin(seed=0):
    """Which starts does local least squares (TRF) take to the minimum found by
    grid + least squares? Starts: theta*, the HT-PINN's estimate, and every
    grid-local minimum of the seed's grid, each with delta0 = y_1."""
    st = pin_setup()
    lb, ub = scaled_bounds()
    zs = np.asarray(PIN["z_scale"])
    tk, yk = pin_data(seed)
    y1 = float(yk[0])
    g = np.load(out_dir() / f"pin_grid_seed{seed}.npz")
    mus, muk, cost = g["mu_s"], g["mu_k"], g["cost"]
    ht = json.load(open(ROOT / "pin_extraction" / "results" / "pin_paper.json"))["theta"]
    starts = [("theta_star", PIN["theta_true"][0], PIN["theta_true"][1]),
              ("ht_pinn_estimate", ht["mu_s"], ht["mu_k"])]
    is_min = grid_local_minima(cost)
    starts += [("grid_local_minimum", float(mus[i]), float(muk[j])) for i, j in zip(*np.nonzero(is_min))]
    if QUICK:
        starts = starts[:3]
    rows = []
    with Timer() as tm:
        for name, a, b in starts:
            obj = PinObjective(st["sim"], yk)
            z0 = np.array([a, b, y1 / zs[2]])
            c0 = float(np.mean(obj.residuals(z0) ** 2))
            res = least_squares(obj.residuals, z0, jac="2-point", bounds=(lb, ub), method="trf",
                                max_nfev=None if not QUICK else 4)
            p = res.x * zs
            r = obj.residuals(res.x)
            rows.append(dict(start=name, mu_s0=a, mu_k0=b, cost0=c0, mu_s=float(p[0]), mu_k=float(p[1]),
                             delta0=float(p[2]), cost=float(np.mean(r ** 2)), n_events=len(obj.last["events"]),
                             sequence=sequence_of(obj.last["events"])[:40], n_sim=obj.n_sim))
    reached = [r for r in rows if r["cost"] < 1.0]
    out = dict(example="pin", seed=seed, what="local least squares (TRF) from theta*, the HT-PINN estimate and every "
                                              "grid-local minimum, delta0 = y_1; 'reached' = final cost < 1",
               n_starts=len(rows), n_reached=len(reached),
               reached_from_theta_star=rows[0]["cost"] < 1.0, reached_from_ht_pinn_estimate=rows[1]["cost"] < 1.0,
               n_grid_minima_reaching=sum(r["cost"] < 1.0 for r in rows[2:]), n_grid_minima=len(rows) - 2,
               wall_s=tm.wall, cpu_s=tm.cpu, runs=rows)
    print(f"[pin basin seed {seed}] {len(reached)}/{len(rows)} starts reach cost < 1 (theta*: {out['reached_from_theta_star']}, "
          f"HT-PINN estimate: {out['reached_from_ht_pinn_estimate']}, grid minima: "
          f"{out['n_grid_minima_reaching']}/{out['n_grid_minima']})", flush=True)
    save_json(f"pin_basin_seed{seed}.json", out)


# ---------------------------------------------------------------------------
# Summary and comparison with the HT-PINN
# ---------------------------------------------------------------------------
def summary():
    d = out_dir()
    out = dict(environment=environment(), ball=[], pin=dict(runs=[]))
    keys = ["e", "h0", "v0", "e_rel_error_pct", "impacts", "max_impact_time_error_ms", "cost", "rel_l2_h", "rel_l2_v",
            "n_sim", "wall_s", "cpu_s"]
    ball_ht = json.load(open(ROOT / "bouncing_ball" / "results" / "ball_paper.json"))
    for seed in BALL["seeds"]:
        f = d / f"ball_seed{seed}.json"
        if not f.exists():
            continue
        b = json.load(open(f))
        ht = next(r for r in ball_ht["runs"] if r["seed"] == seed)
        out["ball"].append(dict(
            seed=seed, truth_cost=b["truth_cost"],
            local={k: b["local"][k] for k in keys},
            multistart={**{k: b["global"][k] for k in keys},
                        "n_starts_within_1pct_of_best_cost": b["global"]["n_starts_within_1pct_of_best_cost"],
                        "n_starts": b["global"]["n_starts"],
                        "starts_e_hat": [s["e"] for s in b["global"]["starts"]],
                        "starts_impacts": [s["impacts"] for s in b["global"]["starts"]]},
            ht_pinn=dict(J=ht["J"], e=ht["e"], e_rel_error_pct=ht["e_rel_error_pct"],
                         max_jump_time_error_ms=max(ht["jump_time_error_ms"]) if ht["jump_time_error_ms"] else None,
                         data_term=ht["final_terms"]["data"], rel_l2_h=ht["rel_l2_h"], rel_l2_v=ht["rel_l2_v"],
                         seconds=ht["seconds"], trainings=len(ht["record"]))))
    pin_ht = json.load(open(ROOT / "pin_extraction" / "results" / "pin_paper.json"))
    out["pin"]["ht_pinn"] = dict(theta=pin_ht["theta"],
                                 mu_s_rel_error_pct=100 * abs(pin_ht["theta"]["mu_s"] - 0.45) / 0.45,
                                 mu_k_rel_error_pct=100 * abs(pin_ht["theta"]["mu_k"] - 0.30) / 0.30,
                                 J=pin_ht["J"], modes="".join(pin_ht["modes"]),
                                 max_event_time_error_ms=max(pin_ht["jump_time_error_ms"]),
                                 data_term=pin_ht["terms"]["data"], loss=pin_ht["loss"], rel_l2=pin_ht["rel_l2"],
                                 wall_seconds=pin_ht["seconds"], processes=7, trainings=len(pin_ht["record"]),
                                 cpu_seconds_sum_of_trainings=sum(r["seconds"] for r in pin_ht["record"]))
    vf = d / "pin_validation.json"
    if vf.exists():
        v = json.load(open(vf))
        out["pin"]["validation"] = {k: v[k] for k in ["sequence", "sequence_correct", "event_time_minus_reference_ms",
                                                      "max_abs_event_time_error_ms", "rel_l2_delta", "rel_l2_v",
                                                      "cost_on_data", "seconds_per_simulation"]}
    pkeys = ["mu_s", "mu_k", "delta0", "mu_s_rel_error_pct", "mu_k_rel_error_pct", "n_events", "sequence",
             "sequence_correct", "max_event_time_error_ms", "cost", "rel_l2_delta", "rel_l2_v", "n_sim", "wall_s",
             "cpu_s", "sims_to_within_1pct_of_final_cost"]
    for seed in PIN["seeds"]:
        for m in ["ls", "nm", "grid"]:
            f = d / f"pin_seed{seed}_{m}.json"
            if f.exists():
                r = json.load(open(f))
                row = dict(seed=seed, method=r["method"], **{k: r[k] for k in pkeys})
                if m == "grid":
                    row["grid"] = r["grid"]
                out["pin"]["runs"].append(row)
    lf = d / "pin_landscape_seed0.json"
    if lf.exists():
        land = json.load(open(lf))
        tr = land["transitions_mu_k_030"]
        out["pin"]["landscape_seed0"] = dict(
            grid=land["grid"], local_minima=land["local_minima"],
            neighbour_cost_differences=land["neighbour_cost_differences"],
            transitions_mu_k_030=dict(
                n=len(tr), n_discontinuous=sum(t["discontinuous"] for t in tr),
                continuous_event_at_window_end=sum((not t["discontinuous"]) for t in tr),
                exit_instead_of_arrest=[(t["mu_s_left"], t["cost_jump"]) for t in tr
                                        if t["discontinuous"] and len(t["sequence_left"]) == len(t["sequence_right"])
                                        and t["sequence_left"][-1] == "S" and t["sequence_right"][-1] == "R"],
                details=[dict(mu_s=t["mu_s_left"], n_events=(len(t["sequence_left"]) - 1, len(t["sequence_right"]) - 1),
                              last=(t["sequence_left"][-1], t["sequence_right"][-1]), cost_left=t["cost_left"],
                              cost_right=t["cost_right"], jump=t["cost_jump"], discontinuous=t["discontinuous"])
                         for t in tr]))
    vf2 = d / "pin_valley_seed0.json"
    if vf2.exists():
        v2 = json.load(open(vf2))
        out["pin"]["valley_seed0"] = dict(minimum=v2["minimum"], **{
            k: dict(step=s["step"], half_range=s["half_range"], width_below=s["width_of_connected_region_below"])
            for k, s in v2["slices"].items()})
    bf = d / "pin_basin_seed0.json"
    if bf.exists():
        b = json.load(open(bf))
        out["pin"]["basin_seed0"] = {k: b[k] for k in ["n_starts", "n_reached", "reached_from_theta_star",
                                                       "reached_from_ht_pinn_estimate", "n_grid_minima_reaching",
                                                       "n_grid_minima", "wall_s", "cpu_s"]}
    save_json("summary.json", out)
    # a compact text table
    print("\nBALL (per seed): method  e  impacts  max tau err (ms)  cost  n_sim  wall (s)  cpu (s)")
    for row in out["ball"]:
        for name in ["local", "multistart"]:
            x = row[name]
            print(f"  seed {row['seed']} {name:10s} e={x['e']:.5f} J={x['impacts']} "
                  f"tau_err={x['max_impact_time_error_ms']} cost={x['cost']:.4g} n_sim={x['n_sim']} "
                  f"wall={x['wall_s']:.3f} cpu={x['cpu_s']:.3f}")
        h = row["ht_pinn"]
        print(f"  seed {row['seed']} HT-PINN    e={h['e']:.5f} J={h['J']} tau_err={h['max_jump_time_error_ms']:.4g} "
              f"data={h['data_term']:.4g} seconds={h['seconds']:.1f} ({h['trainings']} trainings)")
    print("\nPIN (per seed and method)")
    for row in out["pin"]["runs"]:
        print(f"  seed {row['seed']} {row['method']:24s} mu_s={row['mu_s']:.5f} mu_k={row['mu_k']:.5f} "
              f"events={row['n_events']} {row['sequence'][:12]} err={row['max_event_time_error_ms']} "
              f"cost={row['cost']:.5g} n_sim={row['n_sim']} wall={row['wall_s']:.1f} cpu={row['cpu_s']:.1f}")
    h = out["pin"]["ht_pinn"]
    print(f"  HT-PINN mu_s={h['theta']['mu_s']:.5f} mu_k={h['theta']['mu_k']:.5f} err={h['max_event_time_error_ms']:.4g} "
          f"data={h['data_term']:.4g} wall={h['wall_seconds']:.1f} s on 7 processes")


def main():
    global QUICK
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("command", choices=["ball", "pin-validate", "pin", "landscape", "summary", "all"])
    parser.add_argument("--seeds", type=int, nargs="+", default=None)
    parser.add_argument("--methods", nargs="+", default=["ls", "nm", "grid"], choices=["ls", "nm", "grid"])
    parser.add_argument("--quick", action="store_true", help="tiny configuration for testing (results/quick/)")
    args = parser.parse_args()
    QUICK = args.quick
    if args.command in ("ball", "all"):
        run_ball(args.seeds or BALL["seeds"])
    if args.command in ("pin-validate", "all"):
        pin_validate()
    if args.command in ("pin", "all"):
        run_pin(args.seeds or PIN["seeds"], args.methods)
    if args.command in ("landscape", "all"):
        pin_landscape(0)
        pin_valley(0)
        pin_basin(0)
    if args.command in ("summary", "all"):
        summary()


if __name__ == "__main__":
    main()
