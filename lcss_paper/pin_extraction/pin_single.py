"""pin_single.py - single-network baselines on the MuJoCo pin extraction (revision).

Reviewers asked for (i) a single-network baseline that permits mode switching,
with a collocation budget comparable to the HT-PINN (9 pieces x 64 = 576 points
at J = 8), (ii) finer collocation for the paper's stick-only single network
(64 points, about 23 ms apart, while a slip lasts about 17 ms), and (iii) the
data-only network on the pin. On the nominal data of dapinn_pin.py (seed 0,
1 kHz, noise 25 um, K = 1481) this script trains

B1  the stick-only single network = the J = 0 candidate of Algorithm 1 (one
    DAPINN piece in mode S, exactly as in the paper), with N = 64, 576 and 2960
    collocation points and three seeds; N = 64, seed 0 is the paper's run.
B2  one network xi_hat(s) = (delta, v) on s = t / T (dp.IntervalNet, width 64,
    depth 3) whose physics residual uses a regularized stick-slip-release
    friction law, so that one smooth vector field covers S, K and R:
        delta' = U'(t) - v,
        m v'   = F - m g - s_fit(x) N mu(v) tanh(v / v_eps),
        F = k delta + c (U' - v),   x = U - delta,
        mu(v) = mu_k + (mu_s - mu_k) exp(-(v / v_S)^2),
        s_fit(x) = sigmoid((L - x) / l_eps),   l_eps = 1e-4 m.
    theta = (mu_s, mu_k) is trained through a sigmoid in [0.2,0.8] x [0.1,0.6]
    from (0.37, 0.24). Loss L = L_data + 1.0 L_flow with the normalization of
    the HT-PINN (data / 5e-5 m; flow / rate_scale = [5e-3 m/s, 2 m/s^2], mean
    over N evenly spaced collocation points s_i = (i + 0.5) / N), so the loss is
    comparable to the HT-PINN loss (4.05 at J = 8, which also has guard and
    reset terms). Training as run_ball.train_smooth: stage A data only (Adam
    2000, lr 2e-3, + L-BFGS), stage B full loss (Adam 2000, lr 1e-3, + L-BFGS),
    both with dp.train.
B3  the data-only network delta_hat(t) = dp.IntervalNet(1, [0.01], 64, 3)(t/T)
    fitted to the measured deflection alone (Adam 2000, lr 2e-3, + L-BFGS);
    the pin speed is estimated by kinematics, v_hat = U'(t) - d delta_hat/dt.
sanity
    the regularized law of B2 integrated with the true theta from the true
    initial state (scipy Radau, rtol 1e-8, atol 1e-10, max_step 1e-4), for
    v_eps in {1e-3, 5e-3} and v_S in {0.005, 0.01, 0.02}. B2 uses v_S = 0.01
    unless that law fails to reproduce the four stick-slip cycles (see choose_v_s).
    Outcome (results/single/sanity.json): with v_S = 0.01 the law gives 6
    (v_eps = 1e-3) and 10 (v_eps = 5e-3) runs of v > 0.05 m/s; v_S = 0.02 gives
    4 for both, so B2 was trained with v_S = 0.02 m/s for both v_eps.
fitlaw (extra, not a PINN)
    theta fitted directly to the data through the exact regularized ODE
    (LSODA, Nelder-Mead from three starts): the data fit the law itself allows.

Note on dp.train: it runs Adam, L-BFGS on all parameters, then L-BFGS on all
parameters except the one named 'alpha'. B2 and B3 have no 'alpha', so the
second L-BFGS stage runs on all parameters again (as for the ball's smooth
baselines, run_ball.train_smooth).

Errors are evaluated on the 4 kHz grid of window(): relative L2 = ||a-b|| / ||b||.
A slip is a maximal run of v_hat > 0.05 m/s on that grid.

Usage (inside pin_extraction):
  python3 pin_single.py sanity                 # the regularized law with the true theta
  python3 pin_single.py run                    # one worker; start it twice for two processes
  python3 pin_single.py run --only b1_N64_r0   # a subset
  python3 pin_single.py summary                # results/single/summary.json
  python3 pin_single.py fitlaw [--v-eps 0.001] # extra: best data fit of the regularized ODE itself
  python3 pin_single.py run --quick --out DIR  # smoke test with a few iterations
Writes results/single/<task>.json, results/single/curves/<task>.npz,
results/single/sanity.json, results/single/summary.json, results/single/fitlaw_veps<v>.json
"""
import os

for _var in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS",
             "VECLIB_MAXIMUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ.setdefault(_var, "1")

import argparse  # noqa: E402
import json  # noqa: E402
import math  # noqa: E402
import sys  # noqa: E402
import time  # noqa: E402
import traceback  # noqa: E402
from pathlib import Path  # noqa: E402

import numpy as np  # noqa: E402
import torch  # noqa: E402

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
sys.path.insert(0, str(HERE))
import dapinn as dp  # noqa: E402  (the paper's HT-PINN code, unchanged)
import dapinn_pin as pin  # noqa: E402  (the pin family and data, unchanged)

OUT = HERE / "results" / "single"
SLIP_THRESHOLD = 0.05            # m/s: a slip is a maximal run of v > 0.05 m/s

# B1
B1_N = (64, 576, 2960)
B1_SEEDS = (0, 1, 2)
PAPER_J0_LOSS = 18.594031985314345          # paper, J = 0, restart 0 (N = 64)

# B2
L_EPS = 1e-4                     # m, width of the exit sigmoid
V_S_NOMINAL = 0.01               # m/s, Stribeck speed
V_S_TRY = (0.005, 0.02)          # tried if the nominal law fails the sanity check
B2_V_EPS = (1e-3, 5e-3)          # m/s, tanh regularization of sign(v)
B2_N = (576, 2960)
B2_SEEDS = (0, 1)
B2_WIDTH, B2_DEPTH = 64, 3
B2_WEIGHT = 1.0                  # lambda_1
STAGE_A = dict(n_adam=2000, lr=2e-3, n_lbfgs=1000)      # data only (as run_ball.train_smooth)
STAGE_B = dict(n_adam=2000, lr=1e-3, n_lbfgs=1000)      # full loss

# B3
B3_SEEDS = (0, 1, 2)
B3_TRAIN = dict(n_adam=2000, lr=2e-3, n_lbfgs=1000)

QUICK = dict(n_adam=20, n_lbfgs=10)          # --quick: smoke test only


# ---------------------------------------------------------------------------
# Data, family and metrics
# ---------------------------------------------------------------------------
_CACHE = {}


def setup():
    """The nominal data of the paper (seed 0) and the StickSlip family."""
    if not _CACHE:
        t, U, Ud, truth, c, ref = pin.window()
        tk, yk = pin.make_data(t, truth)
        _CACHE.update(t=t, U=U, Ud=Ud, truth=truth, c=c, ref=ref, tk=tk, yk=yk,
                      fam=pin.make_family())
    return _CACHE


def rel_l2(a, b):
    return float(np.linalg.norm(a - b) / np.linalg.norm(b))


def slip_runs(t, v, thr=SLIP_THRESHOLD):
    """Maximal runs of v > thr on the grid t, as [first time, last time] pairs."""
    m = np.concatenate([[False], np.asarray(v) > thr, [False]])
    d = np.diff(m.astype(int))
    starts, ends = np.flatnonzero(d == 1), np.flatnonzero(d == -1) - 1
    return [[float(t[a]), float(t[b])] for a, b in zip(starts, ends)]


def slip_report(t, v):
    """Number of slips and, if there are exactly four, their start/end times
    against the true events (breakaway tau_1,3,5,7; arrest/exit tau_2,4,6,8)
    and against the runs of the true speed with the same threshold."""
    S = setup()
    runs = slip_runs(t, v)
    out = dict(n=len(runs), runs=runs)
    true_runs = slip_runs(S["t"], S["truth"]["v"])
    if len(runs) == 4:
        tau = np.asarray(S["ref"]["jump_times"])
        st, en = np.array([r[0] for r in runs]), np.array([r[1] for r in runs])
        out["start_minus_event_ms"] = (1e3 * (st - tau[0::2])).tolist()
        out["end_minus_event_ms"] = (1e3 * (en - tau[1::2])).tolist()
        if len(true_runs) == 4:
            ts, te = np.array([r[0] for r in true_runs]), np.array([r[1] for r in true_runs])
            out["start_minus_true_run_ms"] = (1e3 * (st - ts)).tolist()
            out["end_minus_true_run_ms"] = (1e3 * (en - te)).tolist()
    return out


def theta_errors(theta):
    ref = setup()["ref"]
    true = {"mu_s": ref["mu_s"], "mu_k": ref["mu_k"]}
    return {k: 100.0 * abs(theta[k] - true[k]) / true[k] for k in theta}


def state_metrics(delta_hat, v_hat):
    S = setup()
    return dict(rel_l2={"delta": rel_l2(delta_hat, S["truth"]["delta"]), "v": rel_l2(v_hat, S["truth"]["v"])},
                slips=slip_report(S["t"], v_hat))


def environment():
    import scipy
    return dict(dp.environment(), scipy=scipy.__version__)


# ---------------------------------------------------------------------------
# The regularized stick-slip-release law (B2 and the sanity check)
# ---------------------------------------------------------------------------
def regularized_rates(delta, v, U, Ud, mu_s, mu_k, fam, v_eps, v_s, l_eps=L_EPS, lib=torch):
    """(delta', v') of the regularized law; lib = torch (training) or numpy (scipy check)."""
    if lib is torch:
        sigmoid = torch.sigmoid
    else:
        from scipy.special import expit as sigmoid
    F = fam.k * delta + fam.c * (Ud - v)                      # spring force
    s_fit = sigmoid((fam.exit_at - (U - delta)) / l_eps)      # 1 inside the fit, 0 after the exit
    mu = mu_k + (mu_s - mu_k) * lib.exp(-(v / v_s) ** 2)      # Stribeck: mu_s at rest, mu_k sliding
    friction = s_fit * fam.normal * mu * lib.tanh(v / v_eps)
    return Ud - v, (F - fam.load - friction) / fam.mass


def creep_lift(t, x, runs, margin=0.005):
    """Lift of the pin before the first slip (up to 5 ms before the first run)."""
    if not runs:
        return None
    m = t <= runs[0][0] - margin
    return float(x[m][-1] - x[0]) if m.any() else None


def effective_breakaway(mu_s, mu_k, v_eps, v_s):
    """max over v >= 0 of mu(v) tanh(v / v_eps): the largest friction coefficient
    the regularized law can supply (= mu_s only in the limit v_eps / v_s -> 0)."""
    v = np.linspace(0.0, 0.2, 2_000_001)
    g = (mu_k + (mu_s - mu_k) * np.exp(-(v / v_s) ** 2)) * np.tanh(v / v_eps)
    i = int(np.argmax(g))
    return float(g[i]), float(v[i])


def simulate_regularized(mu_s, mu_k, v_eps, v_s, method="Radau"):
    """Integrate the regularized law from the true initial state on the 4 kHz grid."""
    from scipy.integrate import solve_ivp
    S = setup()
    t, U, Ud, fam = S["t"], S["U"], S["Ud"], S["fam"]

    def rhs(tt, y):
        dd, dv = regularized_rates(y[0], y[1], np.interp(tt, t, U), np.interp(tt, t, Ud),
                                   mu_s, mu_k, fam, v_eps, v_s, lib=np)
        return [dd, dv]

    y0 = [float(S["truth"]["delta"][0]), float(S["truth"]["v"][0])]
    t0 = time.perf_counter()
    sol = solve_ivp(rhs, (float(t[0]), float(t[-1])), y0, method=method, t_eval=t,
                    rtol=1e-8, atol=1e-10, max_step=1e-4)
    return sol, time.perf_counter() - t0


def sanity(out_dir):
    """The regularized law with the true theta, for every (v_eps, v_S)."""
    S = setup()
    t, U, truth, ref, fam = S["t"], S["U"], S["truth"], S["ref"], S["fam"]
    mu_s, mu_k = ref["mu_s"], ref["mu_k"]
    rows, sols = [], {}
    for v_eps in B2_V_EPS:
        for v_s in sorted((V_S_NOMINAL,) + V_S_TRY):
            sol, secs = simulate_regularized(mu_s, mu_k, v_eps, v_s)
            sols[(v_eps, v_s)] = sol
            row = dict(v_eps=v_eps, v_S=v_s, success=bool(sol.success), message=sol.message,
                       nfev=int(sol.nfev), seconds=secs)
            if sol.success and sol.y.shape[1] == len(t):
                delta, v = sol.y
                row.update(state_metrics(delta, v))
                x = U - delta
                exit_idx = np.flatnonzero(x >= fam.exit_at)
                row["exit_time"] = float(t[exit_idx[0]]) if len(exit_idx) else None
                row["creep_lift_before_first_slip_m"] = creep_lift(t, x, row["slips"]["runs"])
            mu_eff, v_at = effective_breakaway(mu_s, mu_k, v_eps, v_s)
            row["effective_breakaway_mu"] = mu_eff
            row["effective_breakaway_speed"] = v_at
            row["effective_breakaway_force_N"] = mu_eff * fam.normal + fam.load
            rows.append(row)
            print(f"[sanity] v_eps {v_eps:g}  v_S {v_s:g}: slips {row.get('slips', {}).get('n')}, "
                  f"rel L2 delta {row.get('rel_l2', {}).get('delta', float('nan')):.4g}, "
                  f"v {row.get('rel_l2', {}).get('v', float('nan')):.4g}, mu_eff {mu_eff:.4f} "
                  f"({secs:.0f} s, {sol.nfev} evaluations)", flush=True)
    # cross-check of the integration: LSODA for the nominal v_S
    cross = []
    for v_eps in B2_V_EPS:
        sol_r = sols[(v_eps, V_S_NOMINAL)]
        sol_l, secs = simulate_regularized(mu_s, mu_k, v_eps, V_S_NOMINAL, method="LSODA")
        ok = sol_l.success and sol_r.success and sol_l.y.shape == sol_r.y.shape
        cross.append(dict(v_eps=v_eps, v_S=V_S_NOMINAL, lsoda_success=bool(sol_l.success), lsoda_seconds=secs,
                          max_abs_diff_delta=float(np.max(np.abs(sol_l.y[0] - sol_r.y[0]))) if ok else None,
                          max_abs_diff_v=float(np.max(np.abs(sol_l.y[1] - sol_r.y[1]))) if ok else None,
                          lsoda_slips=slip_report(t, sol_l.y[1])["n"] if sol_l.success else None,
                          radau_slips=slip_report(t, sol_r.y[1])["n"] if sol_r.success else None))
        print(f"[sanity] LSODA cross-check v_eps {v_eps:g}: {cross[-1]}", flush=True)
    true_runs = slip_runs(t, truth["v"])
    out = dict(true_theta=dict(mu_s=mu_s, mu_k=mu_k), l_eps=L_EPS, true_runs=true_runs,
               true_events=ref["jump_times"],
               true_creep_lift_before_first_slip_m=creep_lift(t, truth["x"], true_runs),
               true_exit_time=float(t[np.flatnonzero(truth["x"] >= fam.exit_at)[0]]),
               rows=rows, lsoda_cross_check=cross,
               choice={f"{v:g}": choose_v_s(rows, v) for v in B2_V_EPS}, environment=environment())
    out_dir.mkdir(parents=True, exist_ok=True)
    with open(out_dir / "sanity.json", "w") as f:
        json.dump(out, f, indent=1, default=float)
    print("[sanity] v_S used by B2:", out["choice"])
    return out


def choose_v_s(rows, v_eps):
    """v_S used by B2 for this v_eps: the nominal 0.01 m/s if the regularized law
    with the true theta reproduces the four stick-slip cycles (exactly four runs
    of v > 0.05 m/s); otherwise the one of 0.005, 0.02 m/s that does (the smaller
    relative L2 error of delta if both do); if none does, the nominal 0.01 m/s."""
    def ok(r):
        return r.get("slips", {}).get("n") == 4
    nominal = next(r for r in rows if r["v_eps"] == v_eps and r["v_S"] == V_S_NOMINAL)
    if ok(nominal):
        return dict(v_S=V_S_NOMINAL, reason="nominal law reproduces 4 slips")
    alt = [r for r in rows if r["v_eps"] == v_eps and r["v_S"] in V_S_TRY and ok(r)]
    if alt:
        best = min(alt, key=lambda r: r["rel_l2"]["delta"])
        return dict(v_S=best["v_S"], reason=f"nominal law gives {nominal.get('slips', {}).get('n')} slips; "
                                            f"v_S = {best['v_S']:g} gives 4")
    return dict(v_S=V_S_NOMINAL, reason=f"no v_S in {sorted((V_S_NOMINAL,) + V_S_TRY)} gives 4 slips; "
                                        f"nominal kept")


def fit_law(out_dir, v_eps):
    """Extra diagnostic for B2 (not a PINN): the data fit that the regularized law
    itself gives. theta = (mu_s, mu_k) minimizing the normalized data loss
    mean_k ((delta(t_k) - y_k) / 5e-5)^2 of the exact ODE solution (LSODA, rtol
    1e-8, atol 1e-10, max_step 1e-4, from the true initial state, v_S of the
    sanity check), by Nelder-Mead from three starts. The objective is rugged in
    theta (slip times shift with theta), so this is a local search."""
    from scipy.optimize import minimize
    S = setup()
    t, yk, ys = S["t"], S["yk"][:, 0], float(pin.CFG["y_scale"][0])
    idx = np.arange(0, len(t), pin.SUBSAMPLE)                  # tk = t[::4]
    assert np.array_equal(t[idx], S["tk"])
    v_s = b2_v_s(out_dir, v_eps)
    cache = {}

    def data_loss(th):
        mu_s, mu_k = float(th[0]), float(th[1])
        if not (0.2 <= mu_s <= 0.8 and 0.1 <= mu_k <= 0.6):
            return 1e12
        key = (round(mu_s, 12), round(mu_k, 12))
        if key not in cache:
            sol, _ = simulate_regularized(mu_s, mu_k, v_eps, v_s, method="LSODA")
            ok = sol.success and sol.y.shape[1] == len(t)
            cache[key] = (float(np.mean(((sol.y[0][idx] - yk) / ys) ** 2)) if ok else 1e12, sol if ok else None)
        return cache[key][0]

    t0 = time.perf_counter()
    starts = [(0.45, 0.30), (0.37, 0.24), (0.50, 0.30)]
    runs = []
    for x0 in starts:
        res = minimize(data_loss, np.array(x0), method="Nelder-Mead",
                       options=dict(initial_simplex=np.array([x0, (x0[0] + 0.02, x0[1]), (x0[0], x0[1] + 0.02)]),
                                    xatol=1e-4, fatol=1e-3, maxfev=120))
        runs.append(dict(start=list(x0), theta=res.x.tolist(), data_loss=float(res.fun), nfev=int(res.nfev)))
        print(f"[fitlaw] v_eps {v_eps:g}: start {x0} -> theta {np.round(res.x, 4).tolist()}, "
              f"data loss {res.fun:.4g} ({res.nfev} evaluations)", flush=True)
    best = min(runs, key=lambda r: r["data_loss"])
    sol = cache[(round(best["theta"][0], 12), round(best["theta"][1], 12))][1]
    out = dict(v_eps=v_eps, v_S=v_s, starts=runs, best_theta=dict(mu_s=best["theta"][0], mu_k=best["theta"][1]),
               best_data_loss=best["data_loss"], data_loss_at_true_theta=data_loss((0.45, 0.30)),
               theta_rel_err_pct=theta_errors(dict(mu_s=best["theta"][0], mu_k=best["theta"][1])),
               seconds=time.perf_counter() - t0, n_simulations=len(cache), environment=environment())
    if sol is not None:
        out.update(state_metrics(sol.y[0], sol.y[1]))
    with open(out_dir / f"fitlaw_veps{v_eps:g}.json", "w") as f:
        json.dump(out, f, indent=1, default=float)
    return out


def b2_v_s(out_dir, v_eps):
    """v_S chosen by the sanity check (out_dir/sanity.json, else results/single/sanity.json)."""
    for path in (out_dir / "sanity.json", OUT / "sanity.json"):
        if path.exists():
            return float(json.load(open(path))["choice"][f"{v_eps:g}"]["v_S"])
    raise RuntimeError("missing sanity.json: run `python3 pin_single.py sanity` first")


# ---------------------------------------------------------------------------
# B2: one network with the regularized law
# ---------------------------------------------------------------------------
class RegularizedPINN(torch.nn.Module):
    """xi_hat(t) = N_w(t / T) = (delta, v), one network on [0, T]."""

    def __init__(self, fam, tk, yk, y_scale, n_colloc, v_eps, v_s, l_eps=L_EPS,
                 width=B2_WIDTH, depth=B2_DEPTH, seed=0):
        super().__init__()
        torch.manual_seed(seed)
        self.fam, self.T = fam, float(fam.T)
        self.v_eps, self.v_s, self.l_eps = float(v_eps), float(v_s), float(l_eps)
        self.net = dp.IntervalNet(2, fam.state_scale, width, depth)
        self.theta_names = list(fam.theta_spec)
        raw = []
        for name in self.theta_names:                 # theta = lo + (hi - lo) sigmoid(raw), as in DAPINN
            init, lo, hi = fam.theta_spec[name]
            p = min(max((init - lo) / (hi - lo), 1e-4), 1 - 1e-4)
            raw.append(math.log(p / (1 - p)))
        self.theta_raw = torch.nn.Parameter(torch.tensor(raw))
        self.register_buffer("s_data", torch.as_tensor(np.asarray(tk, dtype=float) / self.T).reshape(-1, 1))
        self.register_buffer("y_data", torch.as_tensor(np.asarray(yk, dtype=float)).reshape(-1))
        self.y_scale = float(np.asarray(y_scale, dtype=float).reshape(-1)[0])
        s = ((torch.arange(n_colloc) + 0.5) / n_colloc).reshape(-1, 1)
        self.register_buffer("s_colloc", s)
        with torch.no_grad():                         # the input at the (fixed) collocation times
            tc = s[:, 0] * self.T
            self.register_buffer("U_c", fam.U(tc).clone())
            self.register_buffer("Ud_c", fam.Ud(tc).clone())
        self.register_buffer("rate_scale", torch.as_tensor(np.asarray(fam.rate_scale, dtype=float)))
        self.lam = B2_WEIGHT

    def theta(self):
        out = {}
        for k, name in enumerate(self.theta_names):
            _, lo, hi = self.fam.theta_spec[name]
            out[name] = lo + (hi - lo) * torch.sigmoid(self.theta_raw[k])
        return out

    def theta_values(self):
        return {k: float(v.detach()) for k, v in self.theta().items()}

    def xi_and_rate(self, s):
        """N_w(s) and dN_w/ds, propagated layer by layer (forward mode, exact):
        the same network as self.net(s), with its derivative in one pass."""
        x, dx = 2.0 * s - 1.0, torch.full_like(s, 2.0)
        for layer in self.net.hidden:
            x = torch.tanh(layer(x))
            dx = (1.0 - x ** 2) * (dx @ layer.weight.T)
        return self.net.out(x) * self.net.scale, (dx @ self.net.out.weight.T) * self.net.scale

    def loss(self):
        r = (self.net(self.s_data)[:, 0] - self.y_data) / self.y_scale
        l_data = (r ** 2).mean()
        if self.lam == 0.0:                           # stage A: data only
            return l_data, {"data": l_data}
        th = self.theta()
        xi, dxi_ds = self.xi_and_rate(self.s_colloc)
        dd, dv = regularized_rates(xi[:, 0], xi[:, 1], self.U_c, self.Ud_c, th["mu_s"], th["mu_k"],
                                   self.fam, self.v_eps, self.v_s, self.l_eps)
        res = (dxi_ds / self.T - torch.stack([dd, dv], 1)) / self.rate_scale
        l_flow = (res ** 2).sum(1).mean()
        return l_data + self.lam * l_flow, {"data": l_data, "flow": l_flow}

    def evaluate(self, t):
        with torch.no_grad():
            return self.net(torch.as_tensor(np.asarray(t, dtype=float) / self.T).reshape(-1, 1)).numpy()


# ---------------------------------------------------------------------------
# B3: one data-only network for the deflection
# ---------------------------------------------------------------------------
class DataOnlyNet(torch.nn.Module):
    def __init__(self, tk, yk, y_scale, T, width=64, depth=3, seed=0):
        super().__init__()
        torch.manual_seed(seed)
        self.T = float(T)
        self.net = dp.IntervalNet(1, [0.01], width, depth)
        self.register_buffer("s_data", torch.as_tensor(np.asarray(tk, dtype=float) / self.T).reshape(-1, 1))
        self.register_buffer("y_data", torch.as_tensor(np.asarray(yk, dtype=float)).reshape(-1))
        self.y_scale = float(np.asarray(y_scale, dtype=float).reshape(-1)[0])

    def loss(self):
        r = (self.net(self.s_data)[:, 0] - self.y_data) / self.y_scale
        l_data = (r ** 2).mean()
        return l_data, {"data": l_data}

    def evaluate(self, t, Ud):
        """delta_hat(t) and the kinematic speed v_hat = U'(t) - d delta_hat / dt."""
        s = torch.as_tensor(np.asarray(t, dtype=float) / self.T).reshape(-1, 1).requires_grad_(True)
        d = self.net(s)[:, 0]
        dd_dt = torch.autograd.grad(d.sum(), s)[0][:, 0] / self.T
        return d.detach().numpy(), np.asarray(Ud) - dd_dt.detach().numpy()


# ---------------------------------------------------------------------------
# The trainings
# ---------------------------------------------------------------------------
def tasks():
    """Every training, longest first (better load balance over two workers)."""
    out = {}
    for N in sorted(B1_N, reverse=True):
        for r in B1_SEEDS:
            out[f"b1_N{N}_r{r}"] = dict(kind="b1", N=N, seed=r)
        if N in B2_N:
            for v_eps in B2_V_EPS:
                for seed in B2_SEEDS:
                    out[f"b2_N{N}_veps{v_eps:g}_s{seed}"] = dict(kind="b2", N=N, v_eps=v_eps, seed=seed)
    for seed in B3_SEEDS:
        out[f"b3_s{seed}"] = dict(kind="b3", seed=seed)
    return out


def _cfg(base, quick):
    return dict(base, **QUICK) if quick else dict(base)


def run_b1(spec, quick):
    """The J = 0 candidate of Algorithm 1 (mode S, no jump), as in dapinn_pin._train_one."""
    S = setup()
    train_cfg = _cfg(pin.TRAIN, quick)
    t0 = time.perf_counter()
    model = dp.DAPINN(S["fam"], "S", (), S["tk"], S["yk"], pin.CFG["y_scale"], n_colloc=spec["N"],
                      seed=spec["seed"], weights=pin.CFG["weights"])
    dp.set_jump_times(model, np.zeros(0))
    loss, terms = dp.train(model, **train_cfg)
    secs = time.perf_counter() - t0
    xi, _ = model.trajectory(S["t"])
    theta = model.theta_values()
    entry = dict(loss=loss, terms=terms, theta=theta, theta_rel_err_pct=theta_errors(theta),
                 seconds=secs, train=train_cfg, n_colloc=spec["N"], width=32, depth=2,
                 colloc_spacing_ms=1e3 * pin.CFG["T"] / spec["N"], **state_metrics(xi[:, 0], xi[:, 1]))
    if spec["N"] == 64 and spec["seed"] == 0 and not quick:
        entry["paper_loss"] = PAPER_J0_LOSS
        entry["reproduces_paper_exactly"] = bool(loss == PAPER_J0_LOSS)
    return entry, dict(delta_hat=xi[:, 0], v_hat=xi[:, 1])


def run_b2(spec, quick, out_dir):
    S = setup()
    v_s = b2_v_s(out_dir, spec["v_eps"])
    cfg_a, cfg_b = _cfg(STAGE_A, quick), _cfg(STAGE_B, quick)
    t0 = time.perf_counter()
    model = RegularizedPINN(S["fam"], S["tk"], S["yk"], pin.CFG["y_scale"], spec["N"], spec["v_eps"], v_s,
                            seed=spec["seed"])
    model.lam = 0.0                                   # stage A: data only
    loss_a, terms_a = dp.train(model, **cfg_a)
    secs_a = time.perf_counter() - t0
    xi_a = model.evaluate(S["t"])
    model.lam = B2_WEIGHT                             # stage B: full loss from the warm start
    with torch.no_grad():                             # (xi_and_rate needs no autograd)
        full_a, terms_full_a = model.loss()
    loss, terms = dp.train(model, **cfg_b)
    secs = time.perf_counter() - t0
    xi = model.evaluate(S["t"])
    theta = model.theta_values()
    entry = dict(loss=loss, terms=terms, theta=theta, theta_rel_err_pct=theta_errors(theta), seconds=secs,
                 n_colloc=spec["N"], v_eps=spec["v_eps"], v_S=v_s, l_eps=L_EPS, width=B2_WIDTH, depth=B2_DEPTH,
                 weight_flow=B2_WEIGHT, train_stage_a=cfg_a, train_stage_b=cfg_b,
                 colloc_spacing_ms=1e3 * pin.CFG["T"] / spec["N"],
                 stage_a=dict(loss_data=loss_a, seconds=secs_a, full_loss_at_end=float(full_a.detach()),
                              terms_at_end={k: float(v.detach()) for k, v in terms_full_a.items()},
                              rel_l2_delta=rel_l2(xi_a[:, 0], S["truth"]["delta"])),
                 **state_metrics(xi[:, 0], xi[:, 1]))
    return entry, dict(delta_hat=xi[:, 0], v_hat=xi[:, 1])


def run_b3(spec, quick):
    S = setup()
    train_cfg = _cfg(B3_TRAIN, quick)
    t0 = time.perf_counter()
    model = DataOnlyNet(S["tk"], S["yk"], pin.CFG["y_scale"], pin.CFG["T"], seed=spec["seed"])
    loss, terms = dp.train(model, **train_cfg)
    secs = time.perf_counter() - t0
    delta_hat, v_hat = model.evaluate(S["t"], S["Ud"])
    entry = dict(loss=loss, terms=terms, seconds=secs, train=train_cfg, width=64, depth=3,
                 **state_metrics(delta_hat, v_hat))
    return entry, dict(delta_hat=delta_hat, v_hat=v_hat)


def run_task(name, spec, quick, out_dir):
    if spec["kind"] == "b1":
        entry, curves = run_b1(spec, quick)
    elif spec["kind"] == "b2":
        entry, curves = run_b2(spec, quick, out_dir)
    else:
        entry, curves = run_b3(spec, quick)
    entry = dict(name=name, spec=spec, quick=quick, **entry, environment=environment())
    return entry, curves


def short(entry):
    th = entry.get("theta")
    return (f"loss {entry['loss']:.4g}, rel L2 delta {entry['rel_l2']['delta']:.4g}, v {entry['rel_l2']['v']:.4g}, "
            f"slips {entry['slips']['n']}" + (f", theta {({k: round(v, 4) for k, v in th.items()})}" if th else "")
            + f" ({entry['seconds']:.0f} s)")


def worker(names, out_dir, quick):
    """Run the tasks not done yet; a lock file per task lets two workers share the list."""
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "curves").mkdir(exist_ok=True)
    locks = out_dir / "locks"
    locks.mkdir(exist_ok=True)
    all_tasks = tasks()
    S = setup()
    for name in names:
        if (out_dir / f"{name}.json").exists():
            continue
        lock = locks / f"{name}.lock"
        try:
            fd = os.open(lock, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
        except FileExistsError:
            continue
        os.write(fd, f"{os.getpid()}\n".encode())
        os.close(fd)
        try:
            print(f"[{time.strftime('%H:%M:%S')}] pid {os.getpid()} start {name}", flush=True)
            entry, curves = run_task(name, all_tasks[name], quick, out_dir)
            np.savez(out_dir / "curves" / f"{name}.npz", t=S["t"], **curves)
            tmp = out_dir / f".{name}.json.tmp"
            with open(tmp, "w") as f:
                json.dump(entry, f, indent=1, default=float)
            os.replace(tmp, out_dir / f"{name}.json")
            print(f"[{time.strftime('%H:%M:%S')}] pid {os.getpid()} done  {name}: {short(entry)}", flush=True)
        except Exception:
            print(f"[{time.strftime('%H:%M:%S')}] pid {os.getpid()} FAILED {name}\n{traceback.format_exc()}",
                  flush=True)
        finally:
            lock.unlink(missing_ok=True)


# ---------------------------------------------------------------------------
# Summary
# ---------------------------------------------------------------------------
def fine_flow_loss(entry, curves):
    """The flow loss of a trained B1/B2 surrogate re-evaluated on the 4 kHz grid
    (5921 points instead of the N collocation points), with the time derivatives
    from central differences (np.gradient) of the saved curves delta_hat, v_hat.
    For N = 2960 the collocation times are the odd grid points, so the same
    computation restricted to them checks the finite differences against the
    trained L_flow."""
    S = setup()
    t, U, Ud, fam = S["t"], S["U"], S["Ud"], S["fam"]
    d, v = np.asarray(curves["delta_hat"]), np.asarray(curves["v_hat"])
    kind = entry["spec"]["kind"]
    if kind == "b1":                                   # mode S of dapinn_pin.StickSlip.f
        f1, f2 = Ud - v, np.zeros_like(v)
    elif kind == "b2":
        th = entry["theta"]
        f1, f2 = regularized_rates(d, v, U, Ud, th["mu_s"], th["mu_k"], fam, entry["v_eps"], entry["v_S"],
                                   entry.get("l_eps", L_EPS), lib=np)
    else:
        return None
    r2 = (((np.gradient(d, t) - f1) / fam.rate_scale[0]) ** 2 + ((np.gradient(v, t) - f2) / fam.rate_scale[1]) ** 2)
    out = dict(flow_fine_grid=float(r2.mean()), flow_trained=entry["terms"]["flow"])
    if entry["spec"].get("N") == 2960:
        out["flow_fd_at_collocation_points"] = float(r2[1::2].mean())
    return out


def summary(out_dir):
    entries = {}
    for name in tasks():
        p = out_dir / f"{name}.json"
        if p.exists():
            entries[name] = json.load(open(p))
    rows = []
    for name, e in entries.items():
        row = dict(name=name, kind=e["spec"]["kind"], seed=e["spec"]["seed"], N=e["spec"].get("N"),
                   v_eps=e.get("v_eps"), v_S=e.get("v_S"), loss=e["loss"], terms=e["terms"],
                   theta=e.get("theta"), theta_rel_err_pct=e.get("theta_rel_err_pct"),
                   rel_l2_delta=e["rel_l2"]["delta"], rel_l2_v=e["rel_l2"]["v"], slips=e["slips"]["n"],
                   slip_runs=e["slips"]["runs"], seconds=e["seconds"])
        for k in ("start_minus_event_ms", "end_minus_event_ms", "start_minus_true_run_ms", "end_minus_true_run_ms"):
            if k in e["slips"]:
                row[k] = e["slips"][k]
        cpath = out_dir / "curves" / f"{name}.npz"
        if cpath.exists():
            c = np.load(cpath)
            row["fine_grid"] = fine_flow_loss(e, c)
            row["max_v_hat_per_run"] = [float(np.max(c["v_hat"][(c["t"] >= a) & (c["t"] <= b)]))
                                        for a, b in e["slips"]["runs"]]
        if "stage_a" in e:
            row["stage_a"] = e["stage_a"]
        rows.append(row)
    groups = {}
    for r in rows:
        key = (r["kind"], r["N"], r["v_eps"])
        groups.setdefault(key, []).append(r)
    best = []
    for (kind, N, v_eps), rs in groups.items():
        b = min(rs, key=lambda r: r["loss"])
        best.append(dict(kind=kind, N=N, v_eps=v_eps, n_runs=len(rs), best_seed=b["seed"], best_loss=b["loss"],
                         best=b, losses=[r["loss"] for r in rs],
                         rel_l2_delta_all=[r["rel_l2_delta"] for r in rs], rel_l2_v_all=[r["rel_l2_v"] for r in rs],
                         slips_all=[r["slips"] for r in rs]))
    ref_path = HERE / "results" / "pin_paper.json"
    reference = None
    if ref_path.exists():
        p = json.load(open(ref_path))
        reference = dict(loss=p["loss"], terms=p["terms"], theta=p["theta"], rel_l2=p["rel_l2"],
                         jump_time_error_ms=p["jump_time_error_ms"], J=p["J"], n_colloc_total=64 * (p["J"] + 1))
    S = setup()
    out = dict(settings=dict(B1_N=B1_N, B1_SEEDS=B1_SEEDS, B2_N=B2_N, B2_V_EPS=B2_V_EPS, B2_SEEDS=B2_SEEDS,
                             L_EPS=L_EPS, STAGE_A=STAGE_A, STAGE_B=STAGE_B, B3_SEEDS=B3_SEEDS, B3_TRAIN=B3_TRAIN,
                             B1_TRAIN=pin.TRAIN, y_scale=pin.CFG["y_scale"], rate_scale=S["fam"].rate_scale,
                             slip_threshold=SLIP_THRESHOLD, K=len(S["tk"]), grid=len(S["t"])),
               true_runs=slip_runs(S["t"], S["truth"]["v"]), true_events=S["ref"]["jump_times"],
               input_runs_Ud_above_threshold=slip_runs(S["t"], S["Ud"]),
               htpinn_paper=reference, rows=rows, best_of_seeds=best)
    if (out_dir / "sanity.json").exists():
        san = json.load(open(out_dir / "sanity.json"))
        out["sanity"] = dict(choice=san["choice"], rows=[{k: r.get(k) for k in (
            "v_eps", "v_S", "rel_l2", "effective_breakaway_mu", "exit_time", "creep_lift_before_first_slip_m")}
            | {"slips": r.get("slips", {}).get("n")} for r in san["rows"]])
    fits = {}
    for v_eps in B2_V_EPS:
        p = out_dir / f"fitlaw_veps{v_eps:g}.json"
        if p.exists():
            d = json.load(open(p))
            fits[f"{v_eps:g}"] = {k: d.get(k) for k in ("v_S", "best_theta", "theta_rel_err_pct", "best_data_loss",
                                                       "data_loss_at_true_theta", "rel_l2", "starts")}
            fits[f"{v_eps:g}"]["slips"] = d.get("slips")
    if fits:
        out["fitlaw"] = fits
    with open(out_dir / "summary.json", "w") as f:
        json.dump(out, f, indent=1, default=float)
    with open(out_dir / "summary.json", "w") as f:
        json.dump(out, f, indent=1, default=float)
    for r in rows:
        print(f"{r['name']:28s} loss {r['loss']:.4g}  delta {r['rel_l2_delta']:.4g}  v {r['rel_l2_v']:.4g}  "
              f"slips {r['slips']}  theta {r['theta']}  {r['seconds']:.0f} s")
    print("best of seeds:")
    for b in best:
        print(f"  {b['kind']} N {b['N']} v_eps {b['v_eps']}: seed {b['best_seed']}, loss {b['best_loss']:.4g}, "
              f"delta {b['best']['rel_l2_delta']:.4g}, v {b['best']['rel_l2_v']:.4g}, slips {b['best']['slips']}")
    return out


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("command", choices=["sanity", "run", "summary", "fitlaw"])
    parser.add_argument("--only", nargs="*", default=None, help="task names (default: all)")
    parser.add_argument("--v-eps", type=float, default=None, help="fitlaw: one v_eps (default: both)")
    parser.add_argument("--quick", action="store_true", help="smoke test: a few iterations")
    parser.add_argument("--out", default=None, help="output folder (default results/single)")
    args = parser.parse_args()
    out_dir = Path(args.out) if args.out else OUT
    if args.command == "sanity":
        sanity(out_dir)
    elif args.command == "run":
        names = args.only if args.only else list(tasks())
        unknown = [n for n in names if n not in tasks()]
        if unknown:
            raise SystemExit(f"unknown tasks {unknown}; known: {list(tasks())}")
        worker(names, out_dir, args.quick)
    elif args.command == "fitlaw":
        for v_eps in ([args.v_eps] if args.v_eps else B2_V_EPS):
            fit_law(out_dir, v_eps)
    else:
        summary(out_dir)


if __name__ == "__main__":
    main()
