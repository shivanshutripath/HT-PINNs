#!/usr/bin/env python3
"""exp_baselines.py -- single smooth networks versus one network per flow interval
(Section 5.1.4 of the paper).

The analogue of the single- versus multi-network comparison of Haghighat et al. (CMAME 2021).
All methods use the default bouncing-ball dataset (seed 0, K = 40 height samples at uniformly
random times, noise standard deviation config.NOISE = 0.05 m) and are scored against the exact rigid solution
(which is used for evaluation only):

  (1) ours: Algorithm 1 with the default settings of config.py (J = 0, 1, ..., one candidate
      each, stopping at the first accepted J); it returns the J = 3 HybridPINN (4 networks 32x2);
  (2) data-only network: ONE tanh MLP q_hat(t) (input t/T, width 64, depth 3) fitted to the
      samples only; v_hat = d q_hat / dt by differentiation of the network; no estimate of mu;
  (3) single-network PINN with a compliant (Kelvin-Voigt) contact model: one MLP t -> (q, v),
      residual e = (q_dot - v, v_dot + g - 1[q<0](-k q - c v)), c = 2 zeta sqrt(k),
      zeta = -ln(mu)/sqrt(pi^2 + ln(mu)^2) (restitution of the linear contact = mu), mu trainable
      in M = [0.3, 1]; 4000 equally spaced collocation points; width 64, depth 3; k in {1e3, 1e4} s^-2.
      Compute budget (one core shared with other studies): the flow weight is scanned in {1e4, 1e2, 1}
      for k = 1e4 only, and k = 1e3 uses the flow weight with the best final data fit at k = 1e4; the
      width-128 depth-4 network (about 3x the cost) is trained only with --big, at the configuration
      with the best final data fit.  All selections use the data only;
  (4) the compliant ODE itself at mu* (scipy solve_ivp, Radau, event-based switching between flight
      and contact): the model error of baseline (3), i.e. its best case; plus, as a diagnostic, the
      output-error fit of the compliant ODE (mu minimizing the data misfit; LSODA, data only).

Outputs: results/baselines.json, results/table_baselines.tex (main table),
results/table_baselines_scan.tex (all compliant-PINN runs).  Figure: make_figures.py.
Every training run is cached in results/baselines_runs/ (json + state dict) and skipped when the
cache exists; --force retrains, --assemble only rebuilds the json and the tables.

Run:  cd code && KMP_DUPLICATE_LIB_OK=TRUE python3 exp_baselines.py > results/logs/baselines.log 2>&1
"""
import argparse
import json
import math
import os
import sys
import time

CODE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, CODE)

import numpy as np  # noqa: E402
import torch  # noqa: E402
from scipy.integrate import solve_ivp  # noqa: E402
from scipy.optimize import minimize_scalar  # noqa: E402

import config as cfg  # noqa: E402  (float64, one thread per process)
from hpinn import (BatchedMLP, HybridPINN, ball_data, ball_errors, environment,  # noqa: E402
                   infer_structure, save_json, train)

# =============================================================================
# Settings (everything else comes from config.py)
# =============================================================================
DATA_SEED = 0
LAM_DATA = 1.0 / cfg.NOISE ** 2                  # same data weight for every method
TG = np.linspace(0.0, cfg.T, 20001)              # evaluation grid, as in hpinn.ball_errors

OURS = dict(model=dict(width=cfg.WIDTH, depth=cfg.DEPTH, act=cfg.ACT, n_colloc=cfg.N_COLLOC,
                       weights=cfg.weights(cfg.NOISE), mu_init=cfg.MU_INIT),
            train=dict(cfg.TRAIN), J_max=cfg.J_MAX,
            delta_tol=cfg.DELTA_TOL, kappa=cfg.KAPPA, rms_floor=cfg.RMS_FLOOR, seed=0)
DATAONLY = dict(width=64, depth=3, act="tanh", seed=0, lam_data=LAM_DATA,
                train=dict(n_adam=10000, lr=1e-3, lr_final=1e-5, n_lbfgs=2000, n_lbfgs_fixed=0))
COMPLIANT = dict(ks=(1e4, 1e3), scan_k=1e4, lam_flows=(1e4, 1e2, 1.0), arch=(64, 3), arch_big=(128, 4),
                 n_colloc=4000, lam_data=LAM_DATA, lam_init=cfg.LAMBDA_PHYS, mu_init=cfg.MU_INIT,
                 seed=0, train=dict(n_adam=20000, lr=1e-3, lr_final=1e-5, n_lbfgs=5000,
                                    n_lbfgs_fixed=0),
                 protocol=("compute budget: the flow weight is scanned for k = scan_k only; every other k "
                           "uses the flow weight with the smallest final rms data misfit at scan_k; the "
                           "width-128 depth-4 run (option --big) uses the (k, flow weight) with the smallest "
                           "final rms data misfit among the width-64 depth-3 runs"),
                 selection="smallest final rms data misfit (data only)")
ODE = dict(method="Radau", rtol=1e-10, atol=1e-12, max_step=1e-4,
           switching="flight/contact phases integrated separately, switched at events q = 0")
ODE_FIT = dict(ODE, method="LSODA")              # output-error diagnostic (many solves)

FAM = cfg.family()
REF = cfg.reference()
XS, _ = REF.state(TG)


def log(*a):
    print(time.strftime("[%H:%M:%S]"), *a, flush=True)


def n_trainable(model):
    return int(sum(p.numel() for p in model.parameters() if p.requires_grad))


def subsample_history(hist, every=500):
    keep = [i for i, it in enumerate(hist["it"]) if it % every == 0 or hist["stage"][i] == "final"
            or (i + 1 < len(hist["stage"]) and hist["stage"][i + 1] != hist["stage"][i])]
    return dict(it=[hist["it"][i] for i in keep], stage=[hist["stage"][i] for i in keep],
                total=[hist["total"][i] for i in keep], terms=[hist["terms"][i] for i in keep],
                mu=[hist["mu"][i] for i in keep], time=[hist["time"][i] for i in keep])


# =============================================================================
# Baseline models
# =============================================================================
class DataOnlyNet(torch.nn.Module):
    """One tanh MLP q_hat(t) on [0, T] (input s = t/T); trained on the data term only."""

    def __init__(self, t_data, y_data, width=64, depth=3, act="tanh", seed=0, lam_data=LAM_DATA):
        super().__init__()
        self.T = FAM.T
        self.net = BatchedMLP(1, 1, width, depth, act, out_scale=[FAM.state_scale[0]], seed=seed)
        self.register_buffer("s_data", torch.as_tensor(np.asarray(t_data, float) / self.T).view(1, -1))
        self.register_buffer("y_data", torch.as_tensor(np.asarray(y_data, float).reshape(-1)))
        self.lam_data = float(lam_data)

    def loss(self):
        y, _ = self.net(self.s_data)
        data = ((y[0, :, 0] - self.y_data) ** 2).mean()
        return self.lam_data * data, {"data": data}

    def predict(self, t):
        """(N, 2): q_hat and v_hat = d q_hat / dt."""
        with torch.no_grad():
            y, dy = self.net(torch.as_tensor(np.asarray(t, float) / self.T).view(1, -1))
        return np.stack([y[0, :, 0].numpy(), dy[0, :, 0].numpy() / self.T], -1)

    def mu_value(self):
        return np.zeros(0)

    def tau_value(self):
        return np.zeros(0)


def contact_damping(k, mu):
    """zeta and c = 2 zeta sqrt(k) of the linear spring-damper contact with restitution mu."""
    lm = torch.log(mu) if torch.is_tensor(mu) else math.log(mu)
    zeta = -lm / ((math.pi ** 2 + lm ** 2) ** 0.5)
    return zeta, 2.0 * zeta * math.sqrt(k)


class CompliantPINN(torch.nn.Module):
    """One tanh MLP t -> (q, v) on [0, T] with the compliant contact model; mu trainable in M."""

    def __init__(self, k, t_data, y_data, width=64, depth=3, n_colloc=4000, lam_data=LAM_DATA,
                 lam_flow=1e4, lam_init=1e4, mu_init=0.5, seed=0):
        super().__init__()
        self.k, self.g, self.T = float(k), FAM.g, FAM.T
        self.net = BatchedMLP(1, 2, width, depth, "tanh", out_scale=FAM.state_scale, seed=seed)
        self.lo, self.hi = (float(b) for b in FAM.mu_box[0])
        p = min(max((mu_init - self.lo) / (self.hi - self.lo), 1e-6), 1.0 - 1e-6)
        self.mu_raw = torch.nn.Parameter(torch.tensor([math.log(p / (1.0 - p))]))
        self.register_buffer("xi0", torch.as_tensor(FAM.xi0, dtype=torch.float64))
        self.register_buffer("s_colloc", torch.linspace(0.0, 1.0, n_colloc).view(1, -1))
        self.register_buffer("s_data", torch.as_tensor(np.asarray(t_data, float) / self.T).view(1, -1))
        self.register_buffer("y_data", torch.as_tensor(np.asarray(y_data, float).reshape(-1)))
        self.lam = dict(data=float(lam_data), flow=float(lam_flow), init=float(lam_init))

    def mu(self):
        return self.lo + (self.hi - self.lo) * torch.sigmoid(self.mu_raw)

    def fields(self, s):
        """q, v and the residual e (N, 2) at normalized times s (1, N)."""
        y, dy = self.net(s)
        q, v = y[0, :, 0], y[0, :, 1]
        qd, vd = dy[0, :, 0] / self.T, dy[0, :, 1] / self.T
        _, c = contact_damping(self.k, self.mu()[0])
        force = torch.where(q < 0, -self.k * q - c * v, torch.zeros_like(q))
        return q, v, torch.stack([qd - v, vd + self.g - force], -1)

    def loss_terms(self):
        _, _, e = self.fields(self.s_colloc)
        y, _ = self.net(self.s_data)
        y0, _ = self.net(torch.zeros(1, 1))
        return dict(data=((y[0, :, 0] - self.y_data) ** 2).mean(), flow=(e ** 2).sum(-1).mean(),
                    init=((y0[0, 0] - self.xi0) ** 2).sum())

    def loss(self):
        terms = self.loss_terms()
        return sum(self.lam[a] * b for a, b in terms.items()), terms

    def predict(self, t):
        """(N, 2) state and (N,) residual norm |e| at the times t."""
        with torch.no_grad():
            q, v, e = self.fields(torch.as_tensor(np.asarray(t, float) / self.T).view(1, -1))
        return np.stack([q.numpy(), v.numpy()], -1), e.norm(dim=-1).numpy()

    def mu_value(self):
        return self.mu().detach().numpy().copy()

    def tau_value(self):
        return np.zeros(0)


# =============================================================================
# The compliant ODE (reference solution of baseline (3)'s model)
# =============================================================================
class CompliantODE:
    """q'' = -g + 1[q<0](-k q - c q'), integrated phase by phase (flight / contact) with event
    detection at q = 0, so that the discontinuous right-hand side is never stepped over."""

    def __init__(self, k, mu, method="Radau", rtol=1e-10, atol=1e-12, max_step=1e-4, **_):
        self.k, self.mu = float(k), float(mu)
        self.zeta, self.c = contact_damping(self.k, self.mu)
        g, k, c, T = FAM.g, self.k, self.c, FAM.T
        t0, x0 = 0.0, [float(FAM.xi0[0]), float(FAM.xi0[1])]
        phase = "flight" if x0[0] > 0 or (x0[0] == 0 and x0[1] > 0) else "contact"
        self.segs, self.onsets, self.ends, self.v_in, self.v_out = [], [], [], [], []
        tic = time.perf_counter()
        while t0 < T:
            if phase == "flight":
                def f(t, x):
                    return [x[1], -g]
                direction = -1.0
            else:
                def f(t, x):
                    return [x[1], -g - k * x[0] - c * x[1]]
                direction = 1.0

            def ev(t, x):
                return x[0]
            ev.terminal, ev.direction = True, direction
            sol = solve_ivp(f, (t0, T), x0, method=method, rtol=rtol, atol=atol, max_step=max_step,
                            events=ev, dense_output=True)
            self.segs.append((t0, float(sol.t[-1]), sol.sol, phase))
            if sol.status != 1:
                break
            te, xe = float(sol.t_events[0][0]), sol.y_events[0][0]
            if phase == "flight":
                self.onsets.append(te)
                self.v_in.append(float(xe[1]))
            else:
                self.ends.append(te)
                self.v_out.append(float(xe[1]))
            t0, x0 = te, [0.0, float(xe[1])]
            phase = "contact" if phase == "flight" else "flight"
        self.seconds = time.perf_counter() - tic

    def __call__(self, t):
        t = np.atleast_1d(np.asarray(t, float))
        out = np.full((len(t), 2), np.nan)
        for ta, tb, sol, _ in self.segs:
            m = (t >= ta) & (t <= tb)
            if m.any():
                out[m] = sol(t[m]).T
        return out

    def summary(self):
        tg = np.linspace(0.0, FAM.T, 200001)
        q = self(tg)[:, 0]
        cont = []
        for n, ta in enumerate(self.onsets):
            tb = self.ends[n] if n < len(self.ends) else None
            m = (tg >= ta) & (tg <= (tb if tb is not None else FAM.T))
            cont.append(dict(onset=ta, end=tb, duration=(tb - ta) if tb is not None else None,
                             penetration=float(-q[m].min()), v_in=self.v_in[n],
                             v_out=self.v_out[n] if n < len(self.v_out) else None,
                             restitution=(-self.v_out[n] / self.v_in[n]) if n < len(self.v_out) else None))
        return dict(k=self.k, mu=self.mu, zeta=self.zeta, c=self.c, contacts=cont,
                    contact_duration_formula=math.pi / (math.sqrt(self.k) * math.sqrt(1 - self.zeta ** 2)),
                    solve_seconds=self.seconds)


# =============================================================================
# Metrics (exact solution used for evaluation only)
# =============================================================================
def rel(a, b):
    return float(np.linalg.norm(a - b) / np.linalg.norm(b))


def traj_metrics(xh):
    """Errors on the grid TG with respect to the exact rigid solution (as in hpinn.ball_errors)."""
    return dict(rel_L2_q=rel(xh[:, 0], XS[:, 0]), rel_L2_v=rel(xh[:, 1], XS[:, 1]),
                max_err_q=float(np.max(np.abs(xh[:, 0] - XS[:, 0]))),
                max_err_v=float(np.max(np.abs(xh[:, 1] - XS[:, 1]))))


def crossings(t, q, direction):
    """Zero crossings of q on a grid (linear interpolation): direction -1 downward, +1 upward."""
    if direction < 0:
        i = np.where((q[:-1] > 0) & (q[1:] <= 0))[0]
    else:
        i = np.where((q[:-1] < 0) & (q[1:] >= 0))[0]
    return t[i] + (t[i + 1] - t[i]) * q[i] / (q[i] - q[i + 1])


def local_minima(t, q):
    """Interior local minima of q on a grid, refined by a parabola through three points."""
    i = np.where((q[1:-1] < q[:-2]) & (q[1:-1] <= q[2:]))[0] + 1
    out = []
    for j in i:
        y0, y1, y2 = q[j - 1], q[j], q[j + 1]
        den = y0 - 2.0 * y1 + y2
        out.append(t[j] + (0.5 * (y0 - y2) / den if den > 0 else 0.0) * (t[j + 1] - t[j]))
    return np.array(out)


def match_events(events, taus=None):
    """Distance from each true impact time to the nearest detected event."""
    taus = np.asarray(REF.taus if taus is None else taus)
    ev = np.asarray(events, float)
    if len(ev) == 0:
        return dict(n=0, times=[], err=[None] * len(taus), max_err=None, count_ok=False)
    err = [float(np.min(np.abs(ev - tj))) for tj in taus]
    return dict(n=int(len(ev)), times=ev.tolist(), err=err, max_err=float(max(err)),
                count_ok=bool(len(ev) == len(taus)))


def contacts_on_grid(t, q):
    down, up = crossings(t, q, -1), crossings(t, q, +1)
    out = []
    for d in down:
        later = up[up > d]
        end = float(later[0]) if len(later) else None
        m = (t >= d) & (t <= (end if end is not None else t[-1]))
        out.append(dict(onset=float(d), end=end, duration=(end - float(d)) if end is not None else None,
                        penetration=float(-q[m].min()) if m.any() else 0.0))
    return out


def data_rms(q_at_data, y):
    return float(np.sqrt(np.mean((np.asarray(q_at_data).reshape(-1) - np.asarray(y).reshape(-1)) ** 2)))


def trapz(f, t):
    return float(np.sum(0.5 * (f[1:] + f[:-1]) * np.diff(t)))


# =============================================================================
# Runs (each one cached)
# =============================================================================
class Runner:
    def __init__(self, cache_dir, force=False, smoke=False):
        self.dir, self.force, self.smoke = cache_dir, force, smoke
        os.makedirs(cache_dir, exist_ok=True)
        self.t, self.y = ball_data(REF, cfg.K, cfg.NOISE, seed=DATA_SEED)

    def paths(self, tag):
        return os.path.join(self.dir, tag + ".json"), os.path.join(self.dir, tag + ".pt")

    def cached(self, tag):
        pj, pt = self.paths(tag)
        if os.path.exists(pj) and os.path.exists(pt) and not self.force:
            with open(pj) as fh:
                return json.load(fh)
        return None

    def store(self, tag, info, model):
        pj, pt = self.paths(tag)
        torch.save(model.state_dict(), pt)
        save_json(info, pj)

    # ------------------------------------------------------------------ ours
    def ours_settings(self):
        s = json.loads(json.dumps(OURS))
        if self.smoke:
            s["train"] = dict(n_adam=150, lr=5e-3, lr_final=1e-4, n_lbfgs=40, n_lbfgs_fixed=10)
            s["J_max"] = 3
        return s

    def build_ours(self, info):
        s = self.ours_settings()
        m = HybridPINN(FAM, tuple(info["guards"]), self.t, self.y, seed=info["seed"], **s["model"])
        m.load_state_dict(torch.load(self.paths("ours")[1]))
        return m

    def run_ours(self):
        info = self.cached("ours")
        if info is not None:
            log("ours: cached")
            return info
        s = self.ours_settings()
        log("ours: Algorithm 1 with the default settings (J = 0, 1, ..., stop at the first accepted J)")
        tic = time.perf_counter()
        best, records, _ = infer_structure(FAM, self.t, self.y, cfg.NOISE, J_max=s["J_max"],
                                           delta_tol=s["delta_tol"], kappa=s["kappa"], stop_at_first=True,
                                           model_kwargs=s["model"], train_kwargs=s["train"],
                                           seed=s["seed"], verbose=True, rms_floor=s["rms_floor"])
        total = time.perf_counter() - tic
        note = None
        if best is None or best.J != REF.J:      # keep the comparison well defined (smoke runs)
            got = "no structure" if best is None else f"J = {best.J}"
            note = f"Algorithm 1 returned {got}; the J = {REF.J} candidate is used"
            log("WARNING:", note)
            sd = s["seed"] + 1000 * REF.J
            best = HybridPINN(FAM, (0,) * REF.J, self.t, self.y, seed=sd, **s["model"])
            from hpinn import segment_init
            best.set_jump_times(segment_init(self.t, self.y, REF.J))
            h = train(best, **s["train"])
            d = best.defect()
            rec = dict(J=REF.J, guards=[0] * REF.J, seed=sd, defect=d, accepted=False,
                       loss=h["total"][-1], terms=h["terms"][-1], mu=best.mu_value().tolist(),
                       tau=best.tau_value().tolist(), seconds=h["seconds"])
        else:
            rec = [r for r in records if r["seed"] == best.config["seed"]][0]
        info = dict(records=records, seed=rec["seed"], guards=list(best.guard_seq), J=best.J,
                    selected=rec, seconds_selected_training=rec["seconds"], seconds_algorithm1=total,
                    n_trainings_algorithm1=len(records),
                    n_params=n_trainable(best), n_params_per_network=best.net.n_params_per_net(),
                    note=note)
        self.store("ours", info, best)
        log(f"ours: J = {best.J}, mu {rec['mu']}, delta {rec['defect']['delta']:.2e}, "
            f"rms {rec['defect']['rms']:.2e}; {rec['seconds']:.1f}s (Algorithm 1: {total:.1f}s)")
        return info

    # -------------------------------------------------------------- data-only
    def dataonly_settings(self):
        s = json.loads(json.dumps(DATAONLY))
        if self.smoke:
            s["train"] = dict(n_adam=300, lr=1e-3, lr_final=1e-5, n_lbfgs=30, n_lbfgs_fixed=0)
        return s

    def build_dataonly(self):
        s = self.dataonly_settings()
        m = DataOnlyNet(self.t, self.y, s["width"], s["depth"], s["act"], s["seed"], s["lam_data"])
        m.load_state_dict(torch.load(self.paths("dataonly")[1]))
        return m

    def run_dataonly(self):
        info = self.cached("dataonly")
        if info is not None:
            log("data-only: cached")
            return info
        s = self.dataonly_settings()
        log("data-only network:", {k: v for k, v in s.items() if k != "train"}, s["train"])
        m = DataOnlyNet(self.t, self.y, s["width"], s["depth"], s["act"], s["seed"], s["lam_data"])
        hist = train(m, history_every=100, **s["train"])
        info = dict(seconds=hist["seconds"], n_evals=hist["n_evals"], n_params=n_trainable(m),
                    final_loss=hist["total"][-1], history=subsample_history(hist, 1000))
        self.store("dataonly", info, m)
        log(f"data-only: rms {math.sqrt(hist['terms'][-1]['data']):.3e} m, {hist['seconds']:.1f}s")
        return info

    # -------------------------------------------------------------- compliant
    def compliant_settings(self):
        s = json.loads(json.dumps(COMPLIANT))
        if self.smoke:
            s["train"] = dict(n_adam=100, lr=1e-3, lr_final=1e-5, n_lbfgs=20, n_lbfgs_fixed=0)
        return s

    @staticmethod
    def ctag(k, lam_flow, width, depth):
        return f"compliant_k{k:.0e}_w{width}d{depth}_lf{lam_flow:.0e}".replace("+0", "").replace("+", "")

    def build_compliant(self, info):
        s = self.compliant_settings()
        c = info["config"]
        m = CompliantPINN(c["k"], self.t, self.y, c["width"], c["depth"], s["n_colloc"], s["lam_data"],
                          c["lam_flow"], s["lam_init"], s["mu_init"], s["seed"])
        m.load_state_dict(torch.load(self.paths(info["tag"])[1]))
        return m

    def run_compliant(self, k, lam_flow, width, depth, stop_at=None):
        """stop_at: stop after that many Adam steps (same learning-rate schedule as the full run,
        no L-BFGS) -- a reduced-budget probe, reported separately from the full runs."""
        tag = self.ctag(k, lam_flow, width, depth) + (f"_stop{int(stop_at)}" if stop_at else "")
        info = self.cached(tag)
        if info is not None:
            log(f"{tag}: cached")
            return info
        s = self.compliant_settings()
        log(f"{tag}: compliant PINN k={k:g} lam_flow={lam_flow:g} width={width} depth={depth}"
            + (f", stopped after {int(stop_at)} Adam steps" if stop_at else ""))
        m = CompliantPINN(k, self.t, self.y, width, depth, s["n_colloc"], s["lam_data"], lam_flow,
                          s["lam_init"], s["mu_init"], s["seed"])
        cb = (lambda model, it, stage: it >= stop_at) if stop_at else None
        hist = train(m, history_every=50, verbose=True, callback=cb, callback_every=50, **s["train"])
        cfg_run = dict(k=k, lam_flow=lam_flow, width=width, depth=depth)
        info = dict(tag=tag, config=cfg_run, seconds=hist["seconds"], n_evals=hist["n_evals"],
                    n_params=n_trainable(m), final_loss=hist["total"][-1], final_terms=hist["terms"][-1],
                    stopped_at=int(stop_at) if stop_at else None, history=subsample_history(hist, 500))
        self.store(tag, info, m)
        log(f"{tag}: rms {math.sqrt(hist['terms'][-1]['data']):.3e} m, mu {m.mu_value()[0]:.5f}, "
            f"loss {hist['total'][-1]:.3e}, {hist['seconds']:.0f}s, {hist['n_evals']} evaluations")
        return info


# =============================================================================
# Evaluation
# =============================================================================
def evaluate_ours(R, info):
    m = R.build_ours(info)
    err = ball_errors(m, REF)
    xh, _ = m.predict(TG)
    out = dict(info)
    out.update(errors=err, traj=traj_metrics(xh), defect=m.defect(),
               rms=data_rms(m.predict(R.t)[0][:, 0], R.y), mu_hat=float(m.mu_value()[0]),
               tau_hat=m.tau_value().tolist(), tau_err_each=(m.tau_value() - np.array(REF.taus)).tolist())
    return out, m


def evaluate_dataonly(R, info):
    m = R.build_dataonly()
    xh = m.predict(TG)
    mins = local_minima(TG, xh[:, 0])
    out = dict(info)
    out.update(traj=traj_metrics(xh), rms=data_rms(m.predict(R.t)[:, 0], R.y),
               local_minima=match_events(mins),
               local_minima_below_0p1m=match_events([tm for tm in mins
                                                     if m.predict([tm])[0, 0] < 0.1]),
               q_min=float(xh[:, 0].min()), mu_hat=None)
    return out, m


def evaluate_compliant(R, info):
    m = R.build_compliant(info)
    xh, en = m.predict(TG)
    out = dict(info)
    mu = float(m.mu_value()[0])
    ode_hat = CompliantODE(info["config"]["k"], mu, **ODE_FIT)
    xo = ode_hat(TG)
    cont = contacts_on_grid(TG, xh[:, 0])
    out.update(traj=traj_metrics(xh), rms=data_rms(m.predict(R.t)[0][:, 0], R.y), mu_hat=mu,
               mu_err=abs(mu - cfg.MU_STAR), onsets=match_events([c["onset"] for c in cont]),
               contacts=cont, q_min=float(xh[:, 0].min()),
               residual=dict(int_abs=trapz(en, TG), max_abs=float(en.max()),
                             rms_colloc=math.sqrt(info["final_terms"]["flow"])),
               vs_own_ode=dict(rel_L2_q=rel(xh[:, 0], xo[:, 0]), rel_L2_v=rel(xh[:, 1], xo[:, 1]),
                               ode_onsets=ode_hat.onsets))
    return out, m


def evaluate_ode(R, k):
    """Model error of the compliant model (at mu*) and its best data fit (output error)."""
    ode = CompliantODE(k, cfg.MU_STAR, **ODE)
    xo = ode(TG)
    res = dict(settings=ODE, summary=ode.summary(), traj=traj_metrics(xo),
               onsets=match_events(ode.onsets), rms=data_rms(ode(R.t)[:, 0], R.y))
    # diagnostic: the mu that minimizes the data misfit of the compliant ODE (data only)
    grid = np.round(np.arange(0.30, 1.0001, 0.01), 10)
    vals = [data_rms(CompliantODE(k, mu, **ODE_FIT)(R.t)[:, 0], R.y) for mu in grid]
    i = int(np.argmin(vals))
    lo, hi = grid[max(i - 1, 0)], grid[min(i + 1, len(grid) - 1)]
    opt = minimize_scalar(lambda mu: data_rms(CompliantODE(k, mu, **ODE_FIT)(R.t)[:, 0], R.y),
                          bounds=(lo, hi), method="bounded", options=dict(xatol=1e-7))
    oe = CompliantODE(k, float(opt.x), **ODE_FIT)
    xe = oe(TG)
    res["output_error_fit"] = dict(settings=ODE_FIT, mu=float(opt.x), mu_err=abs(float(opt.x) - cfg.MU_STAR),
                                   rms=float(opt.fun), traj=traj_metrics(xe), onsets=match_events(oe.onsets),
                                   scan=dict(mu=grid.tolist(), rms=vals))
    return res, ode


# =============================================================================
# Table and figure
# =============================================================================
def sci(x, digits=1):
    if x is None or not np.isfinite(x):
        return "--"
    if x == 0:
        return "$0$"
    e = int(math.floor(math.log10(abs(x))))
    mant = x / 10 ** e
    if round(abs(mant), digits) >= 10:
        mant, e = mant / 10, e + 1
    return f"${mant:.{digits}f}\\times 10^{{{e}}}$"


def thousands(n):
    return f"{n:,}".replace(",", "\\,")


def kstr(k):
    return f"10^{{{int(round(math.log10(k)))}}}"


def impact_cell(ev):
    if ev["n"] == 0:
        return "none found"
    cell = sci(ev["max_err"])
    if not ev["count_ok"]:
        cell += f" ({ev['n']} found)"
    return cell


def write_tables(res, path_main, path_scan):
    o, d = res["ours"], res["dataonly"]
    rows = []
    rows.append([f"Data-only network (one MLP, {DATAONLY['width']}$\\times${DATAONLY['depth']})",
                 thousands(d["n_params"]), "--", impact_cell(d["local_minima"]), sci(d["traj"]["rel_L2_q"]),
                 sci(d["traj"]["rel_L2_v"]), f"{d['seconds']:.0f}"])
    for k in COMPLIANT["ks"][::-1]:
        if f"{k:g}" not in res["compliant_best_per_k"]:
            continue
        b = res["compliant_best_per_k"][f"{k:g}"]
        c = b["config"]
        same = [r["seconds"] for r in res["compliant_runs"]
                if r["config"]["k"] == k and r["config"]["width"] == c["width"]
                and r["config"]["depth"] == c["depth"]]
        rows.append([f"Compliant PINN, $k={kstr(k)}$ ({c['width']}$\\times${c['depth']}, "
                     f"flow weight ${kstr(c['lam_flow']) if c['lam_flow'] != 1 else '1'}$)",
                     thousands(b["n_params"]), sci(b["mu_err"]), impact_cell(b["onsets"]),
                     sci(b["traj"]["rel_L2_q"]), sci(b["traj"]["rel_L2_v"]),
                     f"{b['seconds']:.0f}" + (f" ({sum(same):.0f})" if len(same) > 1 else "")])
    if res.get("compliant_big"):
        b = res["compliant_big"]
        c = b["config"]
        rows.append([f"Compliant PINN, $k={kstr(c['k'])}$ ({c['width']}$\\times${c['depth']}, "
                     f"flow weight ${kstr(c['lam_flow']) if c['lam_flow'] != 1 else '1'}$)",
                     thousands(b["n_params"]), sci(b["mu_err"]), impact_cell(b["onsets"]),
                     sci(b["traj"]["rel_L2_q"]), sci(b["traj"]["rel_L2_v"]), f"{b['seconds']:.0f}"])
    ref_rows = []
    for k in COMPLIANT["ks"][::-1]:
        e = res["compliant_ode"][f"{k:g}"]
        ref_rows.append([f"Compliant model at $\\mu^\\star$, $k={kstr(k)}$ (exact ODE)", "--", "$0$",
                         impact_cell(e["onsets"]), sci(e["traj"]["rel_L2_q"]), sci(e["traj"]["rel_L2_v"]), "--"])
    ours_row = [f"Ours ({o['J'] + 1} networks {cfg.WIDTH}$\\times${cfg.DEPTH}, $J={o['J']}$)",
                thousands(o["n_params"]), sci(o["errors"]["mu_err"]), sci(o["errors"].get("tau_err")),
                sci(o["errors"]["rel_L2_q"]), sci(o["errors"]["rel_L2_v"]),
                f"{o['seconds_selected_training']:.0f} ({o['seconds_algorithm1']:.0f})"]
    head = ("Method & Parameters & $e_\\mu$ & Impact-time error (s) & "
            "Rel.\\ $L^2$ error $q$ & Rel.\\ $L^2$ error $v$ & Wall time (s) \\\\")
    lines = ["\\begin{tabular}{lrrrrrr}", "\\toprule", head, "\\midrule"]
    lines += [" & ".join(r) + " \\\\" for r in rows]
    lines += ["\\midrule"] + [" & ".join(r) + " \\\\" for r in ref_rows]
    lines += ["\\midrule", " & ".join(ours_row) + " \\\\", "\\bottomrule", "\\end{tabular}"]
    with open(path_main, "w") as fh:
        fh.write("% generated by exp_baselines.py -- impact-time error: ours max_j |tau_hat_j - tau*_j|;\n"
                 "% data-only: local minima of q_hat; compliant: downward zero crossings of q_hat (contact\n"
                 "% onsets), each matched to the nearest true impact; wall time of one training; in\n"
                 "% parentheses: ours, all of Algorithm 1 (J = 0..3, one candidate each); compliant PINN, all\n"
                 "% trainings of the lambda_flow scan for that k. Selection of lambda_flow: best final data fit.\n")
        fh.write("\n".join(lines) + "\n")
    # all compliant runs
    head = ("$k$ (s$^{-2}$) & Network & flow weight & misfit / noise & "
            "$\\int_0^T |e|\\,dt$ & $\\hat\\mu$ & Contacts & Onset error (s) & Rel.\\ $L^2$ $q$ & "
            "Rel.\\ $L^2$ $v$ & Time (s) \\\\")
    lines = ["\\begin{tabular}{rlrrrrrrrrr}", "\\toprule", head, "\\midrule"]
    for r in res["compliant_runs"]:
        c = r["config"]
        sel = r["tag"] in res["compliant_selected_tags"]
        net = f"{c['width']}$\\times${c['depth']}" + (f" (stopped at {r['stopped_at']} Adam steps)"
                                                       if r.get("stopped_at") else "")
        lines.append(" & ".join([f"${kstr(c['k'])}$", net,
                                 f"${kstr(c['lam_flow'])}$" if c["lam_flow"] != 1 else "$1$",
                                 f"{r['rms'] / cfg.NOISE:.2f}" + ("$^\\ast$" if sel else ""),
                                 sci(r["residual"]["int_abs"]), f"{r['mu_hat']:.4f}", f"{r['onsets']['n']}",
                                 sci(r["onsets"]["max_err"]), sci(r["traj"]["rel_L2_q"]),
                                 sci(r["traj"]["rel_L2_v"]), f"{r['seconds']:.0f}"]) + " \\\\")
    lines += ["\\bottomrule", "\\end{tabular}"]
    with open(path_scan, "w") as fh:
        fh.write("% generated by exp_baselines.py -- all compliant-PINN runs; * = best data fit for its k\n"
                 "% (width 64, depth 3) or the width-128 run; residual integral on 20001 points.\n")
        fh.write("\n".join(lines) + "\n")


# =============================================================================
# Main
# =============================================================================
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--force", action="store_true", help="retrain even if cached")
    ap.add_argument("--assemble", action="store_true", help="only evaluate cached runs and write outputs")
    ap.add_argument("--smoke", action="store_true", help="tiny budgets, outputs in the scratch dir")
    ap.add_argument("--scratch", default=None, help="output directory of --smoke")
    ap.add_argument("--big", action="store_true",
                    help="also train the width-128 depth-4 compliant PINN (about 3x the cost of a 64x3 run)")
    ap.add_argument("--big-steps", type=int, default=None,
                    help="stop the width-128 run after this many Adam steps (reduced-budget probe)")
    args = ap.parse_args()
    cfg.seed_everything(DATA_SEED)
    if args.smoke:
        out = args.scratch or os.path.join(CODE, "results", "logs", "baselines_smoke")
        os.makedirs(out, exist_ok=True)
        cache, res_json = os.path.join(out, "runs"), os.path.join(out, "baselines.json")
        tab_main, tab_scan = os.path.join(out, "table_baselines.tex"), os.path.join(out, "table_baselines_scan.tex")
    else:
        cache = os.path.join(cfg.RESULTS, "baselines_runs")
        res_json = os.path.join(cfg.RESULTS, "baselines.json")
        tab_main = os.path.join(cfg.RESULTS, "table_baselines.tex")
        tab_scan = os.path.join(cfg.RESULTS, "table_baselines_scan.tex")
    R = Runner(cache, force=args.force and not args.assemble, smoke=args.smoke)
    log(f"data: seed {DATA_SEED}, K = {cfg.K}, noise {cfg.NOISE} m; tau* = {np.round(REF.taus, 6).tolist()}")
    tic = time.perf_counter()

    cs = R.compliant_settings()

    def rms_run(info):
        return math.sqrt(info["final_terms"]["data"])

    if not args.assemble:
        R.run_ours()
        R.run_dataonly()
        scan = [R.run_compliant(cs["scan_k"], lf, *cs["arch"]) for lf in cs["lam_flows"]]
        lf_best = min(scan, key=rms_run)["config"]["lam_flow"]          # selection by the data fit
        log(f"flow weight with the best data fit at k = {cs['scan_k']:g}: {lf_best:g}")
        for k in cs["ks"]:
            if k != cs["scan_k"]:
                R.run_compliant(k, lf_best, *cs["arch"])
        if args.big:
            small = [R.cached(R.ctag(k, lf, *cs["arch"])) for k in cs["ks"] for lf in cs["lam_flows"]]
            c = min([s for s in small if s is not None], key=rms_run)["config"]
            R.run_compliant(c["k"], c["lam_flow"], *cs["arch_big"], stop_at=args.big_steps)
    # every cached compliant run: width 64 depth 3 (full protocol), then the width-128 run(s)
    runs, big = [], []
    for k in cs["ks"]:
        for lf in cs["lam_flows"]:
            info = R.cached(R.ctag(k, lf, *cs["arch"]))
            if info is not None:
                runs.append(info)
    for fn in sorted(os.listdir(R.dir)):
        if fn.startswith("compliant_") and fn.endswith(".json"):
            info = R.cached(fn[:-5])
            if info is not None and info["config"]["width"] == cs["arch_big"][0]:
                big.append(info)

    # ------------------------------------------------------------ evaluate
    log("evaluating")
    res = dict(environment=environment(), study="single smooth networks (Section 5.1.4)",
               settings=dict(data=dict(seed=DATA_SEED, K=cfg.K, noise=cfg.NOISE, sampling="uniform",
                                       q0=cfg.Q0, v0=cfg.V0, g=cfg.G, mu_star=cfg.MU_STAR, T=cfg.T,
                                       mu_box=cfg.MU_BOX),
                             ours=R.ours_settings(), dataonly=R.dataonly_settings(), compliant=cs,
                             ode=ODE, ode_fit=ODE_FIT, eval_grid="linspace(0, T, 20001)",
                             smoke=args.smoke),
               reference=dict(taus=REF.taus, J=REF.J, impact_velocities=REF.impact_velocities().tolist()),
               data=dict(t=R.t.tolist(), y=R.y[:, 0].tolist()))
    res["ours"], m_ours = evaluate_ours(R, R.cached("ours"))
    res["dataonly"], m_donly = evaluate_dataonly(R, R.cached("dataonly"))
    res["compliant_ode"] = {}
    for k in cs["ks"]:
        p_ode = os.path.join(cache, f"ode_k{k:.0e}.json".replace("+0", "").replace("+", ""))
        if os.path.exists(p_ode) and not args.force:
            with open(p_ode) as fh:
                res["compliant_ode"][f"{k:g}"] = json.load(fh)
        else:
            res["compliant_ode"][f"{k:g}"], _ = evaluate_ode(R, k)
            save_json(res["compliant_ode"][f"{k:g}"], p_ode)
        e = res["compliant_ode"][f"{k:g}"]
        log(f"compliant ODE k={k:g} at mu*: rel L2 q {e['traj']['rel_L2_q']:.3e} v {e['traj']['rel_L2_v']:.3e}, "
            f"onsets {np.round(e['onsets']['times'], 5).tolist()}, rms {e['rms'] / cfg.NOISE:.2f} noise; "
            f"output-error fit mu {e['output_error_fit']['mu']:.5f} rms {e['output_error_fit']['rms'] / cfg.NOISE:.2f}")
    res["compliant_runs"], models = [], {}
    for r in runs + big:
        ev, m = evaluate_compliant(R, r)
        res["compliant_runs"].append(ev)
        models[r["tag"]] = m
        log(f"{r['tag']}: rms {ev['rms'] / cfg.NOISE:.2f} noise, mu {ev['mu_hat']:.5f}, onsets {ev['onsets']['n']} "
            f"(max err {ev['onsets']['max_err']}), rel L2 q {ev['traj']['rel_L2_q']:.3e} v {ev['traj']['rel_L2_v']:.3e}, "
            f"int|e| {ev['residual']['int_abs']:.3e}, q_min {ev['q_min']:.4f}")
    full = [r for r in res["compliant_runs"] if not r.get("stopped_at")]       # full protocol only
    small = [r for r in full if (r["config"]["width"], r["config"]["depth"]) == tuple(cs["arch"])]
    res["compliant_best_per_k"] = {}
    for k in cs["ks"]:
        rk = [r for r in small if r["config"]["k"] == k]
        if rk:
            res["compliant_best_per_k"][f"{k:g}"] = min(rk, key=lambda r: r["rms"])
    bigs = [r for r in full if r["config"]["width"] == cs["arch_big"][0]]
    res["compliant_big"] = bigs[0] if bigs else None
    # reduced-budget width-128 probe: compare with the width-64 run of the same (k, lam_flow) at the
    # same Adam iteration (same learning-rate schedule), from the recorded histories
    res["capacity_probe"] = None
    probes = [r for r in res["compliant_runs"] if r.get("stopped_at")]
    if probes:
        p = probes[0]
        twin = [r for r in small if r["config"]["k"] == p["config"]["k"]
                and r["config"]["lam_flow"] == p["config"]["lam_flow"]]
        cmp = dict(probe_tag=p["tag"], iteration=p["stopped_at"], probe_terms=p["final_terms"],
                   probe_loss=p["final_loss"], probe_rms=p["rms"], probe_mu=p["mu_hat"],
                   probe_seconds=p["seconds"])
        if twin:
            h = twin[0]["history"]
            i = [n for n, it in enumerate(h["it"]) if it == p["stopped_at"] and h["stage"][n] == "adam"]
            if i:
                cmp.update(twin_tag=twin[0]["tag"], twin_terms_same_it=h["terms"][i[0]],
                           twin_loss_same_it=h["total"][i[0]], twin_mu_same_it=h["mu"][i[0]],
                           twin_rms_same_it=math.sqrt(h["terms"][i[0]]["data"]),
                           twin_time_same_it=h["time"][i[0]], twin_final_rms=twin[0]["rms"])
        res["capacity_probe"] = cmp
        log("capacity probe:", {a: b for a, b in cmp.items() if "terms" not in a})
    res["compliant_selected_tags"] = [b["tag"] for b in res["compliant_best_per_k"].values()] + \
        ([res["compliant_big"]["tag"]] if res["compliant_big"] else [])
    best_all = min(full, key=lambda r: r["rms"])
    res["compliant_best_overall"] = best_all["tag"]
    res["compliant_scan_seconds"] = float(sum(r["seconds"] for r in res["compliant_runs"]))
    res["seconds_total_this_invocation"] = time.perf_counter() - tic
    save_json(res, res_json)
    write_tables(res, tab_main, tab_scan)
    log(f"done: {res_json}; total {time.perf_counter() - tic:.0f}s")


if __name__ == "__main__":
    main()
