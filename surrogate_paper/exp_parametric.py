#!/usr/bin/env python3
"""exp_parametric.py -- the parametric surrogate (Section 5.1.6 of the paper) and its sensitivities.

The restitution coefficient mu becomes an input of the networks (ParametricHybridPINN;
cf. Section 3.7 and Fig. 14 of Haghighat et al., CMAME 2021).  A single physics-only
training (no data) gives the arcs xi_hat(t, j; mu) and the jump times tau_j(mu) for every
mu in the training range [0.76, 0.87], on which the jump structure s = (3; 0, 0, 0) of the
bouncing ball is fixed (J* = 3 for mu in [0.746, 0.901]).

Steps
  1. Initialization without the exact solution: forward problem at the midpoint mu = 0.815
     (HybridPINN, J = 3, mu fixed, no data, default TRAIN, equally spaced initial jump
     times).  Its jump times initialize the (constant in mu) jump-time network.
  2. Surrogate training for each configuration in CONFIGS: Adam (lr 3e-3 -> 1e-5), then
     L-BFGS on all variables.  The configuration with the smallest final training loss is
     selected (the test errors play no role in the selection).
  3. Evaluation on 45 test values of mu in [0.75, 0.88] (slight extrapolation): errors
     against the exact solution (Theorem 1 (ii)-(iii)), defect (17) of the surrogate frozen
     at each mu (an error indicator, Section 3.5; not a certificate), sensitivities d tau_j / d mu by
     automatic differentiation against the exact derivatives, and cost.

Outputs: results/parametric.json, results/parametric.tex (errors by region),
results/parametric_configs.tex (configurations tried), and checkpoints in
results/parametric_ckpt/ (reused unless --retrain is given).  Figure: make_figures.py.

Usage:  python3 exp_parametric.py                 # full study (reuses checkpoints if present)
        python3 exp_parametric.py --retrain       # train everything again (~30 min on an idle core)
        python3 exp_parametric.py --smoke --outdir DIR   # pipeline test with tiny budgets
        (--configs a,b,... selects a subset of CONFIGS; default: DEFAULT_CONFIGS)

Note on hpinn.train(): its third stage ("L-BFGS with tau fixed") freezes the parameters
whose name contains "alpha".  The jump times of ParametricHybridPINN are produced by
`tau_net`, so for the surrogate that stage would NOT fix tau; it is disabled here
(n_lbfgs_fixed = 0), in line with the training "Adam, then L-BFGS".
"""
import argparse
import math
import os
import sys
import time

CODE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, CODE)

import numpy as np  # noqa: E402
import torch  # noqa: E402

import config as cfg  # noqa: E402  (sets 1 thread, float64)
from hpinn import (HybridPINN, ParametricHybridPINN, ball_errors, environment,  # noqa: E402
                   save_json, train)

# ---------------------------------------------------------------------------
# Settings of the study
# ---------------------------------------------------------------------------
GUARDS = (0, 0, 0)                        # jump structure s = (3; 0, 0, 0)
MU_RANGE = (0.76, 0.87)                   # training range of the surrogate
MU_MID = 0.815                            # midpoint: initialization by a forward solve
TEST_MU = np.linspace(0.75, 0.88, 45)     # test grid (slight extrapolation on both sides)
MU_SHOW = (0.76, 0.815, 0.87)             # trajectories shown in panel (a)
SEED = 0
TRAIN_SURR = dict(n_adam=15000, lr=3e-3, lr_final=1e-5, n_lbfgs=5000, n_lbfgs_fixed=0)
ARCH = dict(depth=3, tau_width=32, tau_depth=2, n_colloc=cfg.N_COLLOC)
# Configurations.  A configuration with a "parent" continues the parent's final state with
# `extra_lbfgs` further L-BFGS iterations on all variables (a larger L-BFGS budget, same model).
CONFIGS = {
    "w64_n23": dict(width=64, n_mu=23),                                            # 15000 Adam + 5000 L-BFGS
    "w64_n23_lb10k": dict(width=64, n_mu=23, parent="w64_n23", extra_lbfgs=5000),  # ... + 10000 L-BFGS
    "w64_n23_lb15k": dict(width=64, n_mu=23, parent="w64_n23_lb10k", extra_lbfgs=5000),  # + 15000 L-BFGS
    "w96_n23": dict(width=96, n_mu=23),           # defined, not run: over the compute budget (see the note)
}
DEFAULT_CONFIGS = ("w64_n23", "w64_n23_lb10k", "w64_n23_lb15k")   # what was run for the paper
DEFAULT_NOTE = ("w96_n23 (width 96, same budget) was defined and started but stopped after its first evaluation: "
                "under the machine load during the run (load average 50-80 on 8 cores, from other studies) the "
                "width-64 training took 1183 s instead of the ~560 s measured on an idle machine, and width 96 "
                "(about 1.5x the cost per iteration) would have exceeded the ~40 min compute budget. The remaining "
                "budget was spent on continuing the L-BFGS stage of the width-64 model (w64_n23_lb10k, "
                "w64_n23_lb15k: +5000 L-BFGS iterations each), whose loss was still decreasing (factor ~0.7 per "
                "1000 evaluations) when the 5000-iteration limit was reached. Selection by the final training loss.")
SMOKE_TRAIN_SURR = dict(n_adam=200, lr=3e-3, lr_final=1e-5, n_lbfgs=50, n_lbfgs_fixed=0)
SMOKE_EXTRA_LBFGS = 20
SMOKE_TRAIN_FWD = dict(n_adam=200, lr=5e-3, lr_final=1e-4, n_lbfgs=50, n_lbfgs_fixed=20)

def region(mu):
    if mu < MU_RANGE[0] - 1e-12:
        return "below"
    if mu > MU_RANGE[1] + 1e-12:
        return "above"
    return "train"


# ---------------------------------------------------------------------------
# Exact jump times and their derivatives (v0 = 0)
# ---------------------------------------------------------------------------
def exact_tau_sens(mu, J=3):
    """tau_1 = sqrt(2 q0/g); tau_{j+1} = tau_j + 2 mu^j v1/g with v1 = sqrt(2 g q0), so
    d tau_{j+1}/d mu = sum_{i=1}^{j} 2 i mu^(i-1) v1/g.  Returns arrays (..., J)."""
    assert cfg.V0 == 0.0
    g, q0 = cfg.G, cfg.Q0
    v1 = math.sqrt(2.0 * g * q0)
    mu = np.asarray(mu, dtype=float)
    tau = [np.full_like(mu, math.sqrt(2.0 * q0 / g))]
    dtau = [np.zeros_like(mu)]
    for j in range(1, J):
        tau.append(tau[-1] + 2.0 * mu ** j * v1 / g)
        dtau.append(dtau[-1] + 2.0 * j * mu ** (j - 1) * v1 / g)
    return np.stack(tau, -1), np.stack(dtau, -1)


# ---------------------------------------------------------------------------
# Step 1: forward problem at the midpoint (initialization of the jump times)
# ---------------------------------------------------------------------------
def forward_init(ckdir, retrain, train_kw):
    path = os.path.join(ckdir, "forward_init.pt")
    if os.path.exists(path) and not retrain:
        info = torch.load(path, weights_only=False)["info"]
        print(f"[init] loaded {path}: tau_hat {np.round(info['tau_hat'], 6)}", flush=True)
        return info
    fam = cfg.family()
    cfg.seed_everything(SEED)
    model = HybridPINN(fam, GUARDS, width=cfg.WIDTH, depth=cfg.DEPTH, act=cfg.ACT,
                       n_colloc=cfg.N_COLLOC, weights=cfg.weights(data=False),
                       mu_fixed=MU_MID, seed=SEED)
    tau0 = np.linspace(0.0, fam.T, len(GUARDS) + 2)[1:-1]          # equally spaced
    model.set_jump_times(tau0)
    hist = train(model, **train_kw)
    d = model.defect()
    err = ball_errors(model, cfg.reference(MU_MID))      # evaluation only, not used below
    info = dict(mu=MU_MID, tau_init=tau0.tolist(), tau_hat=model.tau_value().tolist(),
                seconds=hist["seconds"], n_evals=hist["n_evals"], loss=hist["total"][-1],
                terms=hist["terms"][-1], defect=d, errors=err, train=dict(train_kw),
                width=cfg.WIDTH, depth=cfg.DEPTH, act=cfg.ACT, n_colloc=cfg.N_COLLOC,
                weights=cfg.weights(data=False), seed=SEED)
    torch.save(dict(info=info, state=model.state_dict()), path)
    print(f"[init] forward solve at mu = {MU_MID}: {hist['seconds']:.1f} s, loss {info['loss']:.3e}, "
          f"delta {d['delta']:.2e}, tau_hat {np.round(info['tau_hat'], 6)}, "
          f"tau_err {err['tau_err']:.2e} s", flush=True)
    return info


# ---------------------------------------------------------------------------
# Step 2: surrogate training
# ---------------------------------------------------------------------------
def build_surrogate(conf):
    return ParametricHybridPINN(cfg.family(), GUARDS, mu_range=MU_RANGE, width=conf["width"],
                                depth=ARCH["depth"], tau_width=ARCH["tau_width"],
                                tau_depth=ARCH["tau_depth"], n_colloc=ARCH["n_colloc"],
                                n_mu=conf["n_mu"], weights=cfg.weights(data=False), seed=SEED)


def weighted(model, terms):
    return float(sum(model.weights[k] * float(v) for k, v in terms.items()
                     if model.weights.get(k, 0.0) > 0))


def progress(name, t0):
    def cb(model, it, stage):
        with torch.no_grad():
            tot, terms = model.loss()
        print(f"[{name}] {stage:6s} eval {it:6d}  loss {float(tot):.3e}  "
              + " ".join(f"{k} {float(v):.1e}" for k, v in terms.items())
              + f"  tau(0.815) {np.round(model.tau_value(), 5)}  [{time.perf_counter() - t0:.0f} s]",
              flush=True)
        return False
    return cb


_TRAINED = {}


def train_surrogate(name, conf, tau_hat, train_kw, ckdir, retrain, smoke=False):
    """Train (or load) configuration `name`.  Budgets and times in `info` are cumulative
    (cum_*) over the chain of parents for continued configurations."""
    if name in _TRAINED:
        return _TRAINED[name]
    path = os.path.join(ckdir, f"{name}.pt")
    model = build_surrogate(conf)
    if os.path.exists(path) and not retrain:
        ck = torch.load(path, weights_only=False)
        model.load_state_dict(ck["state"])
        info = ck["info"]
        if "cum_seconds" not in info:          # checkpoint written before the cum_* fields (no parent)
            assert not conf.get("parent")
            info.update(parent=None, cum_seconds=info["seconds"], cum_n_evals=info["n_evals"],
                        cum_n_adam=info["train"]["n_adam"], cum_n_lbfgs=info["train"]["n_lbfgs"],
                        loss_start=info["history"]["total"][0])
        print(f"[{name}] loaded {path}: loss {info['loss']:.3e}", flush=True)
        _TRAINED[name] = (model, info)
        return _TRAINED[name]
    cfg.seed_everything(SEED)
    if conf.get("parent"):
        pmodel, pinfo = train_surrogate(conf["parent"], CONFIGS[conf["parent"]], tau_hat, train_kw, ckdir,
                                        retrain, smoke)
        model.load_state_dict(pmodel.state_dict())
        extra = SMOKE_EXTRA_LBFGS if smoke else conf["extra_lbfgs"]
        kw = dict(n_adam=0, lr=train_kw["lr"], lr_final=train_kw["lr_final"], n_lbfgs=extra, n_lbfgs_fixed=0)
        base = dict(seconds=pinfo["cum_seconds"], n_evals=pinfo["cum_n_evals"], n_adam=pinfo["cum_n_adam"],
                    n_lbfgs=pinfo["cum_n_lbfgs"])
    else:
        model.set_jump_times(tau_hat)
        kw = dict(train_kw)
        base = dict(seconds=0.0, n_evals=0, n_adam=0, n_lbfgs=0)
    tau_start = model.tau_value().tolist()
    t0 = time.perf_counter()
    hist = train(model, **kw, history_every=50, callback=progress(name, t0), callback_every=1000)
    stages = np.array(hist["stage"])
    adam_idx = np.where(stages == "adam")[0]
    # label-free check off the training grid: physics loss at the midpoints of the mu grid
    grid = model.mu_grid.detach().numpy()
    mids = torch.as_tensor(0.5 * (grid[1:] + grid[:-1]))
    with torch.no_grad():
        off = model.loss_terms(mids)
    info = dict(name=name, conf=dict(conf, **ARCH), train=kw, seed=SEED, parent=conf.get("parent"),
                n_params=int(sum(p.numel() for p in model.parameters())),
                tau_start=tau_start, seconds=hist["seconds"], n_evals=hist["n_evals"],
                n_lbfgs_evals=int(hist["n_evals"] - kw["n_adam"]),
                cum_seconds=base["seconds"] + hist["seconds"], cum_n_evals=base["n_evals"] + hist["n_evals"],
                cum_n_adam=base["n_adam"] + kw["n_adam"], cum_n_lbfgs=base["n_lbfgs"] + kw["n_lbfgs"],
                loss_start=hist["total"][0], loss=hist["total"][-1], terms=hist["terms"][-1],
                loss_end_adam=(hist["total"][adam_idx[-1]] if len(adam_idx) else None),
                loss_offgrid=weighted(model, off), terms_offgrid={k: float(v) for k, v in off.items()},
                history=dict(it=hist["it"], total=hist["total"], stage=hist["stage"],
                             tau_mid=hist["tau"], time=hist["time"]))
    torch.save(dict(info=info, state=model.state_dict()), path)
    print(f"[{name}] done: {hist['seconds']:.0f} s, {hist['n_evals']} evaluations, loss "
          f"{info['loss_start']:.3e} -> {info['loss']:.3e} (off-grid {info['loss_offgrid']:.3e}); cumulative "
          f"{info['cum_n_adam']} Adam + {info['cum_n_lbfgs']} L-BFGS, {info['cum_seconds']:.0f} s", flush=True)
    _TRAINED[name] = (model, info)
    return _TRAINED[name]


# ---------------------------------------------------------------------------
# Step 3: evaluation
# ---------------------------------------------------------------------------
def surrogate_tau_sens(model, mus):
    """tau_j(mu) and d tau_j / d mu of the surrogate by automatic differentiation."""
    mu = torch.as_tensor(np.asarray(mus, dtype=float)).clone().requires_grad_(True)
    tau = model.taus(mu)[:, 1:model.J + 1]
    sens = torch.stack([torch.autograd.grad(tau[:, j].sum(), mu, retain_graph=True)[0]
                        for j in range(model.J)], -1)
    return tau.detach().numpy(), sens.detach().numpy()


def evaluate(model, mus):
    rows = []
    tau_s, sens_s = surrogate_tau_sens(model, mus)
    tau_e, sens_e = exact_tau_sens(mus, model.J)
    for k, mu in enumerate(mus):
        fr = model.frozen(mu)
        ref = cfg.reference(mu)
        assert ref.J == model.J, (mu, ref.J)
        assert np.allclose(ref.taus, tau_e[k], atol=1e-12)
        e = ball_errors(fr, ref)
        d = fr.defect()
        th = fr.tau_value()
        rows.append(dict(mu=float(mu), region=region(mu), tau_hat=th.tolist(), tau_exact=list(ref.taus),
                         tau_err_j=np.abs(th - np.asarray(ref.taus)).tolist(), tau_err=e["tau_err"],
                         traj_err=e["traj_err"], traj_err_ext=e["traj_err_ext"],
                         rel_L2_q=e["rel_L2_q"], rel_L2_v=e["rel_L2_v"], defect=d,
                         dtau_hat=sens_s[k].tolist(), dtau_exact=sens_e[k].tolist(),
                         dtau_err_j=np.abs(sens_s[k] - sens_e[k]).tolist()))
    return rows


def summarize(rows, reg):
    sel = [r for r in rows if (r["region"] == reg if reg in ("train", "below", "above")
                               else r["region"] != "train")]
    if not sel:
        return {}
    mx = lambda key: float(max(r[key] for r in sel))          # noqa: E731
    out = dict(n=len(sel), mu_min=float(min(r["mu"] for r in sel)), mu_max=float(max(r["mu"] for r in sel)),
               tau_err=mx("tau_err"), traj_err=mx("traj_err"), traj_err_ext=mx("traj_err_ext"),
               rel_L2_q=mx("rel_L2_q"), rel_L2_v=mx("rel_L2_v"),
               delta=float(max(r["defect"]["delta"] for r in sel)),
               delta_min=float(min(r["defect"]["delta"] for r in sel)),
               dtau_err=float(max(max(r["dtau_err_j"]) for r in sel)),
               dtau_err_j=[float(max(r["dtau_err_j"][j] for r in sel)) for j in range(len(sel[0]["dtau_err_j"]))],
               dtau_rel_err_j23=float(max(max(abs(r["dtau_hat"][j] - r["dtau_exact"][j]) / abs(r["dtau_exact"][j])
                                              for j in (1, 2)) for r in sel)),
               ratio_tau_delta=float(max(r["tau_err"] / r["defect"]["delta"] for r in sel)),
               ratio_traj_delta=float(max(r["traj_err"] / r["defect"]["delta"] for r in sel)),
               tau_err_j=[float(max(r["tau_err_j"][j] for r in sel)) for j in range(len(sel[0]["tau_err_j"]))])
    for comp in ("init", "flow", "jump", "guard", "C", "D"):
        out[f"delta_{comp}"] = float(max(r["defect"][comp] for r in sel))
    counts = {}
    for r in sel:
        d = r["defect"]
        dom = max(("init", "flow", "jump", "guard", "C", "D"), key=lambda c: d[c])
        counts[dom] = counts.get(dom, 0) + 1
    out["dominant_component_counts"] = counts
    out["accepted_by_delta_tol"] = int(sum(r["defect"]["delta"] <= cfg.DELTA_TOL for r in sel))
    return out


def per_eval_cost(tau_hat, conf, n=200, rounds=2):
    """Wall time per Adam step and per L-BFGS loss evaluation of the forward model (init step)
    and of the surrogate, measured back to back in this process (minimum over `rounds`), so
    that the cost comparison does not depend on the machine load during the long trainings."""
    fam = cfg.family()
    res = {k: {"adam": [], "lbfgs": []} for k in ("forward", "surrogate")}
    for _ in range(rounds):
        for name in ("forward", "surrogate"):
            if name == "forward":
                m = HybridPINN(fam, GUARDS, width=cfg.WIDTH, depth=cfg.DEPTH, act=cfg.ACT,
                               n_colloc=cfg.N_COLLOC, weights=cfg.weights(data=False), mu_fixed=MU_MID, seed=SEED)
            else:
                m = build_surrogate(conf)
            m.set_jump_times(tau_hat)
            h = train(m, n_adam=n, lr=1e-3, lr_final=1e-4, n_lbfgs=0, n_lbfgs_fixed=0)
            res[name]["adam"].append(h["seconds"] / n)
            h = train(m, n_adam=0, n_lbfgs=n, n_lbfgs_fixed=0)
            res[name]["lbfgs"].append(h["seconds"] / max(h["n_evals"], 1))
    return {k: {st: float(min(v)) for st, v in d.items()} for k, d in res.items()}


def online_cost(model, mus, n_t=2001):
    """Wall time to evaluate the surrogate (jump times + trajectory on n_t points) at all mus."""
    tg = np.linspace(0.0, model.T, n_t)
    t0 = time.perf_counter()
    for mu in mus:
        fr = model.frozen(mu)
        fr.tau_value()
        fr.predict(tg)
    return time.perf_counter() - t0


# ---------------------------------------------------------------------------
# LaTeX tables
# ---------------------------------------------------------------------------
def sci(x, digits=1):
    if x == 0:
        return "$0$"
    e = int(math.floor(math.log10(abs(x))))
    m = x / 10 ** e
    if round(m, digits) >= 10:
        m, e = m / 10, e + 1
    return f"${m:.{digits}f}\\times 10^{{{e}}}$"


def table_regions(summ, path):
    """Maximum errors of the selected surrogate over the test values of each range of mu.
    Columns: jump times max_j |tau_hat_j - tau*_j|; trajectory error of Theorem 1 (iii)
    (sup over common intervals of |xi_hat - xi*|); relative L2 error of v over [0, T];
    sensitivities max_j |d tau_hat_j/d mu - d tau*_j/d mu|; defect delta_mu (17)."""
    lines = [r"\begin{tabular}{lcccccc}", r"\toprule",
             r" & & \multicolumn{4}{c}{Maximum error} & \\", r"\cmidrule(lr){3-6}",
             r"Range of $\mu$ & Test values & $\tau_j$ [s] & $\xi$, Thm.~1(iii) & $v$, rel.\ $L^2$ "
             r"& $\mathrm{d}\tau_j/\mathrm{d}\mu$ [s] & Maximum defect $\delta_\mu$ \\", r"\midrule"]
    names = dict(below=r"$[0.75,0.76)$, extrapolation", train=r"$[0.76,0.87]$, training range",
                 above=r"$(0.87,0.88]$, extrapolation")
    for reg in ("below", "train", "above"):
        s = summ[reg]
        lines.append(f"{names[reg]} & {s['n']} & {sci(s['tau_err'])} & {sci(s['traj_err'])} & "
                     f"{sci(s['rel_L2_v'])} & {sci(s['dtau_err'])} & {sci(s['delta'])} \\\\")
    lines += [r"\bottomrule", r"\end{tabular}"]
    with open(path, "w") as fh:
        fh.write("\n".join(lines) + "\n")


def table_configs(tried, selected, path):
    """Configurations tried; the one with the smallest training loss (*) is used.  Budgets and
    times are cumulative (a continued configuration includes its parents' training)."""
    lines = [r"\begin{tabular}{cccccccc}", r"\toprule",
             r" & & & & & & \multicolumn{2}{c}{On the training range $[0.76,0.87]$} \\", r"\cmidrule(lr){7-8}",
             r"Width & $N_\mu$ & Parameters & Adam / L-BFGS iterations & Training loss & Training time [s] & "
             r"Maximum defect $\delta_\mu$ & Maximum $\tau_j$ error [s] \\", r"\midrule"]
    for name, rec in tried.items():
        c, info = rec["info"]["conf"], rec["info"]
        mark = r"$^\ast$" if name == selected else ""
        lines.append(f"{c['width']} & {c['n_mu']} & {info['n_params']} & "
                     f"{info['cum_n_adam']} / {info['cum_n_lbfgs']}{mark} & {sci(info['loss'])} & "
                     f"{info['cum_seconds']:.0f} & {sci(rec['summary']['train']['delta'])} & "
                     f"{sci(rec['summary']['train']['tau_err'])} \\\\")
    lines += [r"\bottomrule", r"\end{tabular}"]
    with open(path, "w") as fh:
        fh.write("\n".join(lines) + "\n")


# ---------------------------------------------------------------------------
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--retrain", action="store_true", help="ignore checkpoints and train again")
    ap.add_argument("--smoke", action="store_true", help="tiny budgets (pipeline test)")
    ap.add_argument("--outdir", default=None, help="write everything here instead of results/")
    ap.add_argument("--configs", default=",".join(DEFAULT_CONFIGS), help="comma-separated subset of CONFIGS")
    ap.add_argument("--note", default=DEFAULT_NOTE, help="free-text note stored in the JSON")
    args = ap.parse_args()
    t_start = time.perf_counter()

    train_surr = SMOKE_TRAIN_SURR if args.smoke else TRAIN_SURR
    train_fwd = SMOKE_TRAIN_FWD if args.smoke else dict(cfg.TRAIN)
    res_dir = args.outdir or cfg.RESULTS
    ckdir = os.path.join(res_dir, "parametric_ckpt")
    os.makedirs(ckdir, exist_ok=True)
    names = [n for n in args.configs.split(",") if n]

    # 1. initialization of the jump times by a forward solve at the midpoint
    init = forward_init(ckdir, args.retrain, train_fwd)

    # 2. surrogate training, selection by the final training loss
    tried, models = {}, {}
    for name in names:
        model, info = train_surrogate(name, CONFIGS[name], init["tau_hat"], train_surr, ckdir, args.retrain,
                                      args.smoke)
        models[name] = model
        tried[name] = dict(info=info)
    selected = min(names, key=lambda n: tried[n]["info"]["loss"])
    print(f"selected by training loss: {selected} "
          + ", ".join(f"{n}: {tried[n]['info']['loss']:.3e}" for n in names), flush=True)

    # 3. evaluation (exact solution used only here)
    for name in names:
        t0 = time.perf_counter()
        rows = evaluate(models[name], TEST_MU)
        tried[name]["rows"] = rows
        tried[name]["summary"] = {reg: summarize(rows, reg) for reg in ("train", "below", "above", "extrap")}
        tried[name]["eval_seconds"] = time.perf_counter() - t0
        s = tried[name]["summary"]
        print(f"[{name}] train range: tau_err {s['train']['tau_err']:.2e} s, traj {s['train']['traj_err']:.2e}, "
              f"delta {s['train']['delta']:.2e}; extrapolation: tau_err {s['extrap']['tau_err']:.2e} s, "
              f"traj {s['extrap']['traj_err']:.2e}, delta {s['extrap']['delta']:.2e}", flush=True)

    model = models[selected]
    rows = tried[selected]["rows"]
    summ = tried[selected]["summary"]
    t_online = online_cost(model, TEST_MU)
    md = np.linspace(TEST_MU[0], TEST_MU[-1], 261)
    tau_d, sens_d = surrogate_tau_sens(model, md)
    tau_de, sens_de = exact_tau_sens(md, model.J)
    # sanity check of the exact derivative by central differences of the reference solution
    h = 1e-6
    fd = np.array([(np.array(cfg.reference(m + h).taus) - np.array(cfg.reference(m - h).taus)) / (2 * h)
                   for m in TEST_MU])
    fd_check = float(np.max(np.abs(fd - np.array([r["dtau_exact"] for r in rows]))))

    n_test = len(TEST_MU)
    t0 = time.perf_counter()
    pec = per_eval_cost(init["tau_hat"], CONFIGS[selected], n=20 if args.smoke else 200)
    load = os.getloadavg()
    sel_info = tried[selected]["info"]
    fwd_adam = init["train"]["n_adam"]
    est_fwd = fwd_adam * pec["forward"]["adam"] + (init["n_evals"] - fwd_adam) * pec["forward"]["lbfgs"]
    est_sur = (sel_info["cum_n_adam"] * pec["surrogate"]["adam"]
               + (sel_info["cum_n_evals"] - sel_info["cum_n_adam"]) * pec["surrogate"]["lbfgs"])
    same_conditions = dict(per_eval_s=pec, load_average=list(load), seconds_spent=time.perf_counter() - t0,
                           forward_evals=init["n_evals"], forward_adam=fwd_adam,
                           surrogate_evals=sel_info["cum_n_evals"], surrogate_adam=sel_info["cum_n_adam"],
                           forward_one_s=est_fwd, surrogate_train_s=est_sur,
                           surrogate_total_s=est_sur + est_fwd, forward_all_test_s=est_fwd * n_test,
                           ratio_surrogate_total_to_forward_all=(est_sur + est_fwd) / (est_fwd * n_test),
                           break_even_n_mu=(est_sur + est_fwd) / est_fwd)
    surr_s = tried[selected]["info"]["cum_seconds"]          # including the parents' training
    cost = dict(surrogate_train_s=surr_s, forward_init_s=init["seconds"],
                surrogate_total_s=surr_s + init["seconds"],
                all_configs_train_s=float(sum(tried[n]["info"]["seconds"] for n in names)),
                surrogate_cum_n_evals=tried[selected]["info"]["cum_n_evals"],
                forward_one_s=init["seconds"], n_test=n_test, forward_all_test_s=init["seconds"] * n_test,
                ratio_surrogate_total_to_forward_all=(surr_s + init["seconds"]) / (init["seconds"] * n_test),
                break_even_n_mu=(surr_s + init["seconds"]) / init["seconds"],
                online_eval_all_test_s=t_online, online_eval_per_mu_s=t_online / n_test,
                online_eval_points=2001,
                note_wall_clock="surrogate_* and forward_* above are wall-clock times of the actual runs; the "
                                "surrogate trained under a machine load 2-3x heavier than the forward solve, so "
                                "use 'same_conditions' (per-evaluation costs measured back to back) to compare.",
                same_conditions=same_conditions)

    out = dict(
        study="parametric", section="5.1.6",
        description="Parametric surrogate xi_hat(t, j; mu), tau_j(mu) of the bouncing ball trained on the "
                    "physics only for mu in [0.76, 0.87]; errors, defect (error indicator) and sensitivities on "
                    "45 test values in [0.75, 0.88].",
        environment=environment(),
        settings=dict(guards=list(GUARDS), mu_range=list(MU_RANGE), mu_mid=MU_MID, test_mu=TEST_MU.tolist(),
                      mu_show=list(MU_SHOW), seed=SEED, train_surrogate=dict(train_surr), arch=ARCH,
                      configs={n: CONFIGS[n] for n in names}, weights=cfg.weights(data=False),
                      train_forward=dict(train_fwd), g=cfg.G, q0=cfg.Q0, v0=cfg.V0, T=cfg.T,
                      delta_tol=cfg.DELTA_TOL, smoke=args.smoke, run_note=args.note,
                      configs_defined={n: CONFIGS[n] for n in CONFIGS},
                      selection="smallest final training loss (13) on the common n_mu = 23 training grid",
                      notes="hpinn.train(): stage 'lbfgs_fixed_tau' disabled (n_lbfgs_fixed = 0) since it "
                            "filters parameters by the name 'alpha', which the parametric model does not use."),
        forward_init=init,
        configs_tried={n: dict(info={k: v for k, v in tried[n]["info"].items() if k != "history"},
                               summary=tried[n]["summary"], eval_seconds=tried[n]["eval_seconds"])
                       for n in names},
        selected=selected,
        history={n: tried[n]["info"]["history"] for n in names},
        test=rows,
        summary=summ,
        dense=dict(mu=md.tolist(), tau_hat=tau_d.tolist(), tau_exact=tau_de.tolist(),
                   dtau_hat=sens_d.tolist(), dtau_exact=sens_de.tolist()),
        exact_derivative_fd_check=fd_check,
        cost=cost,
        wall_seconds=time.perf_counter() - t_start,
    )
    path_json = os.path.join(res_dir, "parametric.json")
    save_json(out, path_json)
    table_regions(summ, os.path.join(res_dir, "parametric.tex"))
    table_configs({n: tried[n] for n in names}, selected, os.path.join(res_dir, "parametric_configs.tex"))
    print(f"wrote {path_json} and the tables; cost {cost}", flush=True)
    print(f"total wall time {time.perf_counter() - t_start:.0f} s", flush=True)


if __name__ == "__main__":
    main()
