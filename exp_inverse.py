#!/usr/bin/env python3
"""exp_inverse.py -- the inverse problem of the bouncing ball (Section 5.1.2 of the paper).

For every noise realization (seed) of K noisy height samples:

  1. Algorithm 1 (hpinn.infer_structure): one candidate for every number of jumps
     J = 0, 1, ... (the ball has one guard, hence one jump structure per J), initialized
     from the segmentation of the data, and the acceptance test of Section 3.3.  The
     structure returned is the smallest accepted J.  To show all candidates, every J up to
     J_MAX is trained (stop_at_first=False); this does not change the candidate returned.
  2. Errors of the returned candidate against the exact solution (parameter error, jump-time
     error, trajectory error of Theorem 1 (iii), relative L2 errors of the measured height q
     and of the unmeasured velocity v, the latter also outside windows of half-width
     max_j |tau_hat_j - tau_j*| around the true jumps).
  3. Reference estimator: output-error least squares with the exact event-driven
     solution, mu_LS = argmin_mu sum_k (q*(t_k; mu) - y_k)^2 over M.

The exact solution and mu* are used ONLY to evaluate errors, never for training.

Usage (from the code directory):
  KMP_DUPLICATE_LIB_OK=TRUE python3 exp_inverse.py               # train and write the tables
  KMP_DUPLICATE_LIB_OK=TRUE python3 exp_inverse.py --table-only  # tables from the json
  KMP_DUPLICATE_LIB_OK=TRUE python3 exp_inverse.py --smoke       # quick pipeline test
Outputs: results/inverse.json, results/table_inverse_sweep.tex,
results/table_inverse_seeds.tex, results/models/inverse_seed<s>.pt, logs in results/logs/.
Figures: make_figures.py.
"""
import os

for _v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ.setdefault(_v, "1")
os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")

import argparse  # noqa: E402
import copy  # noqa: E402
import json  # noqa: E402
import sys  # noqa: E402
import time  # noqa: E402

CODE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, CODE)

import numpy as np  # noqa: E402
import torch  # noqa: E402

import config as cfg  # noqa: E402  (sets 1 torch thread, float64)
from config import (ACT, DELTA_TOL, DEPTH, G, J_MAX, K, KAPPA, MU_BOX, MU_INIT,  # noqa: E402
                    MU_STAR, N_COLLOC, NOISE, Q0, RESULTS, RMS_FLOOR, SEEDS, T, TRAIN,
                    V0, WIDTH, family, reference, weights)
from hpinn import (BallReference, ball_data, ball_errors, environment, infer_structure,  # noqa: E402
                   save_json)

NAME = "inverse"
TRAIN_SMOKE = dict(n_adam=40, lr=5e-3, lr_final=1e-4, n_lbfgs=20, n_lbfgs_fixed=10)
LS_STEP = 1e-4                       # grid step of the least-squares reference estimator
N_EVAL = 20001                       # grid of ball_errors (relative L2 errors)


# =============================================================================
# Helpers (evaluation only: the exact solution is never used for training)
# =============================================================================
def windowed_errors(model, ref, half_width, n=N_EVAL):
    """Relative L2 errors of q and v on the grid of ball_errors, excluding the points
    with |t - tau_j*| <= half_width around every true jump (window width 2 half_width)."""
    tg = np.linspace(0.0, ref.T, n)
    xh, _ = model.predict(tg)
    xs, _ = ref.state(tg)
    keep = np.ones(n, dtype=bool)
    for ts in ref.taus:
        keep &= np.abs(tg - ts) > half_width
    eq = xh[keep, 0] - xs[keep, 0]
    ev = xh[keep, 1] - xs[keep, 1]
    return dict(half_width=float(half_width), window_width=float(2 * half_width),
                frac_excluded=float(1.0 - keep.mean()),
                rel_L2_q=float(np.linalg.norm(eq) / np.linalg.norm(xs[keep, 0])),
                rel_L2_v=float(np.linalg.norm(ev) / np.linalg.norm(xs[keep, 1])),
                max_abs_q=float(np.max(np.abs(eq))), max_abs_v=float(np.max(np.abs(ev))))


def defect_at(model, mu):
    """Defect (16)-(17) of a trained candidate evaluated with the parameter mu
    (Corollary 1 (a), eq. (27): delta_{mu*} <= delta_{mu_hat} + L_M |mu_hat - mu*|)."""
    m2 = copy.deepcopy(model)
    m2.mu_fixed = torch.as_tensor(np.atleast_1d(mu), dtype=torch.float64)
    return m2.defect()


def arcs_for_plot(model, n=400):
    th = model.taus().detach().numpy().copy()
    arcs = []
    for j in range(model.J + 1):
        tt = np.linspace(th[j], th[j + 1], n)
        xi, _ = model.arc(j, tt)
        arcs.append(dict(t=tt.tolist(), q=xi[:, 0].tolist(), v=xi[:, 1].tolist()))
    with torch.no_grad():
        x0, x1 = model.endpoints()
    x0, x1 = x0.numpy(), x1.numpy()
    jumps = [dict(tau=float(th[j]), minus=x1[j - 1].tolist(), plus=x0[j].tolist())
             for j in range(1, model.J + 1)]
    return dict(J=model.J, taus=th.tolist(), mu=float(model.mu_value()[0]), arcs=arcs, jumps=jumps)


def stage_starts(hist):
    """Loss-evaluation index at which each training stage starts."""
    out = {}
    for it, st in zip(hist["it"], hist["stage"]):
        if st not in out:
            out[st] = int(it)
    return out


def ls_estimate(t, y, step=LS_STEP):
    """Output-error least squares with the exact event-driven solution BallReference."""
    from scipy.optimize import minimize_scalar
    yk = np.asarray(y, dtype=float)[:, 0]
    lo, hi = MU_BOX[0]

    def cost(mu):
        q = BallReference(Q0, V0, float(mu), G, T).state(t)[0][:, 0]
        return float(np.sum((q - yk) ** 2))

    t0 = time.perf_counter()
    n = int(round((hi - lo) / step))
    grid = lo + step * np.arange(n + 1)
    costs = np.array([cost(m) for m in grid])
    i = int(np.argmin(costs))
    a, b = grid[max(i - 1, 0)], grid[min(i + 1, n)]
    res = minimize_scalar(cost, bounds=(a, b), method="bounded", options=dict(xatol=1e-12))
    mu_ls, c_ls = (float(res.x), float(res.fun)) if res.fun <= costs[i] else (float(grid[i]), float(costs[i]))
    ref_ls, ref = BallReference(Q0, V0, mu_ls, G, T), reference()
    tau_err = (float(np.max(np.abs(np.array(ref_ls.taus) - np.array(ref.taus))))
               if ref_ls.J == ref.J else None)
    # second-smallest local minimum of the grid profile (to document uniqueness)
    locmin = [int(k) for k in range(1, n) if costs[k] < costs[k - 1] and costs[k] <= costs[k + 1]]
    return dict(mu_LS=mu_ls, abs_err=abs(mu_ls - MU_STAR), cost=c_ls, rms=float(np.sqrt(c_ls / len(yk))),
                grid_argmin=float(grid[i]), grid_step=step, grid_interior=bool(0 < i < n),
                n_grid_local_minima=len(locmin),
                grid_local_minima=[[float(grid[k]), float(costs[k])] for k in locmin[:10]],
                taus_LS=list(map(float, ref_ls.taus)), J_LS=ref_ls.J, tau_err_LS=tau_err,
                seconds=time.perf_counter() - t0)


# =============================================================================
# One noise realization (runs in a worker process)
# =============================================================================
def run_seed(job):
    seed, smoke = job
    tag = "_smoke" if smoke else ""
    logdir = os.path.join(RESULTS, "logs")
    os.makedirs(logdir, exist_ok=True)
    log = open(os.path.join(logdir, f"{NAME}{tag}_seed{seed}.log"), "w", buffering=1)
    sys.stdout = sys.stderr = log
    torch.set_num_threads(1)
    train_kwargs = TRAIN_SMOKE if smoke else TRAIN
    ref, fam = reference(), family()
    t, y = ball_data(ref, K, NOISE, seed)
    print(f"seed {seed}: K={K} noise={NOISE}  train={train_kwargs}", flush=True)

    wall0 = time.perf_counter()
    _, records, models = infer_structure(
        fam, t, y, NOISE, J_max=J_MAX, delta_tol=DELTA_TOL, kappa=KAPPA, stop_at_first=False,
        model_kwargs=dict(weights=weights(NOISE), mu_init=MU_INIT, width=WIDTH, depth=DEPTH,
                          n_colloc=N_COLLOC),
        train_kwargs=train_kwargs, seed=1000 * seed, verbose=True, keep_models=True,
        rms_floor=RMS_FLOOR)
    wall = time.perf_counter() - wall0

    # the ball has one guard: one jump structure, hence one candidate, for every J
    cands, selected, state_dicts = [], {}, {}
    for r in records:
        J = r["J"]
        model = models[(J, 0)]
        selected[J] = model
        state_dicts[f"J{J}"] = {k: v.detach().clone() for k, v in model.state_dict().items()}
        d = r["defect"]
        hist = model.history
        cands.append(dict(J=J, net_seed=r["seed"], loss=r["loss"], terms=r["terms"],
                          weighted_terms={k: model.weights.get(k, 0.0) * v for k, v in r["terms"].items()},
                          defect=d, rms=d["rms"], rms_over_noise=d["rms"] / NOISE, mu=r["mu"][0], tau=r["tau"],
                          accepted=bool(r["accepted"]), seconds=r["seconds"], n_evals=int(hist["n_evals"]),
                          stage_starts=stage_starts(hist), errors=ball_errors(model, ref)))

    acc = [c["J"] for c in cands if c["accepted"]]
    J_hat = min(acc) if acc else None
    out = dict(seed=seed, data=dict(t=t.tolist(), y=y[:, 0].tolist()), candidates=cands,
               J_hat=J_hat, accepted_Js=acc,
               search_seconds_total=float(sum(r["seconds"] for r in records)),
               search_seconds_alg1=(float(sum(r["seconds"] for r in records if r["J"] <= J_hat))
                                    if J_hat is not None else None),
               wall_seconds=wall)

    # ---- the accepted candidate (Algorithm 1: smallest accepted J)
    if J_hat is not None:
        model = selected[J_hat]
        err = ball_errors(model, ref)
        acc_out = dict(J=J_hat, errors=err, defect=cands[J_hat]["defect"],
                       rms_over_noise=cands[J_hat]["rms_over_noise"], mu=cands[J_hat]["mu"],
                       tau=cands[J_hat]["tau"])
        if J_hat == ref.J:
            acc_out["tau_err_each"] = (np.abs(np.array(cands[J_hat]["tau"]) - np.array(ref.taus))).tolist()
            acc_out["v_window"] = windowed_errors(model, ref, err["tau_err"])
            acc_out["defect_at_mu_star"] = defect_at(model, MU_STAR)
            acc_out["ratio_tau_err_over_delta"] = err["tau_err"] / cands[J_hat]["defect"]["delta"]
            acc_out["ratio_traj_err_over_delta"] = err["traj_err"] / cands[J_hat]["defect"]["delta"]
        out["accepted"] = acc_out

    # ---- reference estimator (exact solver + least squares)
    out["ls"] = ls_estimate(t, y)
    print(f"LS: mu_LS={out['ls']['mu_LS']:.6f} |err|={out['ls']['abs_err']:.2e} "
          f"({out['ls']['seconds']:.0f}s)", flush=True)

    # ---- data for the figures: arcs of every selected candidate; history of J = J*
    out["arcs"] = {str(J): arcs_for_plot(selected[J]) for J in range(J_MAX + 1)}
    if ref.J <= J_MAX:
        h = selected[ref.J].history
        out["history_Jstar"] = dict(J=ref.J, weights=selected[ref.J].weights,
                                    **{k: h[k] for k in ("it", "total", "terms", "mu", "tau", "stage", "time",
                                                         "stopped", "n_evals", "seconds")})
    os.makedirs(os.path.join(RESULTS, "models"), exist_ok=True)
    torch.save(state_dicts, os.path.join(RESULTS, "models", f"{NAME}{tag}_seed{seed}.pt"))
    print(f"seed {seed} done: J_hat={J_hat} wall {wall:.0f}s", flush=True)
    log.close()
    return out


# =============================================================================
# Driver
# =============================================================================
def settings(smoke):
    return dict(G=G, Q0=Q0, V0=V0, MU_STAR=MU_STAR, T=T, MU_BOX=MU_BOX, K=K, NOISE=NOISE, SEEDS=list(SEEDS),
                WIDTH=WIDTH, DEPTH=DEPTH, ACT=ACT, N_COLLOC=N_COLLOC, weights=weights(NOISE),
                TRAIN=(TRAIN_SMOKE if smoke else TRAIN), MU_INIT=MU_INIT,
                J_MAX=J_MAX, DELTA_TOL=DELTA_TOL, KAPPA=KAPPA, RMS_FLOOR=RMS_FLOOR, LS_STEP=LS_STEP,
                N_EVAL=N_EVAL, infer_structure_seed="1000*seed",
                selection="one candidate per J; J_hat = smallest accepted J (Algorithm 1)",
                v_window="exclude |t - tau_j*| <= max_j |tau_hat_j - tau_j*| (window width 2 max err)",
                std="sample standard deviation (ddof=1) over seeds")


def summarize(seeds_out):
    acc = [s for s in seeds_out if s.get("accepted") and s["accepted"]["J"] == reference().J]
    rows = dict(
        mu_hat=[s["accepted"]["mu"] for s in acc],
        mu_err=[s["accepted"]["errors"]["mu_err"] for s in acc],
        mu_LS_err=[s["ls"]["abs_err"] for s in acc],
        tau_err=[s["accepted"]["errors"]["tau_err"] for s in acc],
        tau_err_LS=[s["ls"]["tau_err_LS"] for s in acc if s["ls"]["tau_err_LS"] is not None],
        traj_err=[s["accepted"]["errors"]["traj_err"] for s in acc],
        traj_err_ext=[s["accepted"]["errors"]["traj_err_ext"] for s in acc],
        rel_L2_q=[s["accepted"]["errors"]["rel_L2_q"] for s in acc],
        rel_L2_v=[s["accepted"]["errors"]["rel_L2_v"] for s in acc],
        rel_L2_v_window=[s["accepted"]["v_window"]["rel_L2_v"] for s in acc],
        rel_L2_q_window=[s["accepted"]["v_window"]["rel_L2_q"] for s in acc],
        delta=[s["accepted"]["defect"]["delta"] for s in acc],
        delta_at_mu_star=[s["accepted"]["defect_at_mu_star"]["delta"] for s in acc],
        rms_over_noise=[s["accepted"]["rms_over_noise"] for s in acc],
        search_seconds_total=[s["search_seconds_total"] for s in acc],
        search_seconds_alg1=[s["search_seconds_alg1"] for s in acc],
        noise_rms_realized_over_noise=[s["noise_rms_realized_over_noise"] for s in acc
                                       if "noise_rms_realized_over_noise" in s],
        abs_mu_minus_mu_LS=[abs(s["accepted"]["mu_minus_mu_LS"]) for s in acc if "mu_minus_mu_LS" in s["accepted"]],
        ls_rms_over_noise=[s["ls"]["rms_over_noise"] for s in acc if "rms_over_noise" in s["ls"]],
        ratio_tau_err_over_delta=[s["accepted"]["ratio_tau_err_over_delta"] for s in acc],
        ratio_traj_err_over_delta=[s["accepted"]["ratio_traj_err_over_delta"] for s in acc],
    )
    out = dict(n_seeds=len(seeds_out), n_correct_structure=len(acc),
               J_hat=[s["J_hat"] for s in seeds_out],
               accepted_Js=[s["accepted_Js"] for s in seeds_out])
    for k, v in rows.items():
        v = np.asarray(v, dtype=float)
        if len(v):
            out[k] = dict(mean=float(v.mean()), std=float(v.std(ddof=1)) if len(v) > 1 else 0.0,
                          min=float(v.min()), max=float(v.max()), values=v.tolist())
    return out


def add_derived(res):
    """Derived quantities (deterministic post-processing of the json; idempotent)."""
    ref = reference()
    for s in res["seeds"]:
        t = np.asarray(s["data"]["t"])
        y = np.asarray(s["data"]["y"])
        q = ref.state(t)[0][:, 0]
        nr = float(np.sqrt(np.mean((y - q) ** 2)))
        s["noise_rms_realized"] = nr                      # rms of y_k - q*(t_k): the attainable misfit
        s["noise_rms_realized_over_noise"] = nr / NOISE
        s["ls"]["rms_over_noise"] = s["ls"]["rms"] / NOISE
        a = s.get("accepted")
        if a:
            a["mu_minus_mu_LS"] = a["mu"] - s["ls"]["mu_LS"]
            a["rms_over_realized_noise"] = a["rms_over_noise"] * NOISE / nr
    res["summary"] = summarize(res["seeds"])
    return res


def run(smoke=False, procs=5, seeds=None):
    import multiprocessing as mp
    seeds = list(SEEDS if seeds is None else seeds)
    jobs = [(s, smoke) for s in seeds]
    t0 = time.perf_counter()
    outs = []
    with mp.get_context("spawn").Pool(processes=min(procs, len(jobs))) as pool:
        for o in pool.imap_unordered(run_seed, jobs, chunksize=1):
            outs.append(o)
            print(f"[{time.perf_counter() - t0:6.0f}s] seed {o['seed']} done: J_hat={o['J_hat']} "
                  f"accepted={o['accepted_Js']}", flush=True)
    outs.sort(key=lambda o: o["seed"])
    ref = reference()
    res = dict(study=NAME, script=os.path.basename(__file__), smoke=smoke, environment=environment(),
               settings=settings(smoke),
               reference=dict(taus=list(map(float, ref.taus)), J=ref.J,
                              impact_velocities=ref.impact_velocities().tolist(), post=ref.post),
               seeds=outs, summary=None, wall_seconds=time.perf_counter() - t0)
    res = add_derived(res)
    path = os.path.join(RESULTS, f"{NAME}{'_smoke' if smoke else ''}.json")
    save_json(res, path)
    print("wrote", path, flush=True)
    return res


# =============================================================================
# Tables
# =============================================================================
def sci(x, d=2):
    """LaTeX scientific notation with d significant digits."""
    if x is None or (isinstance(x, float) and not np.isfinite(x)):
        return "--"
    if x == 0:
        return "$0$"
    e = int(np.floor(np.log10(abs(x))))
    m = x / 10 ** e
    if round(abs(m), d - 1) >= 10:
        m, e = m / 10, e + 1
    if -1 <= e <= 2:
        return f"${x:.{max(d - 1 - e, 0)}f}$"
    return f"${m:.{d - 1}f}{{\\times}}10^{{{e}}}$"


def pm(vals, d=2):
    """mean +- sample std with a common power of ten."""
    v = np.asarray(vals, dtype=float)
    mu, sd = float(v.mean()), float(v.std(ddof=1)) if len(v) > 1 else 0.0
    if mu == 0:
        return "$0$"
    e = int(np.floor(np.log10(abs(mu))))
    if -1 <= e <= 2:
        dec = max(d - 1 - e, 0)
        return f"${mu:.{dec}f}\\pm{sd:.{dec}f}$"
    return f"$({mu / 10 ** e:.{d - 1}f}\\pm{sd / 10 ** e:.{d - 1}f}){{\\times}}10^{{{e}}}$"


def fixed(x, dec):
    return f"${x:.{dec}f}$"


def sig3(x):
    """Three significant digits in fixed notation (239, 71.2, 1.10, 0.715)."""
    dec = max(0, 2 - int(np.floor(np.log10(abs(x))))) if x else 0
    return f"${x:.{dec}f}$"


def write_tables(res, tag=""):
    s0 = res["seeds"][0]
    lines = [r"\begin{tabular}{rccccccccccc}", r"\toprule",
             r"$J$ & loss & misfit (cm) & $\delta_{\mathrm{init}}$ & $\delta_{\mathrm{flow}}$ & "
             r"$\delta_{\mathrm{jump}}$ & $\delta_{\mathrm{guard}}$ & $\delta_C$ & $\delta_D$ & $\delta$ & "
             r"$\hat\mu$ & accepted \\", r"\midrule"]
    for c in s0["candidates"]:
        d = c["defect"]
        r = 100 * c["rms"]
        nj = (lambda x: "--") if c["J"] == 0 else sci          # no jump: no jump, guard or D component
        lines.append(" & ".join([str(c["J"]), sci(c["loss"], 3), sig3(r),
                                 sci(d["init"]), sci(d["flow"]), nj(d["jump"]), nj(d["guard"]),
                                 sci(d["C"]), nj(d["D"]), sci(d["delta"]), fixed(c["mu"], 4),
                                 "yes" if c["accepted"] else "no"]) + r" \\")
    lines += [r"\bottomrule", r"\end{tabular}"]
    p1 = os.path.join(RESULTS, f"table_{NAME}_sweep{tag}.tex")
    with open(p1, "w") as fh:
        fh.write(f"% seed {s0['seed']}: the candidate of every J, "
                 f"delta_tol = {DELTA_TOL}, rms <= {KAPPA} x noise ({NOISE} m). Generated by exp_inverse.py\n"
                 "% loss = final value of (13); misfit = sqrt(L_data) in cm; for J = 0 mu does not enter the loss "
                 f"and stays at its initial value {MU_INIT}; mu_hat in M = {list(MU_BOX[0])}\n")
        fh.write("\n".join(lines) + "\n")

    # one row per seed + mean +- std; each error column carries a power of ten in its header
    acc = [s for s in res["seeds"] if s.get("accepted") and s["accepted"]["J"] == res["reference"]["J"]]
    if not acc:                               # no realization with the correct structure (smoke runs)
        return p1, None
    cols = [  # (header, unit, getter)
        (r"$|\hat\mu-\mu^\star|$", "", lambda s: s["accepted"]["errors"]["mu_err"]),
        (r"$|\mu_{\mathrm{LS}}-\mu^\star|$", "", lambda s: s["ls"]["abs_err"]),
        (r"$\max_j|\Delta\tau_j|$", "s", lambda s: s["accepted"]["errors"]["tau_err"]),
        (r"traj.\ error", "", lambda s: s["accepted"]["errors"]["traj_err"]),
        (r"rel.\ $L^2$, $v$", "", lambda s: s["accepted"]["errors"]["rel_L2_v"]),
        (r"excl.\ windows", "", lambda s: s["accepted"]["v_window"]["rel_L2_v"]),
        (r"$\delta$", "", lambda s: s["accepted"]["defect"]["delta"]),
    ]
    scaled = []
    for hd, unit, f in cols:
        v = np.array([f(s) for s in acc])
        e = int(np.floor(np.log10(v.mean())))
        dec = 2 if (v / 10.0 ** e).min() < 1 else 1
        scaled.append((hd, unit, f, e, dec))
    head1 = ["seed", r"$\hat J$", r"$\hat\mu$"] + [c[0] for c in scaled] + ["rms/noise", "time"]
    head2 = ["", "", ""] + [rf"($10^{{{c[3]}}}$" + (rf"\,{c[1]})" if c[1] else ")") for c in scaled] + ["", "(s)"]
    lines = [r"\begin{tabular}{l" + "c" * (len(head1) - 1) + "}", r"\toprule",
             " & ".join(head1) + r" \\", " & ".join(head2) + r" \\", r"\midrule"]
    for s in res["seeds"]:
        a = s.get("accepted")
        if a is None or a["J"] != res["reference"]["J"]:
            lines.append(f"{s['seed']} & {a['J'] if a else 'none'} & \\multicolumn{{{len(head1) - 2}}}{{c}}"
                         r"{wrong or no structure accepted} \\")
            continue
        row = [str(s["seed"]), str(a["J"]), fixed(a["mu"], 4)]
        row += [f"${f(s) / 10.0 ** e:.{dec}f}$" for hd, unit, f, e, dec in scaled]
        row += [sig3(a["rms_over_noise"]), fixed(s["search_seconds_total"], 0)]
        lines.append(" & ".join(row) + r" \\")
    if len(acc) > 1:
        def mstd(v, dec, scale=1.0):
            v = np.asarray(v, dtype=float) / scale
            return f"${v.mean():.{dec}f}\\pm{v.std(ddof=1):.{dec}f}$"
        Js = [s["accepted"]["J"] for s in acc]
        row = [r"mean $\pm$ std", str(Js[0]) if len(set(Js)) == 1 else mstd(Js, 1),
               mstd([s["accepted"]["mu"] for s in acc], 4)]
        row += [mstd([f(s) for s in acc], dec, 10.0 ** e) for hd, unit, f, e, dec in scaled]
        row += [mstd([s["accepted"]["rms_over_noise"] for s in acc], 2),
                mstd([s["search_seconds_total"] for s in acc], 0)]
        lines += [r"\midrule", " & ".join(row) + r" \\"]
    lines += [r"\bottomrule", r"\end{tabular}"]
    p2 = os.path.join(RESULTS, f"table_{NAME}_seeds{tag}.tex")
    with open(p2, "w") as fh:
        fh.write(f"% accepted candidate per noise seed (K = {K}, noise {NOISE} m, mu* = {MU_STAR}); "
                 "traj. error = Theorem 1 (iii), sup over common intervals of |xi_hat - xi*| (Euclidean, (q [m], v [m/s])); "
                 "Delta tau_j = tau_hat_j - tau_j*; rel. L2, v = relative L2 error of the unmeasured velocity on [0, T]; "
                 "excl. windows = the same outside windows |t - tau_j*| <= max_j |Delta tau_j|; time = all 7 trainings "
                 "(J = 0..6), one core; std = sample std. Generated by exp_inverse.py\n")
        fh.write("\n".join(lines) + "\n")
    return p1, p2


def make_outputs(res, tag=""):
    write_tables(res, tag)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--table-only", action="store_true")
    ap.add_argument("--procs", type=int, default=5, help="worker processes (one per noise realization)")
    ap.add_argument("--seeds", type=int, nargs="*", default=None)
    a = ap.parse_args()
    tag = "_smoke" if a.smoke else ""
    if a.table_only:
        with open(os.path.join(RESULTS, f"{NAME}{tag}.json")) as fh:
            res = json.load(fh)
    else:
        res = run(smoke=a.smoke, procs=a.procs, seeds=(a.seeds if a.seeds else ([0, 1] if a.smoke else None)))
    res = add_derived(res)
    save_json(res, os.path.join(RESULTS, f"{NAME}{tag}.json"))
    make_outputs(res, tag)
    print("done", flush=True)
