"""exp_data.py -- influence of the amount and quality of the data (Section 5.1.5 of the paper;
cf. Fig. 9 of Haghighat et al., CMAME 2021).

Study (bouncing ball, Example 1, all other settings from config.py):
  (a) number of height samples K in {10, 20, 40, 80, 160} at noise std NOISE = 0.05 m;
  (b) noise std in {0, 0.01, 0.02, 0.10} m at K = 40 (0.05 m is covered by (a)).
For every setting and every seed in SEEDS:
  * data = ball_data(reference(), K, noise, seed);
  * Algorithm 1 = infer_structure(...) as stated (it stops at the first accepted J), with the
    settings of config.py and seed = 1000*seed;
  * errors of the returned candidate w.r.t. the exact solution (ball_errors); if no candidate
    is accepted, the candidate with the smallest loss is reported instead (accepted = False);
  * the defect and data misfit of every candidate that was trained;
  * the reference least-squares estimate mu_LS = argmin_{mu in M} sum_k (q_mu(t_k) - y_k)^2
    with the exact event-driven solution q_mu (dense grid over M, then bounded refinement);
  * the Cramer-Rao standard deviation sigma_CR of mu for the sampling times of the dataset
    (exact model); 0.6745 sigma_CR is the median |error| of an efficient estimator.
The exact solution is used only for the errors, mu_LS and sigma_CR, never to train a PINN.

Diagnostic (--diag, not part of the results of Algorithm 1): for runs without the correct
structure and K < 4(J*+1) (where segment_init falls back to evenly spaced initial jump times
on [0, t_K]), the J = 3 candidate is trained again with the initial jump times evenly spaced
on [0, T]; same network seed.  Output: results/data_diag.json.

Outputs: results/data.json, results/table_data.tex; one file per run in results/data_parts/
(the study can be resumed).  Figure: make_figures.py.

Usage (from the code directory):
  KMP_DUPLICATE_LIB_OK=TRUE python3 exp_data.py [--procs 4]   # run, then report
  KMP_DUPLICATE_LIB_OK=TRUE python3 exp_data.py --report        # report from saved runs only
  KMP_DUPLICATE_LIB_OK=TRUE python3 exp_data.py --diag --procs 3
"""
import argparse
import json
import multiprocessing as mp
import os
import sys
import time

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")

CODE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, CODE)

import numpy as np  # noqa: E402

import config as cfg  # noqa: E402  (sets torch to 1 thread, float64)
from hpinn import ball_data, ball_errors, environment, infer_structure, save_json  # noqa: E402

NAME = "data"
K_LIST = (10, 20, 40, 80, 160)          # (a) at noise = cfg.NOISE
NOISE_LIST = (0.0, 0.01, 0.02, 0.10)    # (b) at K = cfg.K
LS_GRID = 1401                           # grid over M = [0.3, 1] (step 5e-4), then bounded refinement
PARTS = os.path.join(cfg.RESULTS, "data_parts")


# -----------------------------------------------------------------------------
# Settings and runs
# -----------------------------------------------------------------------------
def setting(K, noise, group):
    return dict(name=f"K{K:03d}_s{noise:.3f}", group=group, K=int(K), noise=float(noise))


def all_settings():
    out = [setting(K, cfg.NOISE, "K") for K in K_LIST]
    out += [setting(cfg.K, s, "noise") for s in NOISE_LIST]
    return out


def part_path(st, seed):
    return os.path.join(PARTS, f"{st['name']}_seed{seed}.json")


def q_exact(mu, t):
    """Exact height of the ball with restitution mu at the times t.  BallReference
    extrapolates the last arc below the ground after the Zeno time (mu < 0.632 for
    T = 2), so the height is clamped at 0 (the ball then rests on the ground)."""
    xi, _ = cfg.reference(mu=float(mu)).state(t)
    return np.maximum(xi[:, 0], 0.0)


def least_squares_mu(t, y):
    """mu_LS = argmin over M of the squared misfit of the exact event-driven solution."""
    from scipy.optimize import minimize_scalar
    y = np.asarray(y, dtype=float).reshape(-1)
    lo, hi = cfg.MU_BOX[0]
    grid = np.linspace(lo, hi, LS_GRID)

    def sse(m):
        return float(np.sum((q_exact(m, t) - y) ** 2))

    vals = np.array([sse(m) for m in grid])
    i = int(np.argmin(vals))
    a, b = grid[max(i - 1, 0)], grid[min(i + 1, LS_GRID - 1)]
    res = minimize_scalar(sse, bounds=(a, b), method="bounded", options=dict(xatol=1e-12))
    if res.fun <= vals[i]:
        return float(res.x), float(res.fun)
    return float(grid[i]), float(vals[i])


def crb_se(t, noise, h=1e-6):
    """Cramer-Rao standard deviation of an unbiased estimator of mu from the samples at the
    times t (exact model, Gaussian noise): noise / sqrt(sum_k (dq*(t_k)/dmu)^2), with the
    sensitivity dq*/dmu at mu* by central differences.  Used only as a reference."""
    if noise <= 0:
        return 0.0
    t = np.asarray(t, dtype=float)
    dq = (q_exact(cfg.MU_STAR + h, t) - q_exact(cfg.MU_STAR - h, t)) / (2 * h)
    return float(noise / np.sqrt(np.sum(dq ** 2)))


HALF_NORMAL_MEDIAN = 0.6745     # median of |N(0, 1)|


def run_one(task):
    st, seed = task
    path = part_path(st, seed)
    if os.path.exists(path):
        with open(path) as fh:
            return json.load(fh)
    cfg.seed_everything(seed)
    ref = cfg.reference()
    t, y = ball_data(ref, st["K"], st["noise"], seed)
    model_kwargs = dict(weights=cfg.weights(st["noise"]), mu_init=cfg.MU_INIT, width=cfg.WIDTH,
                        depth=cfg.DEPTH, n_colloc=cfg.N_COLLOC)
    t0 = time.perf_counter()
    model, records, models = infer_structure(cfg.family(), t, y, noise=st["noise"], J_max=cfg.J_MAX,
                                             delta_tol=cfg.DELTA_TOL, kappa=cfg.KAPPA, stop_at_first=True,
                                             rms_floor=cfg.RMS_FLOOR, model_kwargs=model_kwargs,
                                             train_kwargs=cfg.TRAIN, seed=1000 * seed, verbose=False,
                                             keep_models=True)
    wall = time.perf_counter() - t0
    if model is None:               # no structure accepted: report the candidate with the smallest loss
        rec = min(records, key=lambda r: r["loss"])
        model = models[(rec["J"], 0)]
    else:
        rec = [r for r in records if r["seed"] == model.config["seed"]][0]
    err = ball_errors(model, ref)
    mu_ls, sse_ls = least_squares_mu(t, y)
    out = dict(setting=st, seed=int(seed), alg_seed=1000 * int(seed), t=t, y=y[:, 0],
               J=int(model.J), accepted=bool(rec["accepted"]),
               correct=bool(rec["accepted"] and model.J == ref.J),
               n_candidates=len(records), seconds=wall,
               train_seconds=float(sum(r["seconds"] for r in records)),
               returned=dict(seed=rec["seed"], defect=rec["defect"], mu=rec["mu"],
                             tau=rec["tau"], loss=rec["loss"]),
               errors=err, mu_ls=mu_ls, mu_ls_err=abs(mu_ls - cfg.MU_STAR),
               sse_ls=sse_ls, rms_ls=float(np.sqrt(sse_ls / len(t))),
               candidates=records)
    os.makedirs(PARTS, exist_ok=True)
    save_json(out, path)
    return out


def tasks_in_order():
    """Longest runs first (fewest/noisiest data may need more candidate structures)."""
    st = {s["name"]: s for s in all_settings()}
    order = sorted(st, key=lambda n: (st[n]["K"], -st[n]["noise"]))
    return [(st[n], seed) for n in order for seed in cfg.SEEDS]


def describe(out):
    cands = " ".join(f"J{c['J']}:d={c['defect']['delta']:.1e},rms={c['defect']['rms']:.1e}"
                     f"{'*' if c['accepted'] else ''}" for c in out["candidates"])
    e = out["errors"]
    extra = (f" tau_err {e['tau_err']:.1e} traj {e['traj_err']:.1e}" if "tau_err" in e else "")
    return (f"{out['setting']['name']} seed {out['seed']}: J={out['J']} acc={out['accepted']} "
            f"mu={e['mu'][0]:.5f} (err {e['mu_err']:.1e}, LS err {out['mu_ls_err']:.1e}){extra} "
            f"[{out['n_candidates']} cand, {out['seconds']:.0f} s] | {cands}")


# -----------------------------------------------------------------------------
# Report: data.json, table, figure
# -----------------------------------------------------------------------------
def load_runs():
    runs = {}
    for st in all_settings():
        for seed in cfg.SEEDS:
            p = part_path(st, seed)
            if os.path.exists(p):
                with open(p) as fh:
                    runs[(st["name"], seed)] = json.load(fh)
    return runs


def _med(x):
    return float(np.median(x)) if len(x) else None


def _max(x):
    return float(np.max(x)) if len(x) else None


def summarize(runs):
    summ = {}
    for st in all_settings():
        rs = [runs[(st["name"], s)] for s in cfg.SEEDS if (st["name"], s) in runs]
        if not rs:
            continue
        ok = [r for r in rs if r["correct"]]
        d = dict(K=st["K"], noise=st["noise"], group=st["group"], n_runs=len(rs),
                 n_correct=len(ok), seeds=[r["seed"] for r in rs],
                 J=[r["J"] for r in rs], accepted=[r["accepted"] for r in rs],
                 mu_hat=[r["errors"]["mu"][0] for r in rs],
                 mu_err=[r["errors"]["mu_err"] for r in rs],
                 mu_ls=[r["mu_ls"] for r in rs], mu_ls_err=[r["mu_ls_err"] for r in rs],
                 rms_over_noise=[r["returned"]["defect"]["rms"] / st["noise"] if st["noise"] > 0 else None
                                 for r in rs],
                 rms=[r["returned"]["defect"]["rms"] for r in rs],
                 rms_ls=[r["rms_ls"] for r in rs],
                 delta=[r["returned"]["defect"]["delta"] for r in rs],
                 n_candidates=[r["n_candidates"] for r in rs],
                 seconds=[r["seconds"] for r in rs])
        d["n_wrong"] = sum(1 for r in rs if r["accepted"] and not r["correct"])   # other J accepted
        d["n_none"] = sum(1 for r in rs if not r["accepted"])                    # no candidate accepted
        # errors of the accepted runs with the correct structure (the outputs of Algorithm 1)
        d["mu_err_correct"] = [r["errors"]["mu_err"] for r in ok]
        d["mu_ls_err_correct"] = [r["mu_ls_err"] for r in ok]          # LS on the same datasets
        d["tau_err"] = [r["errors"]["tau_err"] for r in ok]
        d["traj_err"] = [r["errors"]["traj_err"] for r in ok]
        d["traj_err_ext"] = [r["errors"]["traj_err_ext"] for r in ok]
        d["rel_L2_q"] = [r["errors"]["rel_L2_q"] for r in ok]
        d["rel_L2_v"] = [r["errors"]["rel_L2_v"] for r in ok]
        d["delta_correct"] = [r["returned"]["defect"]["delta"] for r in ok]
        d["rms_over_noise_correct"] = [r["returned"]["defect"]["rms"] / st["noise"] for r in ok] if st["noise"] > 0 else []
        d["rms_correct"] = [r["returned"]["defect"]["rms"] for r in ok]
        d["mu_err_over_ls_correct"] = [r["errors"]["mu_err"] / r["mu_ls_err"] for r in ok if r["mu_ls_err"] > 0]
        for k in ("mu_err", "mu_err_correct", "mu_ls_err", "mu_ls_err_correct", "tau_err", "traj_err",
                  "traj_err_ext", "rel_L2_q", "rel_L2_v", "delta", "delta_correct", "rms", "rms_correct",
                  "rms_over_noise_correct", "mu_err_over_ls_correct", "seconds", "n_candidates"):
            d[k + "_median"] = _med(d[k])
            d[k + "_max"] = _max(d[k])
        d["mu_err_over_ls"] = [a / b if b > 0 else None for a, b in zip(d["mu_err"], d["mu_ls_err"])]
        # Cramer-Rao reference: expected median |error| of an efficient estimator, 0.6745 * SE
        d["crb_se"] = [crb_se(r["t"], st["noise"]) for r in rs]
        d["crb_median_abs_err"] = HALF_NORMAL_MEDIAN * float(np.median(d["crb_se"]))
        d["mu_err_over_crb_correct"] = [r["errors"]["mu_err"] / se for r, se in zip(rs, d["crb_se"])
                                        if r["correct"] and se > 0]
        d["mu_ls_err_over_crb"] = [r["mu_ls_err"] / se for r, se in zip(rs, d["crb_se"]) if se > 0]
        # counterfactual: the acceptance test without the two inequality checks (delta_C, delta_D)
        d["no_ineq"] = [no_inequality_check(r) for r in rs]
        # runs without the correct structure: what was returned and why J = 3 was not accepted
        d["failures"] = [failure_report(r) for r in rs if not r["correct"]]
        summ[st["name"]] = d
    return summ


def rms_tol(noise):
    return max(cfg.KAPPA * noise, cfg.RMS_FLOOR)


def no_inequality_check(r):
    """Which J Algorithm 1 would have returned if the defect omitted delta_C and delta_D
    (smallest J with a trained candidate passing the test with the four equality defects)."""
    tol = rms_tol(r["setting"]["noise"])
    passed, only_ineq = [], []
    for c in r["candidates"]:
        d = c["defect"]
        d_eq = max(d["init"], d["flow"], d["jump"], d["guard"])
        if d_eq <= cfg.DELTA_TOL and d["rms"] <= tol:
            passed.append(c["J"])
            if not c["accepted"]:
                only_ineq.append(dict(J=c["J"], delta_eq=d_eq, C=d["C"], D=d["D"],
                                      rms=d["rms"], mu=c["mu"][0]))
    J_cf = min(passed) if passed else None
    return dict(seed=r["seed"], J_without_ineq=J_cf, wrong_without_ineq=(J_cf is not None and J_cf != cfg.reference().J),
                rejected_only_by_ineq=only_ineq)


def failure_report(r):
    ref = cfg.reference()
    t = np.asarray(r["t"])
    cands = [dict(J=c["J"], defect=c["defect"], mu=c["mu"][0], tau=c["tau"],
                  accepted=c["accepted"]) for c in r["candidates"]]
    best3 = min((c for c in cands if c["J"] == 3), key=lambda c: c["defect"]["delta"], default=None)
    return dict(seed=r["seed"], J_returned=r["J"], accepted=r["accepted"],
                delta=r["returned"]["defect"]["delta"], rms=r["returned"]["defect"]["rms"],
                defect=r["returned"]["defect"], mu=r["errors"]["mu"][0], tau=r["returned"]["tau"],
                samples_per_true_interval=np.histogram(t, bins=ref.tau_full())[0].tolist(),
                last_sample_time=float(t[-1]), mu_ls=r["mu_ls"], rms_ls=r["rms_ls"],
                exact_at_mu_ls_passes_rms_test=bool(r["rms_ls"] <= rms_tol(r["setting"]["noise"])),
                best_J3_candidate=best3, candidates=cands)


def settings_used():
    return dict(g=cfg.G, q0=cfg.Q0, v0=cfg.V0, mu_star=cfg.MU_STAR, T=cfg.T, mu_box=cfg.MU_BOX,
                K_list=K_LIST, noise_K=cfg.NOISE, noise_list=NOISE_LIST, K_noise=cfg.K, seeds=cfg.SEEDS,
                width=cfg.WIDTH, depth=cfg.DEPTH, act=cfg.ACT, n_colloc=cfg.N_COLLOC,
                weights={f"{s:.3f}": cfg.weights(s) for s in sorted(set((cfg.NOISE,) + NOISE_LIST))},
                train=cfg.TRAIN, mu_init=cfg.MU_INIT,
                J_max=cfg.J_MAX, delta_tol=cfg.DELTA_TOL, kappa=cfg.KAPPA, rms_floor=cfg.RMS_FLOOR,
                alg_seed="1000*seed", data="ball_data(reference(), K, noise, seed), uniform random times",
                ls=dict(grid=LS_GRID, refine="scipy minimize_scalar bounded on the grid cell, xatol 1e-12",
                        model="exact event-driven solution, height clamped at 0 after a Zeno time"),
                reference=dict(J=cfg.reference().J, taus=cfg.reference().taus))


def fmt_sci(x, digits=1):
    if x is None:
        return "--"
    if abs(x) < 1e-10:                 # e.g. least squares on noise-free data (exact up to round-off)
        return "$<10^{-10}$"
    e = int(np.floor(np.log10(abs(x))))
    m = x / 10 ** e
    if round(m, digits) >= 10:
        m, e = m / 10, e + 1
    return f"${m:.{digits}f}\\times 10^{{{e}}}$"


def write_table(summ, path):
    lines = [r"\begin{tabular}{rr c cc c cc}", r"\toprule",
             r"$K$ & $\varsigma$ [cm] & correct $J$ & \multicolumn{2}{c}{$e_\mu$} & "
             r"$e_\mu$, least squares & $e_\tau$ [s] & $e_\xi$ \\",
             r"\cmidrule(lr){4-5}",
             r" & & & median & max & median & median & median \\", r"\midrule"]
    blocks = [[s["name"] for s in all_settings() if s["group"] == "K"],
              sorted([s["name"] for s in all_settings() if s["group"] == "noise"] + [f"K{cfg.K:03d}_s{cfg.NOISE:.3f}"],
                     key=lambda n: float(n.split("_s")[1]))]
    for b, names in enumerate(blocks):
        if b:
            lines.append(r"\midrule")
        for n in names:
            if n not in summ:
                continue
            d = summ[n]
            noise = "0" if d["noise"] == 0 else f"{100 * d['noise']:g}"
            lines.append(f"{d['K']} & {noise} & {d['n_correct']}/{d['n_runs']} & "
                         f"{fmt_sci(d['mu_err_correct_median'])} & {fmt_sci(d['mu_err_correct_max'])} & "
                         f"{fmt_sci(d['mu_ls_err_correct_median'])} & {fmt_sci(d['tau_err_median'])} & "
                         f"{fmt_sci(d['traj_err_median'])} \\\\")
    lines += [r"\bottomrule", r"\end{tabular}"]
    with open(path, "w") as fh:
        fh.write("\n".join(lines) + "\n")


def report():
    runs = load_runs()
    if not runs:
        print("no runs found")
        return
    summ = summarize(runs)
    key = dict(environment=environment(), settings=settings_used(), n_runs=len(runs),
               summary=summ,
               runs={f"{n}_seed{s}": r for (n, s), r in sorted(runs.items())})
    ok = [r for r in runs.values() if r["correct"]]
    key["overall"] = dict(n_correct=len(ok), n_runs=len(runs),
                          tau_err_max=_max([r["errors"]["tau_err"] for r in ok]),
                          traj_err_max=_max([r["errors"]["traj_err"] for r in ok]),
                          seconds_total=float(sum(r["seconds"] for r in runs.values())),
                          train_seconds_total=float(sum(r["train_seconds"] for r in runs.values())))
    save_json(key, os.path.join(cfg.RESULTS, f"{NAME}.json"))
    write_table(summ, os.path.join(cfg.RESULTS, "table_data.tex"))
    for n, d in summ.items():
        print(f"{n}: {d['n_correct']}/{d['n_runs']} correct ({d['n_wrong']} wrong J, {d['n_none']} none); "
              f"mu err (correct) med {d['mu_err_correct_median']} max {d['mu_err_correct_max']}; "
              f"LS med {d['mu_ls_err_median']:.2e}; tau med {d['tau_err_median']} max {d['tau_err_max']}; "
              f"traj med {d['traj_err_median']}")
        for w in d["failures"]:
            print(f"   failure: seed {w['seed']} returned J={w['J_returned']} accepted={w['accepted']} "
                  f"delta {w['delta']:.2e} rms {w['rms']:.2e} mu {w['mu']:.4f}; samples/interval "
                  f"{w['samples_per_true_interval']}, rms_LS {w['rms_ls']:.2e}")
        for c in d["no_ineq"]:
            if c["rejected_only_by_ineq"]:
                print(f"   seed {c['seed']}: without delta_C/delta_D Algorithm 1 would return J={c['J_without_ineq']}; "
                      f"rejected only by the inequality checks: {c['rejected_only_by_ineq']}")


# -----------------------------------------------------------------------------
# Diagnostic of the failed runs (not part of Algorithm 1's results)
# -----------------------------------------------------------------------------
def diag_one(task):
    """Train the J = 3 candidate again for a run without the correct structure, with the same
    network seed, but with the fallback initial jump times of segment_init (used when
    K < 4(J+1)) spread uniformly over the horizon [0, T] instead of over the data range
    [0, t_K].  Uses no information about the exact solution."""
    from hpinn import HybridPINN, accept, segment_init, train
    st, seed = task
    with open(part_path(st, seed)) as fh:
        r = json.load(fh)
    t, y = np.asarray(r["t"]), np.asarray(r["y"]).reshape(-1, 1)
    fam, ref, J = cfg.family(), cfg.reference(), 3
    sd = 1000 * seed + 1000 * J                             # the seed infer_structure used for J = 3
    model = HybridPINN(fam, (0,) * J, t, y, seed=sd, weights=cfg.weights(st["noise"]), mu_init=cfg.MU_INIT,
                       width=cfg.WIDTH, depth=cfg.DEPTH, n_colloc=cfg.N_COLLOC)
    tau0 = np.linspace(0.0, cfg.T, J + 2)[1:-1]
    model.set_jump_times(tau0)
    hist = train(model, **cfg.TRAIN)
    d = model.defect()
    out = [dict(seed=sd, tau_init=tau0, tau_init_algorithm1=segment_init(t, y, J),
                defect=d, accepted=accept(d, cfg.DELTA_TOL, st["noise"], cfg.KAPPA, cfg.RMS_FLOOR),
                mu=model.mu_value().tolist(), tau=model.tau_value().tolist(),
                errors=ball_errors(model, ref), seconds=hist["seconds"])]
    return dict(setting=st, seed=seed, candidates=out)


def run_diag(procs):
    runs = load_runs()
    tasks = [(r["setting"], r["seed"]) for r in runs.values()
             if not r["correct"] and r["setting"]["K"] < 4 * (cfg.reference().J + 1)]
    print(f"diagnostic: {len(tasks)} runs", flush=True)
    res = []
    with mp.get_context("spawn").Pool(max(1, min(procs, len(tasks)))) as pool:
        for o in pool.imap_unordered(diag_one, tasks, chunksize=1):
            for c in o["candidates"]:
                print(f"{o['setting']['name']} seed {o['seed']}: init {np.round(c['tau_init'], 3).tolist()} "
                      f"-> delta {c['defect']['delta']:.2e} (C {c['defect']['C']:.1e}) rms {c['defect']['rms']:.2e} "
                      f"mu {c['mu'][0]:.5f} tau {np.round(c['tau'], 4).tolist()} accepted {c['accepted']}", flush=True)
            res.append(o)
    save_json(dict(environment=environment(), settings=settings_used(),
                   description="The J = 3 candidate of the runs without the correct structure, trained again with "
                               "the fallback initial jump times spread over [0, T] instead of [0, t_K]; same "
                               "network seed as Algorithm 1; no information about the exact solution",
                   runs=sorted(res, key=lambda o: (o["setting"]["name"], o["seed"]))),
              os.path.join(cfg.RESULTS, f"{NAME}_diag.json"))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--procs", type=int, default=4)
    ap.add_argument("--report", action="store_true")
    ap.add_argument("--diag", action="store_true")
    args = ap.parse_args()
    if args.diag:
        run_diag(args.procs)
        sys.exit(0)
    if not args.report:
        tasks = tasks_in_order()
        print(f"{len(tasks)} runs on {args.procs} processes; environment {environment()}", flush=True)
        t0 = time.perf_counter()
        with mp.get_context("spawn").Pool(args.procs) as pool:
            for k, out in enumerate(pool.imap_unordered(run_one, tasks, chunksize=1)):
                print(f"[{k + 1}/{len(tasks)} {time.perf_counter() - t0:.0f}s] {describe(out)}", flush=True)
        print(f"all runs done in {time.perf_counter() - t0:.0f} s", flush=True)
    report()
