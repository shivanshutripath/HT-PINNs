"""exp_transfer.py -- transfer learning (Section 5.1.6 of the paper; cf. Section 3.6 and
Fig. 13 of Haghighat et al., 2021).

Base model: the J = 3 candidate trained on the seed-0 dataset at mu* = 0.8 with the default
settings of config.py (network seed 3000 = the J = 3 candidate of
infer_structure(seed=0), segment_init jump times, MU_INIT, TRAIN, weights(NOISE_T)).

New inverse problems: data generated with mu_new in {0.76, 0.78, 0.82, 0.84, 0.86, 0.88}
(J* = 3 for each, checked), K = 40 samples, noise std NOISE_T = 0.01 m (not config.NOISE), data seeds {1, 2, 3}.

  cold start  fresh model (network seed 3000, segment_init on the new data, MU_INIT), TRAIN;
  warm start  the base model's parameters (networks, jump-time logits alpha, mu_raw), then
              Adam with lr 1e-3 -> 1e-5 for up to 3000 steps and L-BFGS as in TRAIN.

Both are monitored every 25 loss evaluations by the acceptance test of Section 3.3 (defect
with n_fine = 1001 and rms misfit) and stopped at the first acceptance.

Third variant (stored as "extra_runs"):
  warm_lbfgs  warm start trained by the L-BFGS stages of TRAIN only (no Adam stage), same
              callback; motivated by the observation that the warm start with Adam is never
              accepted during its Adam stage.

Note: HybridPINN.state_dict() also holds the buffers t_data, y_data (the dataset).  Loading
the full state_dict of the base model would silently replace the new data by the base data
(same shape, K = 40); the warm start therefore copies the parameters only.

Outputs: results/transfer.json.  Figure: make_figures.py.
Run:  KMP_DUPLICATE_LIB_OK=TRUE python3 exp_transfer.py               (everything)
      KMP_DUPLICATE_LIB_OK=TRUE python3 exp_transfer.py --extras-only  (the warm_lbfgs runs only)
      KMP_DUPLICATE_LIB_OK=TRUE python3 exp_transfer.py --report       (summaries from the stored runs)
"""
import argparse
import json
import os
import sys
import time
from multiprocessing import Pool

CODE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, CODE)

import numpy as np  # noqa: E402
import torch  # noqa: E402

import config as cfg  # noqa: E402
from hpinn import (HybridPINN, accept, ball_data, ball_errors, environment, save_json,  # noqa: E402
                   segment_init, train)

NAME = "transfer"
J = 3
GUARDS = (0,) * J
BASE_DATA_SEED = 0
NET_SEED = 3000                       # base model and every cold start
MU_NEW = (0.76, 0.78, 0.82, 0.84, 0.86, 0.88)
DATA_SEEDS = (1, 2, 3)
CB_EVERY = 25                         # acceptance test every 25 loss evaluations
N_FINE_CB = 1001                      # defect grid inside the callback
HIST_EVERY = 5                        # loss history resolution
COLD_TRAIN = dict(cfg.TRAIN)
WARM_TRAIN = dict(n_adam=3000, lr=1e-3, lr_final=1e-5, n_lbfgs=cfg.TRAIN["n_lbfgs"],
                  n_lbfgs_fixed=cfg.TRAIN["n_lbfgs_fixed"])
WARM_LBFGS_TRAIN = dict(n_adam=0, lr=1e-3, lr_final=1e-5, n_lbfgs=cfg.TRAIN["n_lbfgs"],
                        n_lbfgs_fixed=cfg.TRAIN["n_lbfgs_fixed"])      # supplementary (post hoc)
N_PROC = 2
NOISE_T = float(os.environ.get("TRANSFER_NOISE", "0.01"))   # noise of this study [m] (default 0.01);
                 # at config.NOISE = 0.05 m the base model (mu = 0.80) already
                 # passes the acceptance test on the data with mu_new = 0.78 and 0.82, so the number
                 # of loss evaluations until acceptance would not measure the cost of an identification
PARAM_KEYS = ("alpha", "mu_raw")      # + every key starting with "net.W." / "net.b."


def new_model(t, y, seed=NET_SEED):
    return HybridPINN(cfg.family(), GUARDS, t, y, width=cfg.WIDTH, depth=cfg.DEPTH, act=cfg.ACT,
                      n_colloc=cfg.N_COLLOC, weights=cfg.weights(NOISE_T), mu_init=cfg.MU_INIT,
                      seed=seed)


def parameters_only(model):
    return {k: v.detach().clone() for k, v in model.state_dict().items()
            if k in PARAM_KEYS or k.startswith("net.W.") or k.startswith("net.b.")}


class AcceptanceMonitor:
    """Callback of train(): acceptance test every CB_EVERY evaluations, stop when accepted."""

    def __init__(self):
        self.t_start = None
        self.cb_seconds = 0.0
        self.accepted = None
        self.log = dict(it=[], stage=[], delta=[], rms=[], seconds=[])

    def __call__(self, model, it, stage):
        tc = time.perf_counter()
        d = model.defect(n_fine=N_FINE_CB)
        ok = accept(d, cfg.DELTA_TOL, NOISE_T, cfg.KAPPA, cfg.RMS_FLOOR)
        elapsed = tc - self.t_start
        for k, v in (("it", it), ("stage", stage), ("delta", d["delta"]), ("rms", d["rms"]),
                     ("seconds", elapsed)):
            self.log[k].append(v)
        if ok and self.accepted is None:
            self.accepted = dict(it=int(it), stage=stage, seconds_wall=elapsed,
                                 seconds_net=elapsed - self.cb_seconds, defect=d)
        self.cb_seconds += time.perf_counter() - tc
        return ok


def run(job):
    mode, mu_new, data_seed, base = job
    torch.set_num_threads(1)
    ref = cfg.reference(mu_new)
    assert ref.J == J, (mu_new, ref.J)
    t, y = ball_data(ref, cfg.K, NOISE_T, seed=data_seed)
    model = new_model(t, y)
    if mode == "cold":
        model.set_jump_times(segment_init(t, y, J))
        kw = COLD_TRAIN
    else:
        missing, unexpected = model.load_state_dict(base, strict=False)
        assert not unexpected and set(missing) == {"xi0", "t_data", "y_data", "s_colloc", "net.out_scale"}
        assert np.allclose(model.t_data.numpy(), t)                   # the new data are in place
        kw = WARM_TRAIN if mode == "warm" else WARM_LBFGS_TRAIN
    mu0, tau0 = float(model.mu_value()[0]), model.tau_value().tolist()
    with torch.no_grad():
        L0, terms0 = model.loss()
    mon = AcceptanceMonitor()
    mon.t_start = time.perf_counter()
    hist = train(model, **kw, history_every=HIST_EVERY, callback=mon, callback_every=CB_EVERY)
    d = model.defect()
    ok_final = accept(d, cfg.DELTA_TOL, NOISE_T, cfg.KAPPA, cfg.RMS_FLOOR)
    err = ball_errors(model, ref)
    acc = mon.accepted
    rec = dict(mode=mode, mu_new=mu_new, data_seed=data_seed, true_tau=list(ref.taus),
               mu_init=mu0, tau_init=tau0, loss0=float(L0), terms0={k: float(v) for k, v in terms0.items()},
               accepted=acc is not None, evals_to_accept=None if acc is None else acc["it"],
               seconds_to_accept_wall=None if acc is None else acc["seconds_wall"],
               seconds_to_accept_net=None if acc is None else acc["seconds_net"],
               stage_at_accept=None if acc is None else acc["stage"],
               defect_at_accept=None if acc is None else acc["defect"],
               n_evals=hist["n_evals"], seconds=hist["seconds"], stopped=hist["stopped"],
               final_defect=d, final_rms_over_noise=d["rms"] / NOISE_T, final_accepted_4001=ok_final,
               mu=float(model.mu_value()[0]), mu_err=err["mu_err"], tau=model.tau_value().tolist(),
               tau_err=err["tau_err"], traj_err=err["traj_err"], rel_L2_q=err["rel_L2_q"],
               rel_L2_v=err["rel_L2_v"], final_loss=hist["total"][-1],
               history=dict(it=hist["it"], total=hist["total"], stage=hist["stage"]), monitor=mon.log)
    print(f"{mode:12s} mu_new {mu_new:.2f} data seed {data_seed}: "
          + (f"accepted after {acc['it']} evals ({acc['stage']}, {acc['seconds_wall']:.1f}s)"
             if acc else f"NOT accepted ({hist['n_evals']} evals)")
          + f"; delta {d['delta']:.2e} rms/noise {rec['final_rms_over_noise']:.2f} mu {rec['mu']:.4f} "
            f"tau_err {err['tau_err']:.1e}", flush=True)
    return rec


# ----------------------------------------------------------------------------- base model
def train_base():
    ref = cfg.reference()
    t, y = ball_data(ref, cfg.K, NOISE_T, seed=BASE_DATA_SEED)
    model = new_model(t, y)
    model.set_jump_times(segment_init(t, y, J))
    hist = train(model, **cfg.TRAIN, history_every=50)
    d = model.defect()
    err = ball_errors(model, ref)
    info = dict(data_seed=BASE_DATA_SEED, net_seed=NET_SEED, mu_star=cfg.MU_STAR, defect=d,
                rms_over_noise=d["rms"] / NOISE_T,
                accepted=accept(d, cfg.DELTA_TOL, NOISE_T, cfg.KAPPA, cfg.RMS_FLOOR),
                mu=float(model.mu_value()[0]), tau=model.tau_value().tolist(), errors=err,
                n_evals=hist["n_evals"], seconds=hist["seconds"])
    print(f"base model: delta {d['delta']:.2e} rms/noise {info['rms_over_noise']:.3f} mu {info['mu']:.5f} "
          f"tau {np.round(info['tau'], 5)} accepted {info['accepted']} [{hist['seconds']:.1f}s]", flush=True)
    return model, info


# ----------------------------------------------------------------------------- summary
def summarize(runs):
    out = dict(per_mu=[], overall={})
    ratios_e, ratios_s, ratios_sw = [], [], []
    for mu in MU_NEW:
        row = dict(mu_new=mu)
        for mode in ("warm", "cold"):
            rs = [r for r in runs if r["mode"] == mode and r["mu_new"] == mu]
            acc = [r for r in rs if r["accepted"]]
            ev = np.array([r["evals_to_accept"] for r in acc], dtype=float)
            sn = np.array([r["seconds_to_accept_net"] for r in acc], dtype=float)
            sw = np.array([r["seconds_to_accept_wall"] for r in acc], dtype=float)
            row[mode] = dict(n=len(rs), n_accepted=len(acc),
                             evals=dict(mean=float(ev.mean()), min=float(ev.min()), max=float(ev.max()),
                                        values=ev.tolist()) if len(acc) else None,
                             seconds_net=dict(mean=float(sn.mean()), min=float(sn.min()),
                                              max=float(sn.max())) if len(acc) else None,
                             seconds_wall=dict(mean=float(sw.mean())) if len(acc) else None,
                             mu_err_mean=float(np.mean([r["mu_err"] for r in rs])),
                             tau_err_mean=float(np.mean([r["tau_err"] for r in rs])),
                             mu_err_max=float(np.max([r["mu_err"] for r in rs])),
                             tau_err_max=float(np.max([r["tau_err"] for r in rs])))
        for s in DATA_SEEDS:
            w = next(r for r in runs if r["mode"] == "warm" and r["mu_new"] == mu and r["data_seed"] == s)
            c = next(r for r in runs if r["mode"] == "cold" and r["mu_new"] == mu and r["data_seed"] == s)
            if w["accepted"] and c["accepted"]:
                ratios_e.append(c["evals_to_accept"] / max(w["evals_to_accept"], 1))
                ratios_s.append(c["seconds_to_accept_net"] / w["seconds_to_accept_net"])
                ratios_sw.append(c["seconds_to_accept_wall"] / w["seconds_to_accept_wall"])
        out["per_mu"].append(row)
    acc_w = [r for r in runs if r["mode"] == "warm" and r["accepted"]]
    acc_c = [r for r in runs if r["mode"] == "cold" and r["accepted"]]
    o = out["overall"]
    o["n_warm_accepted"], o["n_cold_accepted"] = len(acc_w), len(acc_c)
    o["n_cases"] = len(MU_NEW) * len(DATA_SEEDS)
    o["n_pairs_both_accepted"] = len(ratios_e)
    if ratios_e:
        o["speedup_evals_mean_of_ratios"] = float(np.mean(ratios_e))
        o["speedup_evals_median"] = float(np.median(ratios_e))
        o["speedup_evals_min"], o["speedup_evals_max"] = float(np.min(ratios_e)), float(np.max(ratios_e))
        o["speedup_seconds_net_mean_of_ratios"] = float(np.mean(ratios_s))
        o["speedup_seconds_wall_mean_of_ratios"] = float(np.mean(ratios_sw))
    if acc_w and acc_c:
        mw = float(np.mean([r["evals_to_accept"] for r in acc_w]))
        mc = float(np.mean([r["evals_to_accept"] for r in acc_c]))
        o["evals_warm_mean"], o["evals_cold_mean"], o["speedup_evals_ratio_of_means"] = mw, mc, mc / mw
        sw = float(np.mean([r["seconds_to_accept_net"] for r in acc_w]))
        sc = float(np.mean([r["seconds_to_accept_net"] for r in acc_c]))
        o["seconds_net_warm_mean"], o["seconds_net_cold_mean"] = sw, sc
        o["speedup_seconds_net_ratio_of_means"] = sc / sw
    for mode in ("warm", "cold"):
        rs = [r for r in runs if r["mode"] == mode]
        o[f"{mode}_mu_err_mean"] = float(np.mean([r["mu_err"] for r in rs]))
        o[f"{mode}_mu_err_max"] = float(np.max([r["mu_err"] for r in rs]))
        o[f"{mode}_tau_err_mean"] = float(np.mean([r["tau_err"] for r in rs]))
        o[f"{mode}_tau_err_max"] = float(np.max([r["tau_err"] for r in rs]))
        o[f"{mode}_rel_mu_err_mean"] = float(np.mean([r["mu_err"] / r["mu_new"] for r in rs]))
        o[f"{mode}_stage_at_accept"] = {st: sum(r["stage_at_accept"] == st for r in rs)
                                        for st in ("adam", "lbfgs", "lbfgs_fixed_tau", None)}
    # what limits the prescribed warm start: the monitor at the end of its Adam stage
    w_end = []
    for r in runs:
        if r["mode"] != "warm":
            continue
        m = r["monitor"]
        i_ad = [i for i, st in enumerate(m["stage"]) if st == "adam"]
        i_last = i_ad[-1]
        w_end.append(dict(mu_new=r["mu_new"], data_seed=r["data_seed"], delta0=m["delta"][0],
                          rms0_over_noise=m["rms"][0] / NOISE_T,
                          delta_after_25=m["delta"][1] if len(m["delta"]) > 1 else None,
                          delta_end_adam=m["delta"][i_last], rms_end_adam_over_noise=m["rms"][i_last] / NOISE_T,
                          min_delta_adam_after_0=float(min((m["delta"][i] for i in i_ad[1:]), default=float("nan"))),
                          evals_in_lbfgs_to_accept=None if r["evals_to_accept"] is None
                          else r["evals_to_accept"] - WARM_TRAIN["n_adam"]))
    o["warm_adam_stage"] = w_end
    o["warm_lbfgs_evals_after_adam_mean"] = float(np.mean([w["evals_in_lbfgs_to_accept"] for w in w_end]))
    c_lb = [r["evals_to_accept"] - COLD_TRAIN["n_adam"] for r in acc_c]
    o["cold_lbfgs_evals_after_adam_mean"] = float(np.mean(c_lb))
    o["cold_lbfgs_evals_after_adam_min"], o["cold_lbfgs_evals_after_adam_max"] = float(min(c_lb)), float(max(c_lb))
    return out


def summarize_extras(runs, extra):
    """The warm start with L-BFGS only, against the cold start on the same data."""
    out = dict(warm_lbfgs=dict(per_mu=[]))
    wl = [r for r in extra if r["mode"] == "warm_lbfgs"]
    ratios, ratios_s = [], []
    for mu in MU_NEW:
        rs = [r for r in wl if r["mu_new"] == mu]
        acc = [r for r in rs if r["accepted"]]
        ev = np.array([r["evals_to_accept"] for r in acc], dtype=float)
        out["warm_lbfgs"]["per_mu"].append(dict(
            mu_new=mu, n=len(rs), n_accepted=len(acc),
            evals=dict(mean=float(ev.mean()), min=float(ev.min()), max=float(ev.max()), values=ev.tolist())
            if len(acc) else None,
            mu_err_mean=float(np.mean([r["mu_err"] for r in rs])),
            tau_err_mean=float(np.mean([r["tau_err"] for r in rs]))))
    for r in wl:
        c = next(x for x in runs if x["mode"] == "cold" and x["mu_new"] == r["mu_new"]
                 and x["data_seed"] == r["data_seed"])
        if r["accepted"] and c["accepted"]:
            ratios.append(c["evals_to_accept"] / max(r["evals_to_accept"], 1))
            ratios_s.append(c["seconds_to_accept_net"] / r["seconds_to_accept_net"])
    o = dict(n_accepted=sum(r["accepted"] for r in wl), n=len(wl))
    acc = [r for r in wl if r["accepted"]]
    if acc:
        o["evals_mean"] = float(np.mean([r["evals_to_accept"] for r in acc]))
        o["evals_min"] = float(np.min([r["evals_to_accept"] for r in acc]))
        o["evals_max"] = float(np.max([r["evals_to_accept"] for r in acc]))
        o["seconds_net_mean"] = float(np.mean([r["seconds_to_accept_net"] for r in acc]))
    if ratios:
        o["speedup_vs_cold_evals_mean_of_ratios"] = float(np.mean(ratios))
        o["speedup_vs_cold_evals_median"] = float(np.median(ratios))
        o["speedup_vs_cold_evals_min"], o["speedup_vs_cold_evals_max"] = float(min(ratios)), float(max(ratios))
        o["speedup_vs_cold_seconds_net_mean_of_ratios"] = float(np.mean(ratios_s))
        o["n_pairs"] = len(ratios)
        acc_c = [x for x in runs if x["mode"] == "cold" and x["accepted"]]
        o["speedup_vs_cold_evals_ratio_of_means"] = float(np.mean([x["evals_to_accept"] for x in acc_c])
                                                          / o["evals_mean"])
    o["mu_err_mean"] = float(np.mean([r["mu_err"] for r in wl]))
    o["mu_err_max"] = float(np.max([r["mu_err"] for r in wl]))
    o["tau_err_mean"] = float(np.mean([r["tau_err"] for r in wl]))
    o["tau_err_max"] = float(np.max([r["tau_err"] for r in wl]))
    o["stage_at_accept"] = {st: sum(r["stage_at_accept"] == st for r in wl)
                            for st in ("lbfgs", "lbfgs_fixed_tau", None)}
    out["warm_lbfgs"]["overall"] = o
    return out


def run_extras(base, runs):
    jobs = [("warm_lbfgs", mu, s, base) for mu in MU_NEW for s in DATA_SEEDS]
    with Pool(N_PROC) as pool:
        extra = list(pool.imap_unordered(run, jobs, chunksize=1))
    extra.sort(key=lambda r: (r["mode"], r["mu_new"], r["data_seed"]))
    return extra


# ----------------------------------------------------------------------------- main
def settings():
    return dict(base=dict(data_seed=BASE_DATA_SEED, net_seed=NET_SEED, mu_star=cfg.MU_STAR, train=cfg.TRAIN,
                          mu_init=cfg.MU_INIT, tau_init="segment_init(t, y, 3)"),
                mu_new=list(MU_NEW), data_seeds=list(DATA_SEEDS), K=cfg.K, noise=NOISE_T, J=J,
                width=cfg.WIDTH, depth=cfg.DEPTH, act=cfg.ACT, n_colloc=cfg.N_COLLOC,
                weights=cfg.weights(NOISE_T), mu_box=cfg.MU_BOX, g=cfg.G, q0=cfg.Q0, v0=cfg.V0, T=cfg.T,
                cold=dict(train=COLD_TRAIN, net_seed=NET_SEED, mu_init=cfg.MU_INIT,
                          tau_init="segment_init(t, y, 3) on the new data"),
                warm=dict(train=WARM_TRAIN, init="base model parameters (net.W, net.b, alpha, mu_raw); "
                                                 "data buffers not copied"),
                warm_lbfgs=dict(train=WARM_LBFGS_TRAIN, init="as warm", note="no Adam stage"),
                callback_every=CB_EVERY, n_fine_callback=N_FINE_CB, history_every=HIST_EVERY,
                delta_tol=cfg.DELTA_TOL, kappa=cfg.KAPPA, rms_floor=cfg.RMS_FLOOR,
                evals="loss evaluations = Adam steps + L-BFGS function evaluations (incl. line search)",
                seconds_net="wall time to acceptance minus the time spent in the acceptance callbacks",
                n_processes=N_PROC)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--report", action="store_true", help="rebuild the summaries from the stored runs")
    ap.add_argument("--extras-only", action="store_true")
    ap.add_argument("--noise", type=float, default=None,
                    help="noise level of a separate run (default NOISE_T); results/transfer_<tag>.json")
    ap.add_argument("--tag", default="", help="suffix of the output files of a separate run")
    args = ap.parse_args()
    global NOISE_T
    separate = args.noise is not None
    if separate:                       # spawned pool workers re-import this module and read the variable
        os.environ["TRANSFER_NOISE"] = repr(args.noise)
        NOISE_T = args.noise
    tag = (args.tag or (f"noise{args.noise:g}" if separate else ""))
    tag = ("_" + tag) if tag else ""
    path = os.path.join(cfg.RESULTS, NAME + tag + ".json")
    if args.report:                            # no training: settings and summaries from the stored runs
        with open(path) as fh:
            res = json.load(fh)
        res["extra_runs"] = [r for r in res.get("extra_runs", []) if r["mode"] == "warm_lbfgs"]
        res["settings"] = settings()
        res["summary"] = summarize(res["runs"])
        res["summary_extra"] = summarize_extras(res["runs"], res["extra_runs"])
        save_json(res, path)
        print("summary:", {k: v for k, v in res["summary"]["overall"].items() if k != "warm_adam_stage"}, flush=True)
        print("summary extra:", res["summary_extra"]["warm_lbfgs"]["overall"], flush=True)
        return
    if args.extras_only:                       # the warm_lbfgs runs, merged into the existing results
        with open(path) as fh:
            res = json.load(fh)
        base = torch.load(os.path.join(cfg.RESULTS, f"transfer_base_params{tag}.pt"))
        t0 = time.perf_counter()
        extra = run_extras(base, res["runs"])
        res["settings"] = settings()
        res["summary"] = summarize(res["runs"])
        res["extra_runs"] = extra
        res["summary_extra"] = summarize_extras(res["runs"], extra)
        res["wall_seconds_extra"] = time.perf_counter() - t0
        save_json(res, path)
        print("summary extra:", res["summary_extra"]["warm_lbfgs"]["overall"], flush=True)
        print(f"extras done in {res['wall_seconds_extra']:.0f}s -> {path}", flush=True)
        return
    for mu in MU_NEW:
        assert cfg.reference(mu).J == J, mu
    t0 = time.perf_counter()
    base_model, base_info = train_base()
    base = parameters_only(base_model)
    torch.save(base, os.path.join(cfg.RESULTS, f"transfer_base_params{tag}.pt"))
    jobs = [(mode, mu, s, base if mode == "warm" else None)
            for mode in ("cold", "warm") for mu in MU_NEW for s in DATA_SEEDS]
    with Pool(N_PROC) as pool:
        runs = list(pool.imap_unordered(run, jobs, chunksize=1))
    runs.sort(key=lambda r: (r["mode"], r["mu_new"], r["data_seed"]))
    t1 = time.perf_counter()
    extra = run_extras(base, runs)
    res = dict(settings=settings(), environment=environment(), base=base_info,
               reference={str(mu): list(cfg.reference(mu).taus) for mu in MU_NEW},
               summary=summarize(runs), runs=runs, wall_seconds=t1 - t0,
               extra_runs=extra, summary_extra=summarize_extras(runs, extra),
               wall_seconds_extra=time.perf_counter() - t1)
    save_json(res, path)
    o = res["summary"]["overall"]
    print("summary:", {k: v for k, v in o.items() if k != "warm_adam_stage"}, flush=True)
    print("summary extra:", res["summary_extra"]["warm_lbfgs"]["overall"], flush=True)
    print(f"done in {res['wall_seconds']:.0f}s -> {path}", flush=True)


if __name__ == "__main__":
    main()
