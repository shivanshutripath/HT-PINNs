"""exp_transfer_iters.py -- iterations of the transfer-learning runs (Section 5.1.3, Figure 6).

The study exp_transfer.py counts *loss evaluations*: Adam steps plus every function evaluation
of L-BFGS, including those of its strong-Wolfe line search.  Figure 6 and Section 5.1.3 report
*iterations*: Adam steps plus L-BFGS iterations.  The number of L-BFGS iterations was not
stored, so this script reruns the runs at the noise level 1 cm with the same code, seeds and
base model and reads the iteration counter of torch.optim.LBFGS (state["n_iter"]) at every loss
evaluation.  Nothing in the computation is changed: the counter is only read.

Every rerun is checked against results/transfer.json (loss evaluations until acceptance,
accepted or not, identified mu); the iteration counts are used only if all runs agree.

Output: results/transfer_iters.json (per run: evaluations and iterations until acceptance, and
the map from the loss evaluation to the iteration for the loss history of Figure 6(a)).
Run:    KMP_DUPLICATE_LIB_OK=TRUE python3 exp_transfer_iters.py [--workers 5]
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
import exp_transfer as et  # noqa: E402
import hpinn as hp  # noqa: E402
from hpinn import save_json  # noqa: E402

MODES = ("cold", "warm_lbfgs", "warm")

# ----------------------------------------------------------------------------- iteration counter
# TRACK holds, for the training in progress in this process: the number of Adam steps, the
# iterations of the finished L-BFGS stages, the L-BFGS optimizer in use, and the iteration count
# at every loss evaluation (index = number of loss evaluations before it).
TRACK = dict(active=False, evals=0, adam=None, done=0, cur=None, map=[])
_LBFGS = torch.optim.LBFGS


def _lbfgs_iter(opt):
    if opt is None or not opt._params:
        return 0
    return int(opt.state[opt._params[0]].get("n_iter", 0))


class TrackedLBFGS(_LBFGS):
    """torch.optim.LBFGS that registers itself, so that its iteration counter can be read."""

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        if TRACK["active"]:
            if TRACK["cur"] is None:                   # first L-BFGS stage: all evaluations so far were Adam steps
                TRACK["adam"] = TRACK["evals"]
            else:                                      # a later stage: the previous stage is finished
                TRACK["done"] += _lbfgs_iter(TRACK["cur"])
            TRACK["cur"] = self


torch.optim.LBFGS = TrackedLBFGS                        # hpinn.train looks it up at call time


def iterations_now():
    """Iterations so far: Adam steps, plus the L-BFGS iterations of the finished stages and of the
    stage in progress (inside a line search, the iteration whose trial point is evaluated)."""
    if TRACK["cur"] is None:
        return TRACK["evals"]                          # Adam stage (or before any step)
    return TRACK["adam"] + TRACK["done"] + _lbfgs_iter(TRACK["cur"])


_loss = hp.HybridPINN.loss


def _tracked_loss(self, *args, **kwargs):
    if TRACK["active"]:
        TRACK["map"].append(iterations_now())
        TRACK["evals"] += 1
    return _loss(self, *args, **kwargs)


hp.HybridPINN.loss = _tracked_loss

_train = et.train


def _tracked_train(model, **kw):
    TRACK.update(active=True, evals=0, adam=None, done=0, cur=None, map=[])
    try:
        hist = _train(model, **kw)
    finally:
        TRACK["active"] = False
    hist["iters_total"] = iterations_now()
    return hist


et.train = _tracked_train                              # exp_transfer.run calls train() from its namespace

_call = et.AcceptanceMonitor.__call__


def _tracked_call(self, model, it, stage):
    self.log.setdefault("iters", []).append(iterations_now())
    return _call(self, model, it, stage)


et.AcceptanceMonitor.__call__ = _tracked_call


# ----------------------------------------------------------------------------- one run
def run(job):
    rec = et.run(job)
    m = rec["monitor"]
    it_acc = rec["evals_to_accept"]
    rec["iters_to_accept"] = None
    if it_acc is not None:
        i = m["it"].index(it_acc)
        rec["iters_to_accept"] = int(m["iters"][i])
    # iteration at every recorded point of the loss history (the last point is after training)
    imap = list(TRACK["map"])
    rec["iters_map"] = imap
    rec["history"]["iters"] = [int(imap[e]) if e < len(imap) else int(TRACK_final(imap)) for e in rec["history"]["it"]]
    return rec


def TRACK_final(imap):
    return imap[-1] if imap else 0


# ----------------------------------------------------------------------------- check and summary
def check(runs, stored):
    """Compare every rerun with the stored run of results/transfer.json."""
    rows, ok = [], True
    for r in runs:
        s = next(x for x in stored if x["mode"] == r["mode"] and x["mu_new"] == r["mu_new"]
                 and x["data_seed"] == r["data_seed"])
        same = (r["accepted"] == s["accepted"] and r["evals_to_accept"] == s["evals_to_accept"]
                and abs(r["mu"] - s["mu"]) < 1e-9 and r["n_evals"] == s["n_evals"])
        ok &= same
        rows.append(dict(mode=r["mode"], mu_new=r["mu_new"], data_seed=r["data_seed"], same=same,
                         evals=r["evals_to_accept"], evals_stored=s["evals_to_accept"],
                         mu=r["mu"], mu_stored=s["mu"], n_evals=r["n_evals"], n_evals_stored=s["n_evals"]))
    return ok, rows


def summarize(runs):
    out = dict(per_mu=[], overall={})
    for mu in et.MU_NEW:
        row = dict(mu_new=mu)
        for mode in MODES:
            acc = [r for r in runs if r["mode"] == mode and r["mu_new"] == mu and r["accepted"]]
            it = [r["iters_to_accept"] for r in acc]
            ev = [r["evals_to_accept"] for r in acc]
            row[mode] = dict(n_accepted=len(acc), iters=it, evals=ev,
                             iters_mean=float(np.mean(it)) if it else None,
                             evals_mean=float(np.mean(ev)) if ev else None)
        out["per_mu"].append(row)
    o = out["overall"]
    for mode in MODES:
        acc = [r for r in runs if r["mode"] == mode and r["accepted"]]
        it = np.array([r["iters_to_accept"] for r in acc], float)
        ev = np.array([r["evals_to_accept"] for r in acc], float)
        lb_it = it - (et.COLD_TRAIN["n_adam"] if mode == "cold" else et.WARM_TRAIN["n_adam"] if mode == "warm" else 0)
        lb_ev = ev - (et.COLD_TRAIN["n_adam"] if mode == "cold" else et.WARM_TRAIN["n_adam"] if mode == "warm" else 0)
        o[mode] = dict(n_accepted=len(acc), iters_mean=float(it.mean()), evals_mean=float(ev.mean()),
                       iters_min=float(it.min()), iters_max=float(it.max()),
                       lbfgs_evals_per_iter=float(lb_ev.sum() / max(lb_it.sum(), 1)))
    o["ratio_iters_cold_over_transfer"] = o["cold"]["iters_mean"] / o["warm_lbfgs"]["iters_mean"]
    o["ratio_evals_cold_over_transfer"] = o["cold"]["evals_mean"] / o["warm_lbfgs"]["evals_mean"]
    o["ratio_iters_cold_over_warm_adam"] = o["cold"]["iters_mean"] / o["warm"]["iters_mean"]
    pairs = []
    for r in runs:
        if r["mode"] != "warm_lbfgs" or not r["accepted"]:
            continue
        c = next(x for x in runs if x["mode"] == "cold" and x["mu_new"] == r["mu_new"] and x["data_seed"] == r["data_seed"])
        if c["accepted"]:
            pairs.append(c["iters_to_accept"] / r["iters_to_accept"])
    o["ratio_iters_per_pair"] = dict(mean=float(np.mean(pairs)), median=float(np.median(pairs)),
                                     min=float(np.min(pairs)), max=float(np.max(pairs)), n=len(pairs))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=5)
    args = ap.parse_args()
    assert abs(et.NOISE_T - 0.01) < 1e-12, et.NOISE_T
    with open(os.path.join(cfg.RESULTS, "transfer.json")) as fh:
        stored_res = json.load(fh)
    stored = stored_res["runs"] + stored_res["extra_runs"]
    base = torch.load(os.path.join(cfg.RESULTS, "transfer_base_params.pt"))
    jobs = [(mode, mu, s, None if mode == "cold" else base)
            for mode in MODES for mu in et.MU_NEW for s in et.DATA_SEEDS]
    t0 = time.perf_counter()
    with Pool(args.workers) as pool:
        runs = list(pool.imap_unordered(run, jobs, chunksize=1))
    runs.sort(key=lambda r: (MODES.index(r["mode"]), r["mu_new"], r["data_seed"]))
    ok, rows = check(runs, stored)
    res = dict(description=__doc__.strip().splitlines()[0],
               definition="iterations = Adam steps + L-BFGS iterations (torch.optim.LBFGS state['n_iter']); "
                          "loss evaluations = Adam steps + L-BFGS function evaluations, incl. the line search",
               reproduces_transfer_json=ok, check=rows, summary=summarize(runs),
               runs=[{k: r[k] for k in ("mode", "mu_new", "data_seed", "accepted", "evals_to_accept",
                                         "iters_to_accept", "n_evals", "mu", "mu_err", "tau_err", "history",
                                         "stage_at_accept")} | {"iters_total": int(r["iters_map"][-1]) if r["iters_map"] else 0}
                     for r in runs],
               wall_seconds=time.perf_counter() - t0)
    save_json(res, os.path.join(cfg.RESULTS, "transfer_iters.json"))
    o = res["summary"]["overall"]
    print("reproduces transfer.json:", ok)
    for r in rows:
        if not r["same"]:
            print("  MISMATCH", r)
    print({m: o[m] for m in MODES})
    print("ratio iterations cold/transfer:", o["ratio_iters_cold_over_transfer"],
          "| evaluations:", o["ratio_evals_cold_over_transfer"], "| per pair:", o["ratio_iters_per_pair"])
    print(f"done in {res['wall_seconds']:.0f}s")


if __name__ == "__main__":
    main()
