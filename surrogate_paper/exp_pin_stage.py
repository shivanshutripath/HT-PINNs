"""exp_pin_stage.py -- Appendix D: the length of the last training stage of the pin extraction.

The candidate of the correct jump structure of every noise realization, trained exactly as in
exp_pin.py (same network seed, same initial jump times, same first stage), but with N2 = 6000
L-BFGS iterations in the last stage instead of the 12000 of exp_pin.py.  With 6000 iterations
the stage stops while the defect still decreases, and one of the five candidates ends just
above the tolerance of the acceptance test.

Writes results/pin_stage/N<N2>.json (and its checkpoints in results/pin_stage/ckpt_N<N2>/).

    cd code && KMP_DUPLICATE_LIB_OK=TRUE python3 exp_pin_stage.py            # N2 = 6000, 5 processes, about 10 min
    KMP_DUPLICATE_LIB_OK=TRUE python3 exp_pin_stage.py 9000                  # another length
"""
import os

os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")

import sys
from concurrent.futures import ProcessPoolExecutor

import numpy as np

import config as cf
import exp_pin as ep
import hpinn as hp
import pin_model as pm

OUT = os.path.join(cf.RESULTS, "pin_stage")


def run(task):
    """exp_pin.train_candidate with another length of the last stage (set in the worker process)."""
    ep.N2 = int(task["N2"])
    ep.CKPT = os.path.join(OUT, f"ckpt_N{ep.N2}")
    return ep.train_candidate(task)


def tasks(n2):
    true_g = list(pm.TRUE_GUARDS)
    out = []
    for seed in ep.SEEDS:
        out += [dict(t, N2=n2) for t in ep.tasks_for(seed, len(true_g)) if t["guards"] == true_g]
    return out


if __name__ == "__main__":
    n2 = int(sys.argv[1]) if len(sys.argv) > 1 else 6000
    todo = tasks(n2)
    with ProcessPoolExecutor(max_workers=min(5, len(todo))) as pool:
        recs = list(pool.map(run, todo))
    recs.sort(key=lambda r: r["seed"])
    for r in recs:
        d = r["defect"]
        print(f"N2 = {n2}, noise realization {r['seed'] + 1}: delta {d['delta']:.4e} (after the first stage "
              f"{r['defect_stage1']['delta']:.3e}), misfit/noise {r['rms_over_noise']:.3f}, mu ({r['mu'][0]:.5f}, "
              f"{r['mu'][1]:.5f}) {'ACCEPT' if r['accepted'] else 'reject'} [{r['seconds']:.0f} s]", flush=True)
    delta = np.array([r["defect"]["delta"] for r in recs])
    res = dict(N2=n2, N2_paper=12000, delta_tol=cf.DELTA_TOL, kappa=cf.KAPPA, environment=hp.environment(),
               description="The correct jump structure of every noise realization, trained as in exp_pin.py "
                           "with N2 iterations in the last stage.",
               n_accepted=int(sum(r["accepted"] for r in recs)), n=len(recs),
               delta=delta.tolist(), delta_min=float(delta.min()), delta_max=float(delta.max()), records=recs)
    os.makedirs(OUT, exist_ok=True)
    hp.save_json(res, os.path.join(OUT, f"N{n2}.json"))
    print(f"accepted {res['n_accepted']} of {res['n']}; delta {delta.min():.3e} to {delta.max():.3e}", flush=True)
