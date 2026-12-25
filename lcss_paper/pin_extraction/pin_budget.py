"""pin_budget.py - does the outcome depend on the training budget? (revision, review check)

Every result of the paper uses one training budget per candidate (dapinn.train: Adam 2000 steps,
L-BFGS <= 1000 iterations on everything, L-BFGS <= 1000 iterations with the jump times fixed).
Here selected candidates are first trained exactly as in Algorithm 1 (reproducing the stored
loss), and then L-BFGS continues on the weights and theta, jump times fixed (as in the last
stage of dapinn.train), for N_EVAL more loss evaluations. The flow term is also re-evaluated on
finer grids of collocation points (576 and 2960 per piece) to expose aliasing: a network can
satisfy the flow at its collocation points and violate it between them.

Tasks (pin, noise seed 0):
  ht_J0_64       HT-PINN J = 0 (mode S only), 64 collocation points (paper; stored loss 18.594)
  ht_J0_256      HT-PINN J = 0, 256 collocation points (variant colloc256)
  ht_J6_64       best J = 6 candidate of the seed-0 re-run (skips one slip; stored loss 14.81)
  ht_J6_256      best J = 6 candidate of the colloc256 variant (stored loss 14.69)
  ht_J8_64       true sequence (J = 8), best start of the seed-0 re-run (stored loss 3.76)
  one_fixed_warm single network, true sequence, true jump times fixed, data-only warm start,
                 start 1 (pin_onenet.py diag fixed_warm; stored loss 123.9)

Usage (inside pin_extraction):  python3 pin_budget.py --workers 6 [--only ht_J0_64 ...] [--n-eval 10000]
Writes results/budget/<task>.json
"""
import argparse
import copy
import json
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
sys.path.insert(0, str(HERE))
import dapinn as dp  # noqa: E402
import dapinn_pin as pin  # noqa: E402
import pin_variants as pv  # noqa: E402
import pin_onenet as on  # noqa: E402

OUT = HERE / "results" / "budget"
VAR = HERE / "results" / "variants"
N_EVAL = 10000
CHECKPOINTS = (1000, 2000, 4000, 6000, 8000, 10000, 15000, 20000)


def best_entry(variant, J, guards=None):
    """The best stored start for J (optionally for a given guard sequence) of a pin_variants run."""
    rec = json.load(open(VAR / f"{variant}.json"))["record"]
    es = [e for e in rec if e["J"] == J and (guards is None or tuple(e["guards"]) == tuple(guards))]
    return min(es, key=lambda e: e["loss"])


def rebuild(task):
    """An HT-PINN task, trained exactly as in its original run; returns (model, stored loss, info)."""
    variant ={"ht_J0_64": "seed0", "ht_J0_256": "colloc256", "ht_J6_64": "seed0", "ht_J6_256": "colloc256",
               "ht_J8_64": "seed0"}[task]
    J = int(task.split("_J")[1].split("_")[0])
    e = best_entry(variant, J, pv.TRUE_GUARDS if J == 8 else None)
    cfg = pv.config(variant)
    model = pv.build(cfg, e["J"], e["c"], e["sigma0"], tuple(e["guards"]), e["restart"], e["tau_init"])
    loss, terms = dp.train(model, **pin.TRAIN)
    return model, e["loss"], dict(variant=variant, J=e["J"], c=e["c"], restart=e["restart"], guards=e["guards"],
                                  retrained_loss=loss, retrained_terms=terms)


def rebuild_one_fixed_warm():
    """pin_onenet.diag_task('fixed_warm', restart 1), keeping the model."""
    spec = on.DIAG["fixed_warm"]
    cfg = on.config(0)
    fam, (t, U, Ud, truth, c, ref) = pv.family()
    J = 8
    ci = next(k for k, (s0, g) in enumerate(fam.candidates(J)) if tuple(g) == pv.TRUE_GUARDS)
    model = on.build(cfg, J, ci, "S", pv.TRUE_GUARDS, 0, list(ref["jump_times"]))
    seed = cfg["seed"] + 1000 * J + 100 * ci + 1
    torch.manual_seed(seed)
    model.net = dp.IntervalNet(fam.n_state, fam.state_scale, on.WIDTH, on.DEPTH)
    model.alpha.requires_grad_(False)
    model.weights = (0.0, 0.0, 0.0)
    dp.train(model, **pin.TRAIN)
    model.weights = tuple(cfg["weights"])
    loss, terms = dp.train(model, **pin.TRAIN)
    stored = json.load(open(on.OUT / "diag_fixed_warm.json"))
    stored_loss = next(r["loss"] for r in stored["runs"] if r["restart"] == 1)
    return model, stored_loss, dict(variant="onenet diag fixed_warm", J=J, c=ci, restart=1,
                                    guards=list(pv.TRUE_GUARDS), retrained_loss=loss, retrained_terms=terms)


def flow_on(model, n):
    mm = copy.deepcopy(model)
    mm.s_colloc = ((torch.arange(n) + 0.5) / n).reshape(-1, 1).to(torch.float64)
    total, terms = mm.loss()
    return float(total.detach()), float(terms["flow"].detach())


def run(task_and_n):
    task, n_eval = task_and_n
    t0 = time.process_time()
    model, stored, info = rebuild_one_fixed_warm() if task == "one_fixed_warm" else rebuild(task)
    secs_train = time.process_time() - t0
    params = [p for name, p in model.named_parameters() if name != "alpha" and p.requires_grad]
    opt = torch.optim.LBFGS(params, lr=1.0, max_iter=10 ** 9, max_eval=10 ** 9, history_size=50,
                            tolerance_grad=1e-12, tolerance_change=1e-14, line_search_fn="strong_wolfe")
    count, trace = [0], []

    class Stop(Exception):
        pass

    def closure():
        if count[0] >= n_eval:
            raise Stop
        opt.zero_grad()
        total, terms = model.loss()
        total.backward()
        count[0] += 1
        if count[0] in CHECKPOINTS:
            trace.append(dict(evaluations=count[0], loss=float(total.detach()),
                              terms={k: float(v.detach()) for k, v in terms.items()}))
        return total

    t1 = time.process_time()
    converged = True
    try:
        opt.step(closure)
    except Stop:
        converged = False
    total, terms = model.loss()
    fam, (t, U, Ud, truth, c, ref) = pv.family()
    theta = model.theta_values()
    xi_hat, _ = model.trajectory(t)
    out = dict(task=task, n_colloc=int(model.s_colloc.shape[0]), stored_loss=stored, **info,
               reproduces_stored=bool(abs(info["retrained_loss"] - stored) <= 1e-9 * max(1.0, abs(stored))),
               extra_evaluations=count[0], stopped_by_tolerance=converged, loss_after=float(total.detach()),
               terms_after={k: float(v.detach()) for k, v in terms.items()}, theta_after=theta,
               theta_rel_err_pct_after={k: 100 * (theta[k] - ref[k]) / ref[k] for k in ("mu_s", "mu_k")},
               rel_l2_v_after=float(np.linalg.norm(xi_hat[:, 1] - truth["v"]) / np.linalg.norm(truth["v"])),
               trace=trace, cpu_seconds_train=secs_train, cpu_seconds_continue=time.process_time() - t1,
               environment=dp.environment())
    for n in (576, 2960):
        out[f"loss_after_on_{n}_per_piece"], out[f"flow_after_on_{n}_per_piece"] = flow_on(model, n)
    with open(OUT / f"{task}.json", "w") as f:
        json.dump(out, f, indent=1, default=float)
    return out


TASKS = ["one_fixed_warm", "ht_J6_256", "ht_J6_64", "ht_J8_64", "ht_J0_256", "ht_J0_64"]


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--workers", type=int, default=6)
    parser.add_argument("--only", nargs="*", default=None)
    parser.add_argument("--n-eval", type=int, default=N_EVAL)
    args = parser.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    tasks = args.only or TASKS
    t0 = time.perf_counter()
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        futs = [pool.submit(run, (tk, args.n_eval)) for tk in tasks]
        for fut in as_completed(futs):
            o = fut.result()
            print(f"[{o['task']}] stored {o['stored_loss']:.4g} (reproduced: {o['reproduces_stored']}), after "
                  f"{o['extra_evaluations']} more evaluations: {o['loss_after']:.4g} "
                  f"{ {k: round(v, 3) for k, v in o['terms_after'].items()} }; flow on 576/piece "
                  f"{o['flow_after_on_576_per_piece']:.4g}, on 2960/piece {o['flow_after_on_2960_per_piece']:.4g}; "
                  f"theta err % { {k: round(v, 2) for k, v in o['theta_rel_err_pct_after'].items()} } "
                  f"({o['cpu_seconds_continue']:.0f} s; {time.perf_counter() - t0:.0f} s elapsed)", flush=True)
    print(f"done in {time.perf_counter() - t0:.0f} s", flush=True)


if __name__ == "__main__":
    main()
