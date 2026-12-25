"""pin_variants.py - revision experiments on the MuJoCo pin extraction.

Runs Algorithm 1 of the paper (unchanged: dapinn.py + the StickSlip family of
dapinn_pin.py) under variations of the data and of the settings, and trains the
true structure under variations of the loss weights and of the jump-time
initialization. All runs share one process pool.

Variants of Algorithm 1 (J = 0..9, every admissible candidate, 3 starts):
  seed0             re-run of the paper setting (seed 0) in the current environment
  seed1, seed2      other noise realizations (nominal: seed 0, in the paper)
  noise50, noise100 noise std 50 / 100 um (nominal 25 um); data scale = 2 x std
  rate250, rate100  sampling at 250 / 100 Hz (nominal 1 kHz)
  colloc256         256 collocation points per piece (nominal 64)
True structure only (J = 8, S K S K S K S K R, 3 starts):
  lam0.1, lam10     lambda_1 = lambda_2 = lambda_3 = 0.1 / 10 (nominal 1)
  uniform           evenly spaced initial jump times instead of the segmentation
  nominal_diag      start 2 of the paper's chosen candidate (reproduces the paper),
                    for the constraint-violation diagnostics

Usage (inside pin_extraction):
  python3 pin_variants.py --workers 6            # everything
  python3 pin_variants.py --only seed1 lam10     # a subset
Writes results/variants/<name>.json, results/variants/log.jsonl
"""
import argparse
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

OUT = HERE / "results" / "variants"
TRUE_GUARDS = ("breakaway", "arrest", "breakaway", "arrest", "breakaway", "arrest", "breakaway", "exit")

NOMINAL = dict(seed=0, noise=2.5e-5, subsample=4, n_colloc=64, weights=(1.0, 1.0, 1.0),
               init="segment", J_list=list(range(10)), restarts=[0, 1, 2], only_guards=None)
VARIANTS = {
    "seed0": dict(seed=0),          # re-run of the paper's setting in the current environment
    "seed1": dict(seed=1),
    "seed2": dict(seed=2),
    "noise50": dict(noise=5e-5),
    "noise100": dict(noise=1e-4),
    "rate250": dict(subsample=16),
    "rate100": dict(subsample=40),
    "colloc256": dict(n_colloc=256),
    "lam0.1": dict(weights=(0.1, 0.1, 0.1), J_list=[8], only_guards=TRUE_GUARDS),
    "lam10": dict(weights=(10.0, 10.0, 10.0), J_list=[8], only_guards=TRUE_GUARDS),
    "uniform": dict(init="uniform", J_list=[8], only_guards=TRUE_GUARDS),
    "nominal_diag": dict(J_list=[8], only_guards=TRUE_GUARDS, restarts=[2]),
    # one more stick-slip pair than the truth, still ending in release (J = 10 > J_max = 9 of the paper)
    "J10": dict(J_list=[10], only_guards=("breakaway", "arrest") * 4 + ("breakaway", "exit")),
}


def config(name):
    cfg = dict(NOMINAL)
    cfg.update(VARIANTS[name])
    cfg["y_scale"] = [2.0 * cfg["noise"]]          # as in the paper: data scale = 2 x noise std
    return cfg


# ---------------------------------------------------------------------------
# Data and family (cached per process)
# ---------------------------------------------------------------------------
_CACHE = {}


def family():
    if "fam" not in _CACHE:
        _CACHE["fam"] = pin.make_family()
        _CACHE["window"] = pin.window()
    return _CACHE["fam"], _CACHE["window"]


def data(cfg):
    key = (cfg["seed"], cfg["noise"], cfg["subsample"])
    if key not in _CACHE:
        _, (t, U, Ud, truth, c, ref) = family()
        rng = np.random.default_rng(cfg["seed"])
        tk = t[::cfg["subsample"]]
        yk = (truth["delta"][::cfg["subsample"]] + rng.normal(0, cfg["noise"], len(tk))).reshape(-1, 1)
        _CACHE[key] = (tk, yk)
    return _CACHE[key]


def init_times(cfg, tk, yk, J, cost=None):
    if J == 0:
        return np.zeros(0)
    if cfg["init"] == "uniform":
        return pin.CFG["T"] * np.arange(1, J + 1) / (J + 1)
    if cost is None:
        cost = pin.segment_costs(tk, yk, cfg["y_scale"], min_points=pin.CFG["min_points"])
    return pin.segment_from_costs(tk, cost, J)


def build(cfg, J, c, sigma0, guards, r, tau_init):
    fam, _ = family()
    tk, yk = data(cfg)
    seed = cfg["seed"] + 1000 * J + 100 * c + r
    model = dp.DAPINN(fam, sigma0, guards, tk, yk, cfg["y_scale"], n_colloc=cfg["n_colloc"],
                      seed=seed, weights=tuple(cfg["weights"]))
    rng = np.random.default_rng(seed)
    tau = np.asarray(tau_init, dtype=float) + (pin.CFG["jitter"] * fam.T * rng.standard_normal(J) if r else 0.0)
    dp.set_jump_times(model, tau)
    return model


def train_task(task):
    name, J, c, sigma0, guards, r, tau_init = task
    cfg = config(name)
    t0 = time.perf_counter()
    model = build(cfg, J, c, sigma0, tuple(guards), r, tau_init)
    loss, terms = dp.train(model, **pin.TRAIN)
    entry = dict(variant=name, J=J, c=c, sigma0=sigma0, guards=list(guards), restart=r, loss=loss, terms=terms,
                 theta=model.theta_values(), jump_times=model.jump_times().detach().numpy()[1:J + 1].tolist(),
                 tau_init=list(tau_init), seconds=time.perf_counter() - t0)
    state = {k: v.detach().numpy().copy() for k, v in model.state_dict().items()}
    return entry, state


# ---------------------------------------------------------------------------
# Diagnostics of a trained model (physical units)
# ---------------------------------------------------------------------------
def diagnostics(model):
    fam, (t, U, Ud, truth, c, ref) = family()
    theta = model.theta()
    F_static, F_kinetic = fam.friction(theta)
    tau = model.jump_times().detach()
    out = dict(jumps=[], pieces=[])
    with torch.no_grad():
        for j in range(1, model.J + 1):
            guard = model.guard_seq[j - 1]
            xm = model.piece(j - 1, torch.ones(1, 1))
            xp = model.piece(j, torch.zeros(1, 1))
            tj = tau[j].reshape(1)
            net = float(fam.force(xm, tj) - fam.load)
            d = dict(j=j, guard=guard, tau=float(tj), reset_delta_m=float(xp[0, 0] - xm[0, 0]),
                     reset_v_mps=float(xp[0, 1] - xm[0, 1]))
            if guard == "breakaway":
                d["guard_N"] = float(F_static) - net                       # mu_s N - (F - mg), want 0
            elif guard == "arrest":
                d["v_minus_mps"] = float(xm[0, 1])                          # want <= 0
                d["net_minus_kinetic_N"] = net - float(F_kinetic)          # want <= 0
            else:
                d["exit_gap_m"] = float(fam.exit_at - (fam.U(tj) - xm[0, 0]))   # L - x, want 0
            out["jumps"].append(d)
        s = torch.linspace(0, 1, 2001).reshape(-1, 1)
        for j in range(model.J + 1):
            mode = model.modes[j]
            xi = model.piece(j, s)
            tt = tau[j] + s[:, 0] * (tau[j + 1] - tau[j])
            p = dict(j=j, mode=mode)
            for g in fam.guards.get(mode, []):
                val = fam.gamma(mode, g, xi, tt, theta)
                p[f"min_{g}"] = float(val.min())          # flow condition: want >= 0
            out["pieces"].append(p)
    # flow residual on the collocation points, relative to the rate scale
    rel = []
    for j in range(model.J + 1):
        xi, dxi = model.piece(j, model.s_colloc, derivative=True)
        delta_j = (tau[j + 1] - tau[j])
        tt = tau[j] + model.s_colloc[:, 0] * delta_j
        r = (dxi / delta_j - fam.f(model.modes[j], xi, tt, theta)).detach().numpy()
        rel.append(r / np.asarray(fam.rate_scale))
    rel = np.concatenate(rel)
    out["flow_rms_rel"] = np.sqrt((rel ** 2).mean(0)).tolist()
    xi_hat, _ = model.trajectory(t)
    out["rel_l2_delta"] = float(np.linalg.norm(xi_hat[:, 0] - truth["delta"]) / np.linalg.norm(truth["delta"]))
    out["rel_l2_v"] = float(np.linalg.norm(xi_hat[:, 1] - truth["v"]) / np.linalg.norm(truth["v"]))
    out["theta_inside_box"] = all(lo < float(theta[k]) < hi for k, (_, lo, hi) in fam.theta_spec.items())
    return out


def summarize(name, entries, states):
    cfg = config(name)
    fam, (t, U, Ud, truth, c, ref) = family()
    tk, yk = data(cfg)
    tau_ref = np.array(ref["jump_times"])
    best = {}
    for e, st in zip(entries, states):
        if e["J"] not in best or e["loss"] < best[e["J"]][0]["loss"]:
            best[e["J"]] = (e, st)
    Js = sorted(best)
    chosen = next((J for J in Js if best[J][0]["loss"] < pin.CFG["tol"]), None)
    rule = "first J below tol"
    if chosen is None:
        chosen, rule = min(Js, key=lambda J: best[J][0]["loss"]), "smallest loss (none below tol)"
    e, st = best[chosen]
    model = dp.DAPINN(fam, e["sigma0"], e["guards"], tk, yk, cfg["y_scale"], n_colloc=cfg["n_colloc"],
                      weights=tuple(cfg["weights"]))
    model.load_state_dict({k: torch.as_tensor(v) for k, v in st.items()})
    tau_hat = np.array(e["jump_times"])
    match = len(tau_hat) == len(tau_ref)
    diag = diagnostics(model)
    tau_init = np.array(e["tau_init"])
    out = dict(variant=name, config={k: v for k, v in cfg.items()}, K=len(tk), rule=rule, J=chosen,
               modes=list(model.modes), modes_correct=list(model.modes) == list(ref["itinerary"]),
               theta=e["theta"],
               theta_rel_err_pct={k: 100 * (e["theta"][k] - ref[k]) / ref[k] for k in ("mu_s", "mu_k")},
               jump_times=tau_hat.tolist(),
               jump_time_err_ms=(1e3 * np.abs(tau_hat - tau_ref)).tolist() if match else None,
               init_jump_time_err_ms=(1e3 * np.abs(tau_init - tau_ref)).tolist()
               if match and len(tau_init) == len(tau_ref) else None,
               loss=e["loss"], terms=e["terms"],
               loss_by_J={str(J): best[J][0]["loss"] for J in Js},
               best_candidate_by_J={str(J): best[J][0]["guards"] for J in Js},
               train_seconds_total=float(sum(x["seconds"] for x in entries)),
               n_trainings=len(entries), diagnostics=diag, record=entries)
    with open(OUT / f"{name}.json", "w") as f:
        json.dump(out, f, indent=1, default=float)
    errs = out["jump_time_err_ms"]
    print(f"[{name}] J={chosen} ({rule}) modes {''.join(model.modes)} correct={out['modes_correct']} "
          f"theta={ {k: round(v, 4) for k, v in e['theta'].items()} } "
          f"max event err={max(errs):.2f} ms" if errs else f"[{name}] J={chosen} ({rule}) {''.join(model.modes)}",
          flush=True)
    return out


# ---------------------------------------------------------------------------
def tasks_for(name):
    cfg = config(name)
    fam, _ = family()
    tk, yk = data(cfg)
    cost = None if cfg["init"] == "uniform" else pin.segment_costs(tk, yk, cfg["y_scale"],
                                                                   min_points=pin.CFG["min_points"])
    out = []
    for J in cfg["J_list"]:
        tau_init = init_times(cfg, tk, yk, J, cost).tolist()
        for c, (sigma0, guards) in enumerate(fam.candidates(J)):
            if cfg["only_guards"] is not None and tuple(guards) != tuple(cfg["only_guards"]):
                continue
            for r in cfg["restarts"]:
                out.append((name, J, c, sigma0, tuple(guards), r, tau_init))
    return out


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--workers", type=int, default=6)
    parser.add_argument("--only", nargs="*", default=None)
    args = parser.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    names = args.only or list(VARIANTS)
    tasks = [tk for n in names for tk in tasks_for(n)]
    # longest first: more collocation points and more jumps cost more
    tasks.sort(key=lambda x: -(config(x[0])["n_colloc"] * (x[1] + 1) + 600 * (x[1] + 1)))
    print(f"{len(tasks)} trainings for {names} on {args.workers} processes", flush=True)
    results = {n: ([], []) for n in names}
    left = {n: sum(1 for x in tasks if x[0] == n) for n in names}
    t0 = time.perf_counter()
    with ProcessPoolExecutor(max_workers=args.workers) as pool, open(OUT / "log.jsonl", "a") as log:
        futures = [pool.submit(train_task, task) for task in tasks]
        for k, fut in enumerate(as_completed(futures), 1):
            e, st = fut.result()
            log.write(json.dumps(e, default=float) + "\n")
            log.flush()
            results[e["variant"]][0].append(e)
            results[e["variant"]][1].append(st)
            left[e["variant"]] -= 1
            print(f"  {k}/{len(tasks)} [{e['variant']}] J={e['J']} c={e['c']} r={e['restart']} "
                  f"loss {e['loss']:.3e} ({e['seconds']:.0f} s; {time.perf_counter() - t0:.0f} s elapsed)",
                  flush=True)
            if left[e["variant"]] == 0:
                summarize(e["variant"], *results[e["variant"]])
    print(f"done in {time.perf_counter() - t0:.0f} s", flush=True)


if __name__ == "__main__":
    main()
