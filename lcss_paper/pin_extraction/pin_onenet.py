"""pin_onenet.py - Algorithm 1 with ONE network instead of one network per piece (revision, R5).

Reviewer 5 asked for a single-network baseline for the pin that permits mode
switching and uses a collocation budget comparable to the HT-PINN. This script
runs Algorithm 1 of the paper exactly as pin_variants.py does (dapinn.py and the
StickSlip family of dapinn_pin.py, unchanged: same data, candidates, seeds,
jump-time initialization and jitter, loss, scales, weights, 64 collocation points
per piece fixed in the rescaled time s, training, tolerance), with ONE change:
the J+1 per-piece networks N_{w_j}(s) are replaced by one network of the time,

    xi_hat_j(t) = N_w(t / T),   t in [tau_j, tau_{j+1}],   j = 0..J,

N_w = dp.IntervalNet(2, state_scale, width=100, depth=2): 10,502 weights, about
the 9 x 1,186 = 10,674 weights of the HT-PINN at J = 8 (the J = 0 candidate of
the HT-PINN, the single network of the submitted paper, has 1,186). The modes,
guards and jump times still switch the flow, the guard terms and the collocation
points piece by piece, so the one smooth network must bend sharply at every mode
switch. The resets of the pin are the identity, which one continuous network
meets exactly (L_reset = 0); h does not depend on the mode, so L_data does not
depend on the assignment of the samples to the pieces.

Implementation: class OneNet(dp.DAPINN) only deletes the per-piece networks,
adds the one network, and overrides DAPINN.piece (how xi_hat_j and d xi_hat_j / ds
are evaluated); loss_terms, loss, trajectory, dp.train and the bookkeeping of
Algorithm 1 are inherited unchanged. The derivative d xi / ds = N_w'(t/T) Delta_j / T
comes from autograd through t = tau_j + s Delta_j, so xi_dot = (d xi / ds) / Delta_j
in loss_terms is N_w'(t/T) / T, the time derivative of the one network.

Usage (inside pin_extraction):
  python3 pin_onenet.py check                    # unit checks (weights, derivative, reset)
  python3 pin_onenet.py run --seeds 0 --workers 7 # Algorithm 1, noise seed 0 (the paper's data)
  python3 pin_onenet.py run --seeds 1 2           # other noise realizations
  python3 pin_onenet.py summary --seeds 0         # (re)write the summaries from the saved runs
  python3 pin_onenet.py run --quick --seeds 0 --out /tmp/x   # smoke test
Writes results/onenet/seed<k>.json (summary of Algorithm 1),
results/onenet/log_seed<k>.jsonl (every training), results/onenet/models/*.pt (states).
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
import dapinn as dp  # noqa: E402  (the paper's HT-PINN code, unchanged)
import dapinn_pin as pin  # noqa: E402  (the pin family and data, unchanged)
import pin_variants as pv  # noqa: E402  (data, initialization and diagnostics of the revision runs)

OUT = HERE / "results" / "onenet"
WIDTH, DEPTH = 100, 2
TRUE_GUARDS = pv.TRUE_GUARDS
QUICK = dict(n_adam=20, lr=5e-3, n_lbfgs=10)


class OneNet(dp.DAPINN):
    """The HT-PINN of dapinn.DAPINN with one network N_w(t/T) for all pieces."""

    def __init__(self, family, sigma0, guard_seq, t_data, y_data, y_scale, n_colloc=64,
                 width=WIDTH, depth=DEPTH, weights=(1.0, 1.0, 1.0), seed=0):
        super().__init__(family, sigma0, guard_seq, t_data, y_data, y_scale, n_colloc=n_colloc,
                         weights=weights, seed=seed)
        del self.nets                                   # the J+1 per-piece networks ...
        torch.manual_seed(seed)
        self.net = dp.IntervalNet(family.n_state, family.state_scale, width, depth)   # ... become one

    def piece(self, j, s, derivative=False):
        """xi_hat_j at the rescaled times s of piece j, i.e. N_w(t / T) with
        t = tau_j + s Delta_j; optionally also d xi / ds (autograd through t)."""
        if derivative:
            s = s.clone().requires_grad_(True)
        tau, delta = self.jump_times(), self.deltas()
        xi = self.net((tau[j] + s * delta[j]) / self.T)
        if not derivative:
            return xi
        dxi = torch.stack([torch.autograd.grad(xi[:, k].sum(), s, create_graph=True)[0][:, 0]
                           for k in range(xi.shape[1])], 1)
        return xi, dxi


def n_weights(module):
    return int(sum(p.numel() for name, p in module.named_parameters() if name not in ("alpha", "theta_raw")))


# ---------------------------------------------------------------------------
# One training of Algorithm 1 (as pin_variants.build / train_task)
# ---------------------------------------------------------------------------
def config(seed):
    cfg = pv.config("seed0")
    cfg["seed"] = int(seed)
    return cfg


def build(cfg, J, c, sigma0, guards, r, tau_init):
    fam, _ = pv.family()
    tk, yk = pv.data(cfg)
    seed = cfg["seed"] + 1000 * J + 100 * c + r               # the seeds of Algorithm 1
    model = OneNet(fam, sigma0, guards, tk, yk, cfg["y_scale"], n_colloc=cfg["n_colloc"],
                   seed=seed, weights=tuple(cfg["weights"]))
    rng = np.random.default_rng(seed)
    tau = np.asarray(tau_init, dtype=float) + (pin.CFG["jitter"] * fam.T * rng.standard_normal(J) if r else 0.0)
    dp.set_jump_times(model, tau)
    return model


def train_task(task):
    noise_seed, J, c, sigma0, guards, r, tau_init, quick, out_dir = task
    cfg = config(noise_seed)
    t0 = time.perf_counter()
    model = build(cfg, J, c, sigma0, tuple(guards), r, tau_init)
    loss, terms = dp.train(model, **(QUICK if quick else pin.TRAIN))
    entry = dict(variant=f"onenet_seed{noise_seed}", noise_seed=noise_seed, J=J, c=c, sigma0=sigma0,
                 guards=list(guards), restart=r, loss=loss, terms=terms, theta=model.theta_values(),
                 jump_times=model.jump_times().detach().numpy()[1:J + 1].tolist(), tau_init=list(tau_init),
                 seconds=time.perf_counter() - t0, n_weights=n_weights(model), quick=quick)
    models = Path(out_dir) / "models"
    models.mkdir(parents=True, exist_ok=True)
    torch.save(model.state_dict(), models / f"seed{noise_seed}_J{J}_c{c}_r{r}.pt")
    return entry


def tasks_for(noise_seed, quick, out_dir):
    cfg = config(noise_seed)
    fam, _ = pv.family()
    tk, yk = pv.data(cfg)
    cost = pin.segment_costs(tk, yk, cfg["y_scale"], min_points=pin.CFG["min_points"])
    out = []
    for J in cfg["J_list"]:
        tau_init = pv.init_times(cfg, tk, yk, J, cost).tolist()
        for c, (sigma0, guards) in enumerate(fam.candidates(J)):
            for r in cfg["restarts"]:
                out.append((noise_seed, J, c, sigma0, tuple(guards), r, tau_init, quick, str(out_dir)))
    return out


# ---------------------------------------------------------------------------
# Summary of one run of Algorithm 1
# ---------------------------------------------------------------------------
def load_model(cfg, e, out_dir):
    fam, _ = pv.family()
    tk, yk = pv.data(cfg)
    model = OneNet(fam, e["sigma0"], e["guards"], tk, yk, cfg["y_scale"], n_colloc=cfg["n_colloc"],
                   weights=tuple(cfg["weights"]))
    state = torch.load(Path(out_dir) / "models" / f"seed{e['noise_seed']}_J{e['J']}_c{e['c']}_r{e['restart']}.pt")
    model.load_state_dict(state)
    return model


def describe(cfg, e, out_dir):
    """Errors and constraint diagnostics of one trained candidate."""
    return describe_model(load_model(cfg, e, out_dir), e)


def describe_model(model, e):
    fam, (t, U, Ud, truth, c, ref) = pv.family()
    total, terms = model.loss()                    # re-evaluated: must equal the stored loss
    tau_ref = np.array(ref["jump_times"])
    tau_hat = np.array(e["jump_times"])
    match = len(tau_hat) == len(tau_ref)
    xi_hat, piece = model.trajectory(t)
    v_true = truth["v"]
    return dict(J=e["J"], c=e["c"], restart=e["restart"], guards=e["guards"], modes=list(model.modes),
                modes_correct=list(model.modes) == list(ref["itinerary"]),
                loss=e["loss"], loss_reevaluated=float(total.detach()), terms=e["terms"], theta=e["theta"],
                theta_rel_err_pct={k: 100 * (e["theta"][k] - ref[k]) / ref[k] for k in ("mu_s", "mu_k")},
                jump_times=tau_hat.tolist(),
                jump_time_err_ms=(1e3 * np.abs(tau_hat - tau_ref)).tolist() if match else None,
                rel_l2_delta=float(np.linalg.norm(xi_hat[:, 0] - truth["delta"]) / np.linalg.norm(truth["delta"])),
                rel_l2_v=float(np.linalg.norm(xi_hat[:, 1] - v_true) / np.linalg.norm(v_true)),
                diagnostics=pv.diagnostics(model), seconds=e["seconds"], n_weights=e["n_weights"])


def summarize(noise_seed, entries, out_dir, wall_seconds=None):
    cfg = config(noise_seed)
    fam, (t, U, Ud, truth, c, ref) = pv.family()
    tk, yk = pv.data(cfg)
    best = {}
    for e in entries:
        if e["J"] not in best or e["loss"] < best[e["J"]]["loss"]:
            best[e["J"]] = e
    Js = sorted(best)
    chosen = next((J for J in Js if best[J]["loss"] < pin.CFG["tol"]), None)
    rule = "first J below tol"
    if chosen is None:
        chosen, rule = min(Js, key=lambda J: best[J]["loss"]), "smallest loss (none below tol)"
    true_seq = [e for e in entries if tuple(e["guards"]) == TRUE_GUARDS]
    true_best = min(true_seq, key=lambda e: e["loss"]) if true_seq else None
    out = dict(variant=f"onenet_seed{noise_seed}", architecture=dict(width=WIDTH, depth=DEPTH, input="t/T",
                                                                     n_weights=best[chosen]["n_weights"]),
               config=cfg, K=len(tk), rule=rule, J=chosen, chosen=describe(cfg, best[chosen], out_dir),
               true_sequence=describe(cfg, true_best, out_dir) if true_best else None,
               true_sequence_losses=sorted(e["loss"] for e in true_seq),
               loss_by_J={str(J): best[J]["loss"] for J in Js},
               best_candidate_by_J={str(J): best[J]["guards"] for J in Js},
               train_seconds_total=float(sum(e["seconds"] for e in entries)),
               wall_seconds=wall_seconds, n_trainings=len(entries),
               seconds_by_J={str(J): [e["seconds"] for e in entries if e["J"] == J] for J in Js},
               environment=dp.environment(), record=entries)
    with open(Path(out_dir) / f"seed{noise_seed}.json", "w") as f:
        json.dump(out, f, indent=1, default=float)
    ch = out["chosen"]
    print(f"[onenet seed {noise_seed}] J = {chosen} ({rule}), modes {''.join(ch['modes'])}, loss {ch['loss']:.4g}, "
          f"theta err % { {k: round(v, 2) for k, v in ch['theta_rel_err_pct'].items()} }, "
          f"v err {100 * ch['rel_l2_v']:.1f} %", flush=True)
    if true_best:
        ts = out["true_sequence"]
        print(f"[onenet seed {noise_seed}] true sequence: loss {ts['loss']:.4g}, theta err % "
              f"{ {k: round(v, 2) for k, v in ts['theta_rel_err_pct'].items()} }, max event err "
              f"{max(ts['jump_time_err_ms']):.2f} ms, v err {100 * ts['rel_l2_v']:.1f} %", flush=True)
    print("  loss by J:", {J: round(v, 3) for J, v in out["loss_by_J"].items()}, flush=True)
    return out


# ---------------------------------------------------------------------------
# Robustness checks on the true sequence (J = 8, S K S K S K S K R)
# ---------------------------------------------------------------------------
# Is the failure of the one network a matter of its training? Each check trains
# the true sequence from 3 starts (the seeds of Algorithm 1) in a setting more
# favorable to the one network:
#   fixed       jump times fixed at the true MuJoCo event times (alpha frozen)
#   warm        a data-only stage first (lambda = 0, Adam + L-BFGS as dp.train),
#               then the full loss (dp.train), jump times trained
#   fixed_warm  both
#   long        4x the iterations (Adam 8000, L-BFGS 4000 per stage)
#   ht_fixed    the HT-PINN with the jump times fixed at the true times (reference)
DIAG = {
    "fixed": dict(model="one", fix=True, warm=False, train=None),
    "warm": dict(model="one", fix=False, warm=True, train=None),
    "fixed_warm": dict(model="one", fix=True, warm=True, train=None),
    "long": dict(model="one", fix=False, warm=False, train=dict(n_adam=8000, lr=5e-3, n_lbfgs=4000)),
    "ht_fixed": dict(model="ht", fix=True, warm=False, train=None),
}


def diag_task(task):
    name, r, quick, out_dir = task
    spec = DIAG[name]
    cfg = config(0)
    fam, (t, U, Ud, truth, c, ref) = pv.family()
    tk, yk = pv.data(cfg)
    J = 8
    cand = fam.candidates(J)
    ci = next(k for k, (s0, g) in enumerate(cand) if tuple(g) == TRUE_GUARDS)
    tau_init = pv.init_times(cfg, tk, yk, J).tolist()
    t0 = time.perf_counter()
    if spec["fix"]:
        tau_init = list(ref["jump_times"])
    builder = build if spec["model"] == "one" else pv.build
    model = builder(cfg, J, ci, "S", TRUE_GUARDS, 0 if spec["fix"] else r, tau_init)
    if spec["fix"] and r:                        # other network seeds, same (true) jump times
        seed = cfg["seed"] + 1000 * J + 100 * ci + r
        torch.manual_seed(seed)
        if spec["model"] == "one":
            model.net = dp.IntervalNet(fam.n_state, fam.state_scale, WIDTH, DEPTH)
        else:
            model.nets = torch.nn.ModuleList([dp.IntervalNet(fam.n_state, fam.state_scale) for _ in range(J + 1)])
    if spec["fix"]:
        model.alpha.requires_grad_(False)
    train_cfg = QUICK if quick else (spec["train"] or pin.TRAIN)
    stage_a = None
    if spec["warm"]:
        model.weights = (0.0, 0.0, 0.0)          # data only
        loss_a, terms_a = dp.train(model, **train_cfg)
        stage_a = dict(loss=loss_a, terms=terms_a)
        model.weights = tuple(cfg["weights"])
    loss, terms = dp.train(model, **train_cfg)
    e = dict(variant=name, noise_seed=0, J=J, c=ci, sigma0="S", guards=list(TRUE_GUARDS), restart=r, loss=loss,
             terms=terms, theta=model.theta_values(), jump_times=model.jump_times().detach().numpy()[1:J + 1].tolist(),
             tau_init=list(tau_init), seconds=time.perf_counter() - t0, n_weights=n_weights(model), quick=quick,
             spec=spec, stage_a=stage_a)
    out = describe_model(model, e)
    out.update(variant=name, spec=spec, stage_a=stage_a, train=train_cfg)
    return out


def diag(names, workers, quick, out_dir):
    tasks = [(n, r, quick, str(out_dir)) for n in names for r in range(3)]
    tasks.sort(key=lambda x: -(4 if DIAG[x[0]]["train"] else 1) - (1 if DIAG[x[0]]["warm"] else 0))
    print(f"{len(tasks)} diagnostic trainings on {workers} processes", flush=True)
    res = {n: [] for n in names}
    t0 = time.perf_counter()
    with ProcessPoolExecutor(max_workers=workers) as pool:
        futures = [pool.submit(diag_task, task) for task in tasks]
        for fut in as_completed(futures):
            o = fut.result()
            res[o["variant"]].append(o)
            print(f"  [{o['variant']}] r={o['restart']}: loss {o['loss']:.4g} "
                  f"{ {k: round(v, 3) for k, v in o['terms'].items()} } theta err % "
                  f"{ {k: round(v, 2) for k, v in o['theta_rel_err_pct'].items()} } max event err "
                  f"{max(o['jump_time_err_ms']):.1f} ms, v err {100 * o['rel_l2_v']:.1f} % ({o['seconds']:.0f} s; "
                  f"{time.perf_counter() - t0:.0f} s elapsed)", flush=True)
    for n in names:
        rows = sorted(res[n], key=lambda o: o["restart"])
        best = min(rows, key=lambda o: o["loss"])
        summ = dict(variant=n, spec=DIAG[n], best_restart=best["restart"], best=best,
                    losses=[o["loss"] for o in rows], environment=dp.environment(), runs=rows)
        with open(Path(out_dir) / f"diag_{n}.json", "w") as f:
            json.dump(summ, f, indent=1, default=float)
        print(f"[{n}] best of 3: loss {best['loss']:.4g}, theta err % "
              f"{ {k: round(v, 2) for k, v in best['theta_rel_err_pct'].items()} }, "
              f"max event err {max(best['jump_time_err_ms']):.1f} ms, v err {100 * best['rel_l2_v']:.1f} %", flush=True)


# ---------------------------------------------------------------------------
# Unit checks
# ---------------------------------------------------------------------------
def check():
    cfg = config(0)
    fam, _ = pv.family()
    tk, yk = pv.data(cfg)
    cand = fam.candidates(8)
    c = next(k for k, (s0, g) in enumerate(cand) if tuple(g) == TRUE_GUARDS)
    tau0 = pv.init_times(cfg, tk, yk, 8).tolist()
    m = build(cfg, 8, c, "S", TRUE_GUARDS, 0, tau0)
    ht = pv.build(cfg, 8, c, "S", TRUE_GUARDS, 0, tau0)
    print("weights: one network", n_weights(m), "| HT-PINN J=8", n_weights(ht),
          "| HT-PINN J=0", n_weights(pv.build(cfg, 0, 0, "S", (), 0, [])))
    print("same jump times as the HT-PINN:", bool(torch.equal(m.jump_times(), ht.jump_times())),
          "| same theta:", m.theta_values() == ht.theta_values())
    print("modules:", [n for n, _ in m.named_children()], "| parameters:", [n for n, _ in m.named_parameters()][:3], "...")
    # derivative: d xi / ds / Delta_j against a central difference of N_w(t/T) in t
    tau, delta = m.jump_times().detach(), m.deltas().detach()
    j = 3
    xi, dxi = m.piece(j, m.s_colloc, derivative=True)
    xdot = (dxi / delta[j]).detach()
    tt = tau[j] + m.s_colloc[:, 0] * delta[j]
    h = 1e-6
    with torch.no_grad():
        fd = (m.net(((tt + h) / m.T).reshape(-1, 1)) - m.net(((tt - h) / m.T).reshape(-1, 1))) / (2 * h)
    print("max |xi_dot - finite difference| / max |xi_dot|:", float((xdot - fd).abs().max() / xdot.abs().max()))
    # the pieces meet: xi_j^- = xi_j^+ (identity resets are met exactly)
    total, terms = m.loss()
    print("loss terms at initialization:", {k: float(v) for k, v in terms.items()})
    # the data term does not depend on the assignment: compare with N_w(t_k / T)
    with torch.no_grad():
        direct = (((m.net(torch.as_tensor(tk / m.T).reshape(-1, 1))[:, :1] - torch.as_tensor(yk)) / 5e-5) ** 2).mean()
    print("L_data from loss_terms", float(terms["data"]), "| direct", float(direct))
    # gradients reach the jump times through the flow and guard terms
    total.backward()
    print("|grad alpha| =", float(m.alpha.grad.norm()), "| |grad theta| =", float(m.theta_raw.grad.norm()))


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("command", choices=["check", "run", "summary", "diag"])
    parser.add_argument("--seeds", type=int, nargs="*", default=[0])
    parser.add_argument("--only", nargs="*", default=None, help="diag: checks to run (default: all)")
    parser.add_argument("--workers", type=int, default=7)
    parser.add_argument("--quick", action="store_true")
    parser.add_argument("--out", default=None)
    args = parser.parse_args()
    out_dir = Path(args.out) if args.out else OUT
    out_dir.mkdir(parents=True, exist_ok=True)
    if args.command == "check":
        check()
        return
    if args.command == "diag":
        diag(args.only or list(DIAG), args.workers, args.quick, out_dir)
        return
    if args.command == "summary":
        for s in args.seeds:
            entries = [json.loads(line) for line in open(out_dir / f"log_seed{s}.jsonl")]
            summarize(s, entries, out_dir)
        return
    tasks = [x for s in args.seeds for x in tasks_for(s, args.quick, out_dir)]
    tasks.sort(key=lambda x: -x[1])                       # longest (largest J) first
    print(f"{len(tasks)} trainings (noise seeds {args.seeds}) on {args.workers} processes", flush=True)
    results = {s: [] for s in args.seeds}
    left = {s: sum(1 for x in tasks if x[0] == s) for s in args.seeds}
    t0 = time.perf_counter()
    logs = {s: open(out_dir / f"log_seed{s}.jsonl", "w") for s in args.seeds}
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        futures = [pool.submit(train_task, task) for task in tasks]
        for k, fut in enumerate(as_completed(futures), 1):
            e = fut.result()
            s = e["noise_seed"]
            logs[s].write(json.dumps(e, default=float) + "\n")
            logs[s].flush()
            results[s].append(e)
            left[s] -= 1
            print(f"  {k}/{len(tasks)} [seed {s}] J={e['J']} c={e['c']} r={e['restart']} "
                  f"last guard {e['guards'][-1] if e['guards'] else '-'}: "
                  f"loss {e['loss']:.4g} theta {({k2: round(v, 4) for k2, v in e['theta'].items()})} "
                  f"({e['seconds']:.0f} s; {time.perf_counter() - t0:.0f} s elapsed)", flush=True)
            if left[s] == 0:
                logs[s].close()
                summarize(s, results[s], out_dir, wall_seconds=time.perf_counter() - t0)
    print(f"done in {time.perf_counter() - t0:.0f} s", flush=True)


if __name__ == "__main__":
    main()
