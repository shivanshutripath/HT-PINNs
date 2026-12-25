"""exp_architecture.py -- influence of the networks (Section 5.1.5 of the paper, Appendix D;
cf. Table 1 of Haghighat et al., 2021).

Inverse problem of Example 1 (bouncing ball) on the seed-0 dataset (K = 40 samples, noise
std NOISE), J = 3 candidate only, trained with the default procedure of config.py
(segment_init jump times, MU_INIT, TRAIN, weights(NOISE)).  Configurations:

  * tanh, width in {8, 16, 32, 64} x depth (hidden layers) in {1, 2, 3};
  * sin, silu, relu at width 32, depth 2;

each trained once, with the network seed and the initial jump times that Algorithm 1 uses for
this candidate (so the row tanh 32 x 2 is the candidate returned in Section 5.1.2).

Outputs
  results/architecture.json   one record per configuration, settings
  results/table_arch.tex      booktabs tabular, one row per configuration

For the relu networks the script also counts the linear pieces of the trained candidate and
evaluates the lower bound of the flow defect that holds for every piecewise-linear candidate:
on a piece of length h where both q_hat and v_hat are affine, int |e| dt >= g h^2 / (4 + h),
hence delta_flow >= g * sum_k h_k^2/(4 + h_k) >= g T^2 / ((4 + T) N) for N pieces in total.

Run:  KMP_DUPLICATE_LIB_OK=TRUE python3 exp_architecture.py            (training + table)
      KMP_DUPLICATE_LIB_OK=TRUE python3 exp_architecture.py --table-only
"""
import argparse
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

NAME = "architecture"
DATA_SEED = 0
J = 3
GUARDS = (0,) * J
NET_SEED = 1000 * DATA_SEED + 1000 * J      # the seed of this candidate in Algorithm 1
TANH_WIDTHS = (8, 16, 32, 64)
TANH_DEPTHS = (1, 2, 3)
OTHER_ACTS = ("sin", "silu", "relu")
N_PROC = 2
N_FINE = 4001            # defect grid (default of HybridPINN.defect)
N_PIECES = 400001        # grid used to locate the kinks of the relu networks


def configurations():
    out = [("tanh", w, d) for d in TANH_DEPTHS for w in TANH_WIDTHS]
    out += [(a, 32, 2) for a in OTHER_ACTS]
    return out


def n_params(width, depth, n_in=1, n_out=2):
    dims = [n_in] + [width] * depth + [n_out]
    return sum(a * b + b for a, b in zip(dims[:-1], dims[1:]))


# ----------------------------------------------------------------------------- diagnostics
def flow_components(model, n_fine=N_FINE):
    """int |e_q| dt, int |e_v| dt (trapezoid, n_fine points per interval) and their maxima."""
    with torch.no_grad():
        P = model.J + 1
        sf = torch.linspace(0.0, 1.0, n_fine)
        xi, xidot = model.intervals(sf.expand(P, -1))
        e = (xidot - model._flow_field(xi, model.mu())).abs()                    # (P, n, 2)
        w = torch.full((n_fine,), 1.0 / (n_fine - 1))
        w[0] = w[-1] = 0.5 / (n_fine - 1)
        d = model.deltas()
        L1 = (d.view(-1, 1) * (e * w.view(1, -1, 1)).sum(1)).sum(0)             # (2,)
        mx = e.amax(dim=(0, 1))
    return dict(L1_q=float(L1[0]), L1_v=float(L1[1]), max_q=float(mx[0]), max_v=float(mx[1]))


def relu_pieces(model, n=N_PIECES):
    """Linear pieces of a trained relu candidate (activation-pattern changes on a fine grid)
    and the lower bounds of the flow defect valid for any piecewise-linear candidate."""
    net = model.net
    g, T = model.family.g, model.T
    with torch.no_grad():
        s = torch.linspace(0.0, 1.0, n)
        z = (2.0 * s - 1.0).view(1, -1, 1).repeat(net.P, 1, 1)
        pats = []
        for k in range(len(net.W) - 1):
            a = torch.baddbmm(net.b[k], z, net.W[k])
            pats.append(a > 0)
            z = torch.relu(a)
        pat = torch.cat(pats, -1)                                               # (P, n, H)
        change = (pat[:, 1:] != pat[:, :-1]).any(-1)                            # (P, n-1)
        deltas = model.deltas().numpy()
    pieces, h_all = [], []
    for j in range(net.P):
        idx = np.nonzero(change[j].numpy())[0]
        sb = 0.5 * (s[idx].numpy() + s[idx + 1].numpy())
        hs = np.diff(np.concatenate([[0.0], sb, [1.0]])) * deltas[j]
        pieces.append(int(len(hs)))
        h_all.append(hs)
    h = np.concatenate(h_all)
    N = int(len(h))
    return dict(pieces_per_net=pieces, N=N, h_max=float(h.max()), h_mean=float(h.mean()),
                bound_pieces=float(g * np.sum(h ** 2 / (4.0 + h))),
                bound_N=float(g * T ** 2 / ((4.0 + T) * N)),
                N_needed_for_tol=float(g * T ** 2 / ((4.0 + T) * cfg.DELTA_TOL)))


# ----------------------------------------------------------------------------- one run
def run(job):
    act, width, depth = job
    seed = NET_SEED
    torch.set_num_threads(1)
    ref = cfg.reference()
    t, y = ball_data(ref, cfg.K, cfg.NOISE, seed=DATA_SEED)
    fam = cfg.family()
    model = HybridPINN(fam, GUARDS, t, y, width=width, depth=depth, act=act, n_colloc=cfg.N_COLLOC,
                       weights=cfg.weights(cfg.NOISE), mu_init=cfg.MU_INIT, seed=seed)
    tau0 = segment_init(t, y, J)
    model.set_jump_times(tau0)
    t0 = time.perf_counter()
    hist = train(model, **cfg.TRAIN, history_every=50)
    seconds = time.perf_counter() - t0
    d = model.defect(n_fine=N_FINE)
    ok = accept(d, cfg.DELTA_TOL, cfg.NOISE, cfg.KAPPA, cfg.RMS_FLOOR)
    err = ball_errors(model, ref)
    n_net = model.net.n_params_per_net()
    assert n_net == n_params(width, depth)
    rec = dict(act=act, width=width, depth=depth, seed=seed,
               params_per_net=n_net, params_total=(J + 1) * n_net + 1 + (J + 1),
               defect=d, rms_over_noise=d["rms"] / cfg.NOISE, accepted=ok,
               mu=float(model.mu_value()[0]), mu_err=err["mu_err"], tau=model.tau_value().tolist(),
               tau_init=tau0.tolist(), tau_err=err["tau_err"], traj_err=err["traj_err"],
               traj_err_ext=err["traj_err_ext"], rel_L2_q=err["rel_L2_q"], rel_L2_v=err["rel_L2_v"],
               flow_components=flow_components(model), seconds=seconds, n_evals=hist["n_evals"],
               final_loss=hist["total"][-1], final_terms=hist["terms"][-1],
               history=dict(it=hist["it"], total=hist["total"], stage=hist["stage"]))
    if act == "relu":
        rec["relu_pieces"] = relu_pieces(model)
    print(f"{act:4s} {width:2d}x{depth}: delta {d['delta']:.2e} (flow {d['flow']:.1e} "
          f"C {d['C']:.1e} D {d['D']:.1e}) rms/noise {rec['rms_over_noise']:.2f} mu {rec['mu']:.5f} "
          f"tau_err {err['tau_err']:.1e} {'ACCEPT' if ok else 'reject'} [{seconds:.1f}s, "
          f"{hist['n_evals']} evals]", flush=True)
    return rec


# ----------------------------------------------------------------------------- summary/table
METRICS = ("delta", "rms_over_noise", "mu_err", "tau_err", "traj_err", "traj_err_ext", "rel_L2_q",
           "rel_L2_v", "seconds", "n_evals", "final_loss", "flow", "C", "D", "init", "jump", "guard")


def metric(r, k):
    return r["defect"][k] if k in ("delta", "flow", "C", "D", "init", "jump", "guard") else r[k]


def summarize(records):
    """One entry per configuration: the metrics of its training."""
    out = []
    for act, width, depth in configurations():
        rs = [r for r in records if (r["act"], r["width"], r["depth"]) == (act, width, depth)]
        if not rs:
            continue
        r = rs[0]
        s = dict(act=act, width=width, depth=depth, params_per_net=r["params_per_net"],
                 params_total=r["params_total"], accepted=bool(r["accepted"]), seed=r["seed"])
        s.update({k: float(metric(r, k)) for k in METRICS})
        out.append(s)
    return out


def sci(x, digits=1):
    """2.8e-3 -> $2.8{\\times}10^{-3}$ (numbers between 0.1 and 100 in fixed notation)."""
    if x == 0:
        return "$0$"
    m, e = f"{x:.{digits}e}".split("e")
    e = int(e)
    if -1 <= e <= 1:
        return f"${x:.{max(digits - e, 0)}f}$"
    return f"${m}{{\\times}}10^{{{e}}}$"


def make_table(summary, path):
    """One row per configuration.  Columns: activation; network (width x number of hidden
    layers); total trainable parameters (4 networks + mu + 4 logits); defect delta (17); data
    misfit sqrt(L_data) in cm; |mu_hat - mu*|; e_tau = max_j |tau_hat_j - tau*_j|; e_xi = sup over
    common flow intervals of |xi_hat - xi*| (Theorem 1 (iii)); relative L2 error of v on [0, T];
    accepted or not; training wall time."""
    head = (r"Act. & Network & Params & $\delta$ & misfit [cm] & $e_\mu$ & "
            r"$e_\tau$ [s] & $e_\xi$ & rel.\ $L^2(v)$ & Acc. & Time [s] \\")
    lines = [r"\begin{tabular}{llrcccccccr}", r"\toprule", head, r"\midrule"]
    prev = None
    for s in summary:
        group = (s["act"], s["depth"]) if s["act"] == "tanh" else ("other",)
        if prev is not None and group != prev:
            lines.append(r"\midrule")
        prev = group
        row = [s["act"], f"${s['width']}\\times{s['depth']}$", f"{s['params_total']:,}".replace(",", r"\,"),
               sci(s["delta"]), f"{100 * s['rms_over_noise'] * cfg.NOISE:.2f}", sci(s["mu_err"]),
               sci(s["tau_err"]), sci(s["traj_err"]), sci(s["rel_L2_v"]),
               "yes" if s["accepted"] else "no", f"{s['seconds']:.0f}"]
        lines.append(" & ".join(row) + r" \\")
    lines += [r"\bottomrule", r"\end{tabular}"]
    with open(path, "w") as fh:
        fh.write("% Generated by exp_architecture.py: one training per network (seed 3000); Network = width x hidden "
                 "layers; Acc. = accepted;\n% e_tau = max_j |tau_hat_j - tau*_j|; e_xi = Theorem 1 "
                 "(iii) trajectory error on common flow intervals; Time = training wall time on a shared CPU.\n")
        fh.write("\n".join(lines) + "\n")


def settings():
    return dict(example="bouncing ball (Example 1)", data_seed=DATA_SEED, K=cfg.K, noise=cfg.NOISE,
                mu_star=cfg.MU_STAR, g=cfg.G, q0=cfg.Q0, v0=cfg.V0, T=cfg.T, mu_box=cfg.MU_BOX, J=J,
                guards=list(GUARDS), net_seed=NET_SEED,
                configurations=[list(c) for c in configurations()], n_colloc=cfg.N_COLLOC,
                weights=cfg.weights(cfg.NOISE), train=cfg.TRAIN, mu_init=cfg.MU_INIT,
                tau_init="segment_init(t, y, 3)", delta_tol=cfg.DELTA_TOL, kappa=cfg.KAPPA,
                rms_floor=cfg.RMS_FLOOR, n_fine_defect=N_FINE, n_grid_relu_pieces=N_PIECES,
                params_total="(J+1) * params_per_net + 1 (mu) + (J+1) (softmax logits of the jump times)",
                traj_err="Theorem 1 (iii): sup over common flow intervals of |xi_hat - xi*| (Euclidean, (q, v))",
                n_processes=N_PROC)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--table-only", action="store_true")
    args = ap.parse_args()
    path = os.path.join(cfg.RESULTS, NAME + ".json")
    if args.table_only:
        import json
        with open(path) as fh:
            res = json.load(fh)
        make_table(res["summary"], os.path.join(cfg.RESULTS, "table_arch.tex"))
        return
    jobs = list(configurations())
    jobs.sort(key=lambda j: -n_params(j[1], j[2]))           # largest networks first (load balance)
    t0 = time.perf_counter()
    with Pool(N_PROC) as pool:
        records = list(pool.imap_unordered(run, jobs, chunksize=1))
    order = {c: i for i, c in enumerate(configurations())}
    records.sort(key=lambda r: order[(r["act"], r["width"], r["depth"])])
    summary = summarize(records)
    res = dict(settings=settings(), environment=environment(), wall_seconds=time.perf_counter() - t0,
               summary=summary, runs=records)
    save_json(res, path)
    make_table(summary, os.path.join(cfg.RESULTS, "table_arch.tex"))
    print(f"done in {res['wall_seconds']:.0f}s -> {path}", flush=True)


if __name__ == "__main__":
    main()
