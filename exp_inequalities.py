"""exp_inequalities.py -- the inequality conditions (Section 5.1.3 of the paper, Appendix D).

(i)   Noise-free data (K = 40, seed 0).  Candidate with J = 9 = 3 J*: every impact is
      replaced by three jumps at tau_j* - 1e-5, tau_j*, tau_j* + 1e-5 (Appendix B, with
      arcs of length 1e-5 s instead of 0), mu initialized at mu*^(1/3).  The 10 interval
      networks are pre-trained on that spurious candidate (3000 Adam steps on values and
      time derivatives, then an exact least-squares solve for the linear output layer),
      so that training starts on the spurious configuration.  Then train with TRAIN and
      weights(0.0).  Compared with the true structure J = 3 trained on the same data
      (initialization of Algorithm 1: segment_init jump times, mu = MU_INIT).
      Supplementary: the same start trained with L-BFGS only (no Adam), a direct test
      of stationarity.
(ii)  The same J = 9 start trained with the one-sided penalties L_C, L_D added
      (weights(0.0, C=1e4, D=1e4)).
(iii) Forward sweep J = 0..J_MAX (mu = mu*, no data) WITH the one-sided penalties.
(iv)  Inverse problem, seed 0, J = 3, noise config.NOISE: with vs without the penalties.

Only (i)-(ii) use the exact solution for initialization (allowed for this test: the
question is whether the spurious configuration is a near-zero-loss stationary point).

Usage:  KMP_DUPLICATE_LIB_OK=TRUE python3 exp_inequalities.py [--parts 1234] [--tables-only]
Outputs: results/inequalities.json, results/table_spurious.tex,
         results/table_penalty_forward.tex
"""
import argparse
import copy
import os
import sys
import time

CODE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, CODE)

import numpy as np  # noqa: E402
import torch  # noqa: E402

import config as cf  # noqa: E402
import hpinn as hp  # noqa: E402
from exp_forward import forward_sweep, jump_info, load_json, log, sample_arcs, sci, thin_history  # noqa: E402

INEQ_JSON = os.path.join(cf.RESULTS, "inequalities.json")
EPS = 1e-5                       # length of the short arcs of each triple [s]
PEN = dict(C=1e4, D=1e4)         # weights of the one-sided penalties
PRE = dict(n_adam=3000, lr=5e-3, lr_final=1e-4, n_s=257)
LBFGS_ONLY = dict(n_adam=0, lr=5e-3, lr_final=1e-4, n_lbfgs=2000, n_lbfgs_fixed=1000)
SPUR_SEED = 9000                 # network seed of the J = 9 candidate (1000 J convention)


def save(key, value):
    data = load_json(INEQ_JSON)
    data["environment"] = hp.environment()
    data["settings_common"] = dict(g=cf.G, q0=cf.Q0, v0=cf.V0, mu_star=cf.MU_STAR, T=cf.T, K=cf.K, noise=cf.NOISE,
                                   width=cf.WIDTH, depth=cf.DEPTH, act=cf.ACT, n_colloc=cf.N_COLLOC, train=cf.TRAIN,
                                   mu_init=cf.MU_INIT, delta_tol=cf.DELTA_TOL,
                                   kappa=cf.KAPPA, rms_floor=cf.RMS_FLOOR, penalties=PEN, eps=EPS, pretrain=PRE)
    data[key] = value
    hp.save_json(data, INEQ_JSON)


def summary(model, hist, noise, ref, extra=None):
    d = model.defect()
    rms_tol = max(cf.KAPPA * noise, cf.RMS_FLOOR)
    eq = max(d["init"], d["flow"], d["jump"], d["guard"])
    out = dict(J=model.J, loss=hist["total"][-1] if hist else float(model.loss()[0]),
               terms=hist["terms"][-1] if hist else {k: float(v) for k, v in model.loss()[1].items()},
               defect=d, rms=d["rms"], mu=float(model.mu_value()[0]), tau=model.tau_value().tolist(),
               accepted=hp.accept(d, cf.DELTA_TOL, noise, cf.KAPPA, cf.RMS_FLOOR),
               accepted_without_D=bool(max(eq, d["C"]) <= cf.DELTA_TOL and d["rms"] <= rms_tol),
               accepted_equalities_only=bool(eq <= cf.DELTA_TOL and d["rms"] <= rms_tol),
               jumps=jump_info(model), arcs=sample_arcs(model, n=201))
    if model.J == ref.J:
        out["errors"] = hp.ball_errors(model, ref)
    if hist:
        out.update(n_evals=hist["n_evals"], seconds=hist["seconds"], history=thin_history(hist))
    if extra:
        out.update(extra)
    return out


def fmt_defect(d):
    return " ".join(f"{k} {d[k]:.2e}" for k in ("init", "flow", "jump", "guard", "C", "D", "delta", "rms"))


# =============================================================================
# The spurious candidate of Appendix B with arcs of length EPS
# =============================================================================
def spurious_model(t, y, weights, seed=SPUR_SEED):
    ref = cf.reference()
    mu_p = cf.MU_STAR ** (1.0 / 3.0)
    m = hp.HybridPINN(cf.family(), (0,) * (3 * ref.J), t, y, width=cf.WIDTH, depth=cf.DEPTH, act=cf.ACT,
                      n_colloc=cf.N_COLLOC, weights=weights, mu_init=mu_p, seed=seed)
    m.set_jump_times(sorted(tj + o for tj in ref.taus for o in (-EPS, 0.0, EPS)))
    return m


def spurious_targets(model, s):
    """Arcs of the spurious candidate on the 10 intervals (values and time derivatives).

    Interval 3k: arc k of the exact solution (mu*).  Intervals 3k+1, 3k+2 (length EPS):
    the flow through the states (0, -mu' v_k^-) and (0, mu'^2 v_k^-) of Appendix B,
    started at the left end of the interval; they differ from these constant states by
    at most |v| EPS + g EPS ~ 1e-4 and have zero flow residual."""
    ref = cf.reference()
    mu_p = cf.MU_STAR ** (1.0 / 3.0)
    vm = ref.impact_velocities()
    taus = model.taus().detach().numpy()
    P = model.J + 1
    Y = np.zeros((P, len(s), 2))
    for j in range(P):
        t = taus[j] + (taus[j + 1] - taus[j]) * s
        k, r = divmod(j, 3)
        if r == 0:
            Y[j] = ref.arc(k, t)
        else:
            w = -mu_p * vm[k] if r == 1 else mu_p ** 2 * vm[k]
            dt = t - taus[j]
            Y[j] = np.stack([w * dt - 0.5 * ref.g * dt ** 2, w - ref.g * dt], -1)
    Yd = np.stack([Y[..., 1], np.full(Y.shape[:2], -ref.g)], -1)
    return Y, Yd


def _hidden(net, S):
    """Last hidden layer of the batched MLP and its derivative in s (as BatchedMLP.forward)."""
    x = (2.0 * S - 1.0).unsqueeze(-1)
    z, dz = x, torch.full_like(x, 2.0)
    for k in range(len(net.W) - 1):
        a = torch.baddbmm(net.b[k], z, net.W[k])
        da = torch.bmm(dz, net.W[k])
        z = net.act(a)
        dz = net.dact(a, z) * da
    return z, dz


def pretrain_spurious(model):
    """3000 Adam steps on values + time derivatives of the spurious arcs (network weights
    only; tau and mu fixed), then an exact least-squares solve for the output layers."""
    s = np.linspace(0.0, 1.0, PRE["n_s"])
    Y, Yd = spurious_targets(model, s)
    P = model.J + 1
    S = torch.as_tensor(s).expand(P, -1)
    Yt, Ydt = torch.as_tensor(Y), torch.as_tensor(Yd)
    sc = torch.as_tensor(model.family.state_scale)
    params = list(model.net.parameters())
    opt = torch.optim.Adam(params, lr=PRE["lr"])
    sched = torch.optim.lr_scheduler.ExponentialLR(opt, (PRE["lr_final"] / PRE["lr"]) ** (1.0 / PRE["n_adam"]))
    t0 = time.perf_counter()
    for k in range(PRE["n_adam"]):
        opt.zero_grad()
        yy, dd = model.intervals(S)
        loss = (((yy - Yt) / sc) ** 2).sum(-1).mean() + (((dd - Ydt) / sc) ** 2).sum(-1).mean()
        loss.backward()
        opt.step()
        sched.step()
    adam_loss = float(loss.detach())
    stats = dict(adam_fit_loss=adam_loss, adam_seconds=time.perf_counter() - t0)
    with torch.no_grad():
        stats["after_adam"] = dict(loss=float(model.loss()[0]), defect=model.defect())
    # exact least squares for W_L, b_L of every network: values and d/dt (in units of state_scale)
    with torch.no_grad():
        z, dz = _hidden(model.net, S)
        deltas = model.deltas().numpy()
        W, b = model.net.W[-1], model.net.b[-1]
        res = []
        for j in range(P):
            Z = z[j].numpy()
            dZ = dz[j].numpy() / deltas[j]
            A = np.vstack([np.hstack([Z, np.ones((len(s), 1))]), np.hstack([dZ, np.zeros((len(s), 1))])])
            for c in range(2):
                rhs = np.concatenate([Y[j, :, c], Yd[j, :, c]]) / float(sc[c])
                sol, *_ = np.linalg.lstsq(A, rhs, rcond=1e-14)
                W[j, :, c] = torch.as_tensor(sol[:-1])
                b[j, 0, c] = float(sol[-1])
                res.append(float(np.abs(A @ sol - rhs).max()))
        stats["lstsq_max_residual"] = max(res)
        yy, dd = model.intervals(S)
        stats["fit_max_err_value"] = float(((yy - Yt).abs()).max())
        stats["fit_max_err_dt"] = float(((dd - Ydt).abs()).max())
    return stats


def part_spurious(parts):
    ref = cf.reference()
    t, y = hp.ball_data(ref, cf.K, 0.0, seed=0)
    out = load_json(INEQ_JSON).get("spurious", {})
    out.update(description="Noise-free data (K = 40, seed 0). J = 9 = 3 J*: triples of jumps at tau_j* - 1e-5, "
                           "tau_j*, tau_j* + 1e-5, mu initialized at mu*^(1/3); networks pre-trained on the spurious "
                           "candidate (short arcs: flow through (0, -mu' v^-), (0, mu'^2 v^-)); then trained.",
               mu_prime=cf.MU_STAR ** (1.0 / 3.0),
               appendixB_delta_D=cf.MU_STAR ** (1.0 / 3.0) * float(np.abs(ref.impact_velocities()).max()),
               t_data=t.tolist(), y_data=y[:, 0].tolist())
    # start: pre-trained spurious candidate (shared by all variants)
    base = spurious_model(t, y, cf.weights(0.0))
    log("pre-training the J = 9 spurious candidate")
    stats = pretrain_spurious(base)
    state0 = copy.deepcopy(base.state_dict())
    out["start"] = summary(base, None, 0.0, ref, extra=dict(pretrain=stats))
    log(f"  start: loss {out['start']['loss']:.3e} terms "
        f"{ {k: round(v, 12) for k, v in out['start']['terms'].items()} } | {fmt_defect(out['start']['defect'])}")
    log(f"  pretrain stats: {stats['adam_fit_loss']:.2e} after Adam; after Adam loss {stats['after_adam']['loss']:.3e}; "
        f"lstsq res {stats['lstsq_max_residual']:.1e}; fit err value {stats['fit_max_err_value']:.1e} "
        f"d/dt {stats['fit_max_err_dt']:.1e}")
    variants = []
    if "1" in parts:
        variants += [("no_penalty", cf.weights(0.0), cf.TRAIN), ("no_penalty_lbfgs_only", cf.weights(0.0), LBFGS_ONLY)]
    if "2" in parts:
        variants += [("penalty", cf.weights(0.0, **PEN), cf.TRAIN),
                     ("penalty_lbfgs_only", cf.weights(0.0, **PEN), LBFGS_ONLY)]
    for name, w, tr in variants:
        m = spurious_model(t, y, w)
        m.load_state_dict(state0)
        with torch.no_grad():
            l0, terms0 = m.loss()
        hist = hp.train(m, **tr)
        out[name] = summary(m, hist, 0.0, ref, extra=dict(weights=w, train=tr, initial_loss=float(l0),
                                                          initial_terms={k: float(v) for k, v in terms0.items()}))
        r = out[name]
        log(f"  J=9 {name}: loss {r['loss']:.3e} (start {float(l0):.3e}) mu {r['mu']:.6f} rms {r['rms']:.2e} | "
            f"{fmt_defect(r['defect'])} | accepted {r['accepted']} (without D: {r['accepted_without_D']})  "
            f"[{r['seconds']:.0f}s]")
        log(f"     tau {np.round(r['tau'], 6).tolist()}")
    if "1" in parts:
        # the true structure J = 3 on the same data, initialized as in Algorithm 1
        sd = 1000 * ref.J
        m = hp.HybridPINN(cf.family(), (0,) * ref.J, t, y, width=cf.WIDTH, depth=cf.DEPTH, act=cf.ACT,
                          n_colloc=cf.N_COLLOC, weights=cf.weights(0.0), mu_init=cf.MU_INIT, seed=sd)
        m.set_jump_times(hp.segment_init(t, y, ref.J))
        tau_init = m.tau_value().tolist()
        hist = hp.train(m, **cf.TRAIN)
        out["true_J3"] = summary(m, hist, 0.0, ref, extra=dict(seed=sd, tau0=tau_init))
        log(f"  J=3 noise-free: loss {out['true_J3']['loss']:.3e} mu {out['true_J3']['mu']:.6f} | "
            f"{fmt_defect(out['true_J3']['defect'])} | tau_err {out['true_J3']['errors']['tau_err']:.1e}")
    save("spurious", out)


# =============================================================================
# (iii) forward sweep with the one-sided penalties
# =============================================================================
def part_penalty_forward():
    log("(iii) forward problem with the one-sided penalties")
    w = cf.weights(data=False, **PEN)
    records = forward_sweep(w, "fwdpen")
    save("penalty_forward", dict(description="Forward problem (mu = mu*, no data) with L_C, L_D added "
                                             "(weights(data=False, C=1e4, D=1e4)); same initialization as "
                                             "without the penalties (exp_forward.py, Part A).",
                                 weights=w, records=records))


# =============================================================================
# (iv) inverse problem with vs without the penalties
# =============================================================================
def part_inverse_penalty():
    log(f"(iv) inverse problem J = 3, noise {cf.NOISE}, seed 0: with and without the penalties")
    ref = cf.reference()
    t, y = hp.ball_data(ref, cf.K, cf.NOISE, seed=0)
    tau0 = hp.segment_init(t, y, ref.J)
    sd = 1000 * ref.J
    res = {}
    for name, w in (("no_penalty", cf.weights(cf.NOISE)), ("penalty", cf.weights(cf.NOISE, **PEN))):
        m = hp.HybridPINN(cf.family(), (0,) * ref.J, t, y, width=cf.WIDTH, depth=cf.DEPTH, act=cf.ACT,
                          n_colloc=cf.N_COLLOC, weights=w, mu_init=cf.MU_INIT, seed=sd)
        m.set_jump_times(tau0)
        tau_init = m.tau_value().tolist()
        hist = hp.train(m, **cf.TRAIN)
        r = res[name] = summary(m, hist, cf.NOISE, ref, extra=dict(seed=sd, tau0=tau_init, weights=w))
        e = r["errors"]
        log(f"  {name}: loss {r['loss']:.4e} mu {r['mu']:.6f} (err {e['mu_err']:.1e}) tau_err "
            f"{e['tau_err']:.2e} traj_err {e['traj_err']:.2e} rms/noise {r['rms'] / cf.NOISE:.3f} | "
            f"{fmt_defect(r['defect'])} accepted {r['accepted']}")
    res["description"] = (f"Inverse problem, data seed 0 (K = 40, noise {cf.NOISE}), J = 3; initialization of "
                          "Algorithm 1 (segment_init jump times, mu = MU_INIT, network seed 3000).")
    save("inverse_penalty", res)


# =============================================================================
# Tables
# =============================================================================
def tables():
    data = load_json(INEQ_JSON)
    sep = r"@{\hspace{4.5pt}}"
    if "spurious" in data and "true_J3" in data["spurious"]:
        sp = data["spurious"]
        groups = [(r"$J=3$, true structure", [("full", sp.get("true_J3"))]),
                  (r"$J=9$, spurious triples (Appendix~B with arcs of $10^{-5}$\,s), no penalties",
                   [("start", sp.get("start")), ("L-BFGS", sp.get("no_penalty_lbfgs_only")),
                    ("full", sp.get("no_penalty"))]),
                  (r"$J=9$, same start, with $\mathcal{L}_C,\mathcal{L}_D$ ($\lambda_C=\lambda_D=10^4$)",
                   [("L-BFGS", sp.get("penalty_lbfgs_only")), ("full", sp.get("penalty"))])]
        head = (r"training & $\mathcal{L}$ & misfit (m) & $\hat\mu$ & $\delta_{\mathrm{init}}$ & "
                r"$\delta_{\mathrm{flow}}$ & $\delta_{\mathrm{jump}}$ & $\delta_{\mathrm{guard}}$ & $\delta_C$ & "
                r"$\delta_D$ & $\delta$ & accepted")
        ncol = 12
        spec = "@{}l" + (sep + "r") * 10 + sep + "c@{}"
        lines = [r"\begin{tabular}{" + spec + "}", r"\toprule", head + r" \\"]
        for title, rows in groups:
            lines += [r"\midrule", r"\multicolumn{" + str(ncol) + r"}{@{}l}{\emph{" + title + r"}} \\"]
            for how, r in rows:
                if r is None:
                    continue
                d = r["defect"]
                cells = [how, sci(r["loss"]), sci(r["rms"]), f"${r['mu']:.4f}$"] + \
                        [sci(d[x]) for x in ("init", "flow", "jump", "guard", "C", "D", "delta")] + \
                        ["yes" if r["accepted"] else "no"]
                lines.append(" & ".join(cells) + r" \\")
        lines += [r"\bottomrule", r"\end{tabular}"]
        with open(os.path.join(cf.RESULTS, "table_spurious.tex"), "w") as fh:
            fh.write("% Generated by exp_inequalities.py. Noise-free data (K = 40, seed 0). training: full = TRAIN "
                     "(Adam 3000, L-BFGS 2000, L-BFGS 1000 with tau fixed); L-BFGS = the two L-BFGS stages only; "
                     "start = pre-trained spurious candidate (Appendix B with arcs of 1e-5 s), before training. "
                     "L = loss with the weights used in training (weights(0.0); last two rows + lambda_C = "
                     "lambda_D = 1e4; the start row: weights(0.0)). mu' = mu*^(1/3) = 0.9283.\n")
            fh.write("\n".join(lines) + "\n")
        log("wrote table_spurious.tex")
    if "penalty_forward" in data:
        kept = data["penalty_forward"]["records"]
        fwd = load_json(os.path.join(cf.RESULTS, "forward.json")).get("sweep", {}).get("records", [])
        nopen = {r["J"]: r["loss"] for r in fwd}
        head = (r"$J$ & $\mathcal{L}$ without & $\mathcal{L}$ with & $\mathcal{L}_C$ & $\mathcal{L}_D$ & "
                r"$\delta_C$ & $\delta_D$ & $\delta$")
        spec = "@{}c" + (sep + "r") * 7 + "@{}"
        lines = [r"\begin{tabular}{" + spec + "}", r"\toprule", head + r" \\", r"\midrule"]
        for k in kept:
            d = k["defect"]
            vac = k["J"] == 0
            cells = [str(k["J"]), sci(nopen.get(k["J"])), sci(k["loss"]), sci(k["terms"].get("C", 0.0)),
                     "--" if vac else sci(k["terms"].get("D", 0.0)), sci(d["C"]), "--" if vac else sci(d["D"]),
                     sci(d["delta"])]
            lines.append(" & ".join(cells) + r" \\")
        lines += [r"\bottomrule", r"\end{tabular}"]
        with open(os.path.join(cf.RESULTS, "table_penalty_forward.tex"), "w") as fh:
            fh.write("% Generated by exp_inequalities.py: forward problem (mu = mu*, no data). 'L without': final loss "
                     "of the sweep without penalties (exp_forward.py, Part A); 'L with': final loss with the one-sided "
                     "penalties (lambda_C = lambda_D = 1e4, total weighted loss); L_C, L_D unweighted terms; defects of "
                     "the candidate trained with penalties; '--': no jumps.\n")
            fh.write("\n".join(lines) + "\n")
        log("wrote table_penalty_forward.tex")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--parts", default="1234")
    ap.add_argument("--tables-only", action="store_true")
    args = ap.parse_args()
    cf.seed_everything(0)
    t0 = time.perf_counter()
    if not args.tables_only:
        if "1" in args.parts or "2" in args.parts:
            part_spurious(args.parts)
        if "3" in args.parts:
            part_penalty_forward()
        if "4" in args.parts:
            part_inverse_penalty()
    tables()
    log(f"total {time.perf_counter() - t0:.0f}s")
