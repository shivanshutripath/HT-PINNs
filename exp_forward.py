"""exp_forward.py -- the forward problem (Section 5.1.1 of the paper) and the constants of Theorem 1.

Part A  Forward problem (mu = mu* known, no data): one candidate for every number of jumps
        J = 0, ..., J_MAX, with the initial jump times equally spaced in (0, T) and the
        network seed 1000 J.  Records the loss and the defect components (16)-(17).
Part B  The constants of Theorem 1 for the ball at mu* (Appendix A.3, Step 0, the recursion
        and the constants c and delta_bar, and Lambda of Appendix C); eta is chosen to
        maximize delta_bar.
Part C  Errors against the defect (Theorem 1 (ii)-(iii)): the correct structure J = 3 with
        networks of width 8, 16, 32 and 64 (one training each, same seed and initial jump
        times as Part A); the defect and the errors are recorded every 100 loss evaluations
        during training and at the end.

Usage (from the code directory):
    KMP_DUPLICATE_LIB_OK=TRUE python3 exp_forward.py               # A, B, C and the table
    KMP_DUPLICATE_LIB_OK=TRUE python3 exp_forward.py --parts B
    KMP_DUPLICATE_LIB_OK=TRUE python3 exp_forward.py --table-only   # table from the JSON

Outputs: results/forward.json (A, C), results/theory_constants.json (B),
         results/table_forward_sweep.tex.  Figures: make_figures.py.
All settings come from config.py; the exact solution is used only to evaluate errors.
"""
import argparse
import math
import os
import sys
import time

CODE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, CODE)

import numpy as np  # noqa: E402
import torch  # noqa: E402

import config as cf  # noqa: E402  (sets 1 thread, float64)
import hpinn as hp  # noqa: E402

FORWARD_JSON = os.path.join(cf.RESULTS, "forward.json")
THEORY_JSON = os.path.join(cf.RESULTS, "theory_constants.json")
MODEL_DIR = os.path.join(cf.RESULTS, "models_forward")

PART_C_WIDTHS = (8, 16, 32, 64)
PART_C_EVERY = 100           # loss evaluations between checkpoints
PART_C_NFINE = 2001          # grid of the defect at checkpoints
C_EMP_DELTA_MAX = 1e-1       # C_emp = max ratio over checkpoints with delta below this


# =============================================================================
# Shared helpers (also used by exp_inequalities.py)
# =============================================================================
def log(msg):
    print(time.strftime("%H:%M:%S"), msg, flush=True)


def load_json(path):
    import json
    if os.path.exists(path):
        with open(path) as fh:
            return json.load(fh)
    return {}


def forward_model(J, seed, weights, width=cf.WIDTH, depth=cf.DEPTH):
    """Candidate with J jumps for the forward problem: mu fixed at mu*, no data."""
    return hp.HybridPINN(cf.family(), (0,) * J, None, None, width=width, depth=depth, act=cf.ACT,
                         n_colloc=cf.N_COLLOC, weights=weights, mu_fixed=cf.MU_STAR, seed=seed)


def net_seed(J):
    """Network seed of the candidate with J jumps (one candidate per J)."""
    return 1000 * J


def initial_taus(J, T=cf.T):
    """Initial jump times of the forward problem, which has no data: equally spaced in (0, T)."""
    return np.linspace(0.0, T, J + 2)[1:-1]


def sample_arcs(model, n=301):
    """xi_hat(t, j) on each flow interval (for plotting)."""
    taus = model.taus().detach().numpy()
    out = []
    for j in range(model.J + 1):
        t = np.linspace(taus[j], taus[j + 1], n)
        xi, _ = model.arc(j, t)
        out.append(dict(j=j, t=t.tolist(), q=xi[:, 0].tolist(), v=xi[:, 1].tolist()))
    return out


def jump_info(model):
    """States just before / after each jump, the guard and its rate before the jump."""
    with torch.no_grad():
        x0, x1 = model.endpoints()
        mu = model.mu()
        fam = model.family
        taus = model.taus().numpy()
        out = []
        for j in range(1, model.J + 1):
            xm, xp = x1[j - 1], x0[j]
            out.append(dict(j=j, tau=float(taus[j]), interval_before=float(taus[j] - taus[j - 1]),
                            interval_after=float(taus[j + 1] - taus[j]),
                            q_minus=float(xm[0]), v_minus=float(xm[1]),
                            q_plus=float(xp[0]), v_plus=float(xp[1]),
                            gamma_minus=float(fam.gamma(0, 0, xm, mu)),
                            gamma_dot_minus=float(fam.gamma_dot(0, 0, xm, mu)),
                            reset_residual=float((xp - fam.reset(0, 0, xm, mu)).norm())))
    return out


def thin_history(hist, every=4):
    idx = list(range(0, len(hist["it"]), every))
    if idx[-1] != len(hist["it"]) - 1:
        idx.append(len(hist["it"]) - 1)
    return dict(it=[hist["it"][k] for k in idx], total=[hist["total"][k] for k in idx],
                stage=[hist["stage"][k] for k in idx], tau=[hist["tau"][k] for k in idx],
                mu=[hist["mu"][k] for k in idx])


def forward_sweep(weights, tag, J_max=cf.J_MAX, save_models=True):
    """Train the forward candidate of every J = 0, ..., J_max; return one record per J."""
    ref = cf.reference()
    records = []
    for J in range(J_max + 1):
        sd = net_seed(J)
        model = forward_model(J, sd, weights)
        model.set_jump_times(initial_taus(J))
        tau0 = model.tau_value().tolist()
        hist = hp.train(model, **cf.TRAIN)
        d = model.defect()
        rec = dict(J=J, seed=sd, tau0=tau0, loss=hist["total"][-1], terms=hist["terms"][-1],
                   defect=d, accepted=bool(d["delta"] <= cf.DELTA_TOL), tau=model.tau_value().tolist(),
                   n_evals=hist["n_evals"], seconds=hist["seconds"], jumps=jump_info(model),
                   history=thin_history(hist), arcs=sample_arcs(model))
        if J == ref.J:
            rec["errors"] = hp.ball_errors(model, ref)
        if save_models:
            os.makedirs(MODEL_DIR, exist_ok=True)
            torch.save(model.state_dict(), os.path.join(MODEL_DIR, f"{tag}_J{J}.pt"))
        records.append(rec)
        log(f"[{tag}] J={J}: loss {rec['loss']:.3e}  delta {d['delta']:.2e} (init {d['init']:.1e} "
            f"flow {d['flow']:.1e} jump {d['jump']:.1e} guard {d['guard']:.1e} C {d['C']:.1e} D {d['D']:.1e}) "
            f"tau {np.round(rec['tau'], 4).tolist()}  [{rec['seconds']:.0f}s]")
    return records


def sci(x, digits=2, zero_tol=0.0):
    """LaTeX scientific notation: 1.2\\times 10^{-3}."""
    if x is None:
        return "--"
    if x == 0 or abs(x) <= zero_tol:
        return "$0$"
    e = int(math.floor(math.log10(abs(x))))
    m = x / 10 ** e
    if round(abs(m), digits - 1) >= 10:
        m, e = m / 10, e + 1
    if -1 <= e <= 2:
        return f"${x:.{max(digits - 1 - e, 0)}f}$"
    return f"${m:.{digits - 1}f}{{\\times}}10^{{{e}}}$"


# =============================================================================
# Part A: forward structure sweep
# =============================================================================
def part_a():
    log("Part A: forward problem (mu = mu*, no data), J = 0, ..., J_MAX")
    records = forward_sweep(cf.weights(data=False), "fwd")
    data = load_json(FORWARD_JSON)
    data["environment"] = hp.environment()
    data["settings_common"] = dict(g=cf.G, q0=cf.Q0, v0=cf.V0, mu_star=cf.MU_STAR, T=cf.T, width=cf.WIDTH,
                                   depth=cf.DEPTH, act=cf.ACT, n_colloc=cf.N_COLLOC, train=cf.TRAIN,
                                   delta_tol=cf.DELTA_TOL, J_max=cf.J_MAX, defect_n_fine=4001)
    ref = cf.reference()
    data["exact"] = dict(taus=ref.taus, J=ref.J, impact_velocities=ref.impact_velocities().tolist(),
                         post=ref.post)
    data["sweep"] = dict(
        description="Forward problem (mu fixed at mu*, no data): one candidate for every J = 0..J_MAX, "
                    "network seed 1000 J, initial jump times equally spaced in (0, T).",
        weights=cf.weights(data=False), records=records)
    hp.save_json(data, FORWARD_JSON)
    log("Part A done")


# =============================================================================
# Part B: constants of Theorem 1 for the ball (Appendix A.3)
# =============================================================================
def theorem_constants(ref, eta, n_grid=20001):
    """Step 0 and eqs. (22)-(23) of Appendix A.3, and Lambda of (18), at mu = ref.mu.

    Lipschitz constants (global for the ball, Euclidean norm): f(q, v) = (v, -g) has
    Jacobian [[0, 1], [0, 0]], L_f = 1; R(q, v) = (q, -mu v), L_R = max(1, mu);
    gamma = q and gamma_dot = v are 1-Lipschitz, hence so is m = max(gamma, gamma_dot),
    L_gamma = 1.  M = max |f| on K_j = {xi : dist(xi, psi_j(I_j)) <= 1}: since
    |f(q, v)| = sqrt(v^2 + g^2), M_j = sqrt((max_{I_j} |v| + 1)^2 + g^2).
    rho (P1), beta (P3) and M are evaluated on the extended arcs psi_j on dense grids;
    (P2) is vacuous (one guard per mode)."""
    g, mu = ref.g, ref.mu
    tf = ref.tau_full()
    Js = ref.J
    lengths = np.diff(tf)
    Lf, LR, Lg = 1.0, max(1.0, mu), 1.0
    M_j, vmax_j = [], []
    for j in range(Js + 1):
        t = np.linspace(tf[j] - eta, tf[j + 1] + eta, n_grid)
        vmax = float(np.abs(ref.arc(j, t)[:, 1]).max())
        vmax_j.append(vmax)
        M_j.append(math.hypot(vmax + 1.0, g))
    M = max(M_j)
    rho_j, rho_arg = [], []
    for j in range(Js + 1):
        hi = tf[j + 1] - eta if j < Js else ref.T
        t = np.linspace(tf[j] - eta, hi, n_grid)
        x = ref.arc(j, t)
        m = np.maximum(x[:, 0], x[:, 1])           # m = max(gamma, gamma_dot) = max(q, v)
        k = int(np.argmin(m))
        rho_j.append(float(m[k]))
        rho_arg.append(float(t[k]))
    rho = min(rho_j)
    beta_j = []
    for j in range(Js):
        t = np.linspace(tf[j + 1] - eta, tf[j + 1] + eta, n_grid)
        beta_j.append(float(-ref.arc(j, t)[:, 1].max()))   # gamma_dot = v <= -beta
    beta = min(beta_j)
    Delta = float(lengths.max() + 2 * eta)
    E = math.exp(Lf * Delta)
    a, b, d = [0.0], [1.0], []
    for j in range(Js + 1):
        d.append(E * (b[j] + 1.0))
        if j < Js:
            a.append((1.0 + Lg * d[j]) / beta)
            b.append(1.0 + LR * d[j] + (1.0 + LR) * M * a[j + 1])
    dmax = max(d)
    c = max(max(a), max(d))
    terms = dict(inv_dmax=1.0 / dmax, rho_term=rho / (1.0 + Lg * dmax), beta_eta_term=beta * eta / (1.0 + Lg * dmax))
    delta_bar = 0.5 * min(terms.values())
    Lam = LR + (1.0 + LR) * M * Lg / beta
    kappa = 2.0 + (1.0 + LR) * M / beta
    d_bound = [E * (2.0 + j * kappa) * (Lam * E) ** j for j in range(Js + 1)]
    small = [dict(j=j, d_delta=d[j] * delta_bar, one_plus_Lg_d_delta=(1 + Lg * d[j]) * delta_bar, rho=rho,
                  a_delta=a[j] * delta_bar, eta=eta) for j in range(Js + 1)]
    ok24 = all(s["d_delta"] < 1 and s["one_plus_Lg_d_delta"] < rho and s["a_delta"] < eta for s in small)
    return dict(eta=float(eta), Lf=Lf, LR=LR, L_gamma=Lg, M=M, M_j=M_j, vmax_j=vmax_j, rho=rho, rho_j=rho_j,
                rho_argmin_t=rho_arg, beta=beta, beta_j=beta_j, Delta=Delta, exp_Lf_Delta=E, a=a, b=b, d=d,
                d_max=dmax, c=c, delta_bar=delta_bar, delta_bar_terms=terms,
                delta_bar_binding=min(terms, key=terms.get), Lambda=Lam, kappa=kappa,
                d_bound_appC=d_bound, check_eq24=ok24, small_eq24=small)


def part_b():
    log("Part B: constants of Theorem 1")
    ref = cf.reference()
    lengths = np.diff(ref.tau_full())
    eta_max = float(lengths.min() / 3.0)
    # coarse scan of eta over (0, eta_max], then a fine scan around the best value
    etas = np.linspace(eta_max / 2000, eta_max, 2000)
    scan = [theorem_constants(ref, e, n_grid=4001) for e in etas]
    k = int(np.argmax([s["delta_bar"] for s in scan]))
    lo, hi = etas[max(k - 2, 0)], etas[min(k + 2, len(etas) - 1)]
    fine = np.linspace(lo, hi, 401)
    fscan = [theorem_constants(ref, e, n_grid=20001) for e in fine]
    kf = int(np.argmax([s["delta_bar"] for s in fscan]))
    best = theorem_constants(ref, float(fine[kf]), n_grid=200001)
    at = {f"{e:g}": theorem_constants(ref, e, n_grid=200001) for e in (0.01, 0.02, 0.03, 0.04, 0.05, 0.06, 0.07, eta_max)}
    # analytic cross-checks (ball): beta = |v_{J*}^-| - g eta, rho = min_j(|v_{j+1}^-| eta - g eta^2/2, ...)
    vm = np.abs(ref.impact_velocities())
    e = best["eta"]
    analytic = dict(beta=float(vm.min() - ref.g * e),
                    rho_end_values=[float(x * e - 0.5 * ref.g * e ** 2) for x in vm],
                    M=math.hypot(vm.max() + ref.g * e + 1.0, ref.g))
    out = dict(
        description="Constants of Theorem 1 (Appendix A.3, Step 0 and eqs. (22)-(23); Lambda of (18)) for the "
                    "bouncing ball at mu*; rho, beta, M computed on dense grids of the extended arcs psi_j; "
                    "eta chosen to maximize delta_bar over (0, min interval / 3].",
        settings=dict(g=cf.G, q0=cf.Q0, v0=cf.V0, mu_star=cf.MU_STAR, T=cf.T),
        exact=dict(taus=ref.taus, interval_lengths=lengths.tolist(), impact_velocities=ref.impact_velocities().tolist()),
        eta_max=eta_max, best=best, analytic_check=analytic,
        at_eta=at,
        c_limit_eta_to_0=theorem_constants(ref, 1e-9, n_grid=20001)["c"],
        scan=dict(eta=etas.tolist(), delta_bar=[s["delta_bar"] for s in scan], c=[s["c"] for s in scan],
                  rho=[s["rho"] for s in scan], beta=[s["beta"] for s in scan], M=[s["M"] for s in scan]),
        draft_claim=dict(c=8.4e4, delta_bar=7e-7),
        environment=hp.environment())
    hp.save_json(out, THEORY_JSON)
    log(f"Part B: eta* = {best['eta']:.5f}  c = {best['c']:.4e}  delta_bar = {best['delta_bar']:.4e} "
        f"(binding: {best['delta_bar_binding']})  Lambda = {best['Lambda']:.3f}  M = {best['M']:.4f} "
        f"rho = {best['rho']:.5f}  beta = {best['beta']:.5f}  check (24): {best['check_eq24']}")
    log(f"        eta = 0.05: c = {at['0.05']['c']:.4e}, delta_bar = {at['0.05']['delta_bar']:.4e}")
    return out


# =============================================================================
# Part C: errors vs defect (Theorem 1 (ii)-(iii))
# =============================================================================
def part_c():
    log("Part C: errors against the defect, forward problem, J = 3")
    ref = cf.reference()
    seed = net_seed(ref.J)
    runs = []
    for width in PART_C_WIDTHS:
        model = forward_model(ref.J, seed, cf.weights(data=False), width=width)
        model.set_jump_times(initial_taus(ref.J))
        ck = []

        def cb(m, it, stage):
            d = m.defect(n_fine=PART_C_NFINE)
            e = hp.ball_errors(m, ref)
            with torch.no_grad():
                tot, _ = m.loss()
            ck.append(dict(it=it, stage=stage, loss=float(tot), delta=d["delta"], defect=d,
                           tau_err=e["tau_err"], traj_err=e["traj_err"], traj_err_ext=e["traj_err_ext"],
                           tau=m.tau_value().tolist()))
            return False

        hist = hp.train(model, **cf.TRAIN, callback=cb, callback_every=PART_C_EVERY)
        d = model.defect(n_fine=PART_C_NFINE)
        e = hp.ball_errors(model, ref)
        final = dict(it=hist["n_evals"], loss=hist["total"][-1], terms=hist["terms"][-1], delta=d["delta"],
                     defect=d, defect_4001=model.defect(), tau_err=e["tau_err"], traj_err=e["traj_err"],
                     traj_err_ext=e["traj_err_ext"], rel_L2_q=e["rel_L2_q"], rel_L2_v=e["rel_L2_v"],
                     tau=model.tau_value().tolist())
        runs.append(dict(width=width, seed=seed, n_params_per_net=model.net.n_params_per_net(),
                         seconds=hist["seconds"], n_evals=hist["n_evals"], checkpoints=ck, final=final))
        log(f"[C] width {width:2d}: delta {d['delta']:.2e}  tau_err {e['tau_err']:.2e}  "
            f"traj_err {e['traj_err']:.2e}  ({len(ck)} checkpoints, {hist['seconds']:.0f}s)")
    summary = summarize_c(runs)
    data = load_json(FORWARD_JSON)
    data["environment"] = hp.environment()
    data["error_vs_defect"] = dict(
        description="Forward problem (mu = mu*, no data), J = 3, initial jump times equally spaced, network "
                    "seed 3000; one training per width; checkpoints every 100 loss evaluations (defect on "
                    "n_fine = 2001 points, errors of Theorem 1 (ii)-(iii) from hpinn.ball_errors).",
        widths=list(PART_C_WIDTHS), seed=seed, every=PART_C_EVERY, n_fine=PART_C_NFINE,
        c_emp_delta_max=C_EMP_DELTA_MAX, runs=runs, summary=summary)
    hp.save_json(data, FORWARD_JSON)
    log(f"Part C done: {summary}")


def summarize_c(runs):
    ck = [c for r in runs for c in r["checkpoints"]]
    fin = [r["final"] for r in runs]
    allp = ck + fin
    delta = np.array([c["delta"] for c in allp])
    out = dict(n_checkpoints=len(ck), n_final=len(fin),
               delta_range_all=[float(delta.min()), float(delta.max())],
               delta_range_final=[float(min(f["delta"] for f in fin)), float(max(f["delta"] for f in fin))])
    for key in ("tau_err", "traj_err", "traj_err_ext"):
        sel = [c for c in allp if c["delta"] < C_EMP_DELTA_MAX]
        ratios = np.array([c[key] / c["delta"] for c in sel])
        k = int(np.argmax(ratios))
        out[f"C_emp_{key}"] = float(ratios[k])
        out[f"C_emp_{key}_at"] = dict(delta=sel[k]["delta"], err=sel[k][key], it=sel[k].get("it"))
        out[f"ratio_{key}_median"] = float(np.median(ratios))
        out[f"ratio_{key}_all_max"] = float(max(c[key] / c["delta"] for c in allp))
        fr = np.array([f[key] / f["delta"] for f in fin])
        out[f"ratio_{key}_final_range"] = [float(fr.min()), float(fr.max())]
        out[f"final_{key}_range"] = [float(min(f[key] for f in fin)), float(max(f[key] for f in fin))]
    out["n_below_delta_max"] = int(sum(c["delta"] < C_EMP_DELTA_MAX for c in allp))
    out["final_by_width"] = {str(w): dict(delta=[r["final"]["delta"] for r in runs if r["width"] == w],
                                          tau_err=[r["final"]["tau_err"] for r in runs if r["width"] == w],
                                          traj_err=[r["final"]["traj_err"] for r in runs if r["width"] == w])
                             for w in sorted(set(r["width"] for r in runs))}
    return out


# =============================================================================
# Table
# =============================================================================
def table_forward_sweep(records, path):
    cols = r"$J$ & $\mathcal{L}$ & $\delta_{\mathrm{init}}$ & $\delta_{\mathrm{flow}}$ & $\delta_{\mathrm{jump}}$ & " \
           r"$\delta_{\mathrm{guard}}$ & $\delta_C$ & $\delta_D$ & $\delta$"
    lines = [r"\begin{tabular}{@{}c" + "r" * 8 + "@{}}", r"\toprule", cols + r" \\", r"\midrule"]
    for k in records:
        d = k["defect"]
        row = [str(k["J"]), sci(k["loss"])] + [
            "--" if (k["J"] == 0 and x in ("jump", "guard", "D")) else sci(d[x])
            for x in ("init", "flow", "jump", "guard", "C", "D", "delta")]
        lines.append(" & ".join(row) + r" \\")
    lines += [r"\bottomrule", r"\end{tabular}"]
    with open(path, "w") as fh:
        fh.write("% Generated by exp_forward.py (forward problem, mu = mu*, no data; one candidate per J; "
                 "'--': no jumps).\n")
        fh.write("\n".join(lines) + "\n")


def make_outputs():
    data = load_json(FORWARD_JSON)
    if "sweep" in data:
        table_forward_sweep(data["sweep"]["records"], os.path.join(cf.RESULTS, "table_forward_sweep.tex"))
        log("wrote table_forward_sweep.tex")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--parts", default="ABC")
    ap.add_argument("--table-only", action="store_true")
    args = ap.parse_args()
    cf.seed_everything(0)
    t0 = time.perf_counter()
    if not args.table_only:
        if "B" in args.parts:
            part_b()
        if "A" in args.parts:
            part_a()
        if "C" in args.parts:
            part_c()
    make_outputs()
    log(f"total {time.perf_counter() - t0:.0f}s")
