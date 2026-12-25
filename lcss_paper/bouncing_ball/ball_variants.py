"""ball_variants.py - bouncing ball: sensitivity of Algorithm 1 and diagnostics (revision).

Reviewer questions answered on the bouncing ball of run_ball.py. The code of the
paper (dapinn.py, run_ball.py) is imported and NOT modified.

  * Sensitivity of J, e_hat, the impact times and the trajectory errors to
      - the noise level        noise2_s{0,1,2} (sigma = 0.02 m), noise5_s{0,1,2} (sigma = 0.05 m)
      - the number of samples  K25_s{0,1,2}    (K = 25)
      - the loss weights       lam1_s0 (lambda = 1,1,1), lam100_s0 (lambda = 100,100,100)
      - the initialization     uniform_s{0,1,2} (tau_j = T j/(J+1) instead of the DP fit)
    with nominal_rerun (the paper's setting, seed 0) as the reference.
  * (a) spurious_s0: the J = 4, 5, 6 candidates on the nominal data (seed 0) -
        can extra jumps lower the loss, and where are they placed?
  * (b) dp_init: the dynamic-programming initialization alone vs. the true impacts.
  * (c) constraint violations at the returned solution (computed for every
        algorithm-1 job; the paper's setting: nominal_rerun.json / constraints_nominal.json).

Every algorithm-1 job runs Algorithm 1 with the settings of run_ball.main,
    dp.algorithm1(Ball(), tk, yk, [sigma], 6, 10.0, restarts=3, seed=seed,
                  train_kwargs=dict(n_adam=2000, lr=5e-3, n_lbfgs=1000),
                  model_kwargs=dict(weights=W)),
on data generated as in run_ball.make_data (K sorted uniform times in [0, T],
Gaussian noise of std sigma on h). uniform_s* uses `algorithm1_copy`, a copy of
dp.algorithm1 in which only the initial jump times differ.

Output (one JSON per job, written as soon as the job finishes):
    results/variants/<job>.json, results/variants/models/<job>.pt (returned model),
    results/variants/constraints_nominal.json, results/variants/summary.json (--summary)

Usage (inside bouncing_ball; every process is single-threaded):
    python3 ball_variants.py --list
    python3 ball_variants.py --worker               # run unclaimed jobs one by one (start 2 workers)
    python3 ball_variants.py --only nominal_rerun   # run the named jobs in this process
    python3 ball_variants.py --summary              # collect the JSONs into summary.json
    python3 ball_variants.py --selftest --out DIR   # checks of the data generator / algorithm copy
    python3 ball_variants.py --tiny --out DIR ...   # smoke test with tiny training budgets
"""
import os

for _var in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS",
             "VECLIB_MAXIMUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ.setdefault(_var, "1")

import argparse  # noqa: E402
import json  # noqa: E402
import platform  # noqa: E402
import subprocess  # noqa: E402
import sys  # noqa: E402
import time  # noqa: E402
import traceback  # noqa: E402
from pathlib import Path  # noqa: E402

import numpy as np  # noqa: E402
import scipy  # noqa: E402
import torch  # noqa: E402
from scipy.optimize import linear_sum_assignment  # noqa: E402

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import run_ball as rb  # noqa: E402  (puts the repository root on sys.path and imports dapinn)

dp = rb.dp
T, E_TRUE = rb.T, rb.E_TRUE                       # 2.5 s, 0.8
T_FINE = np.linspace(0, T, 2001)
H_EX, V_EX, TAUS = rb.exact(T_FINE)               # exact h, v and the 4 true impact times
SIGMA0, K0 = rb.SIGMA, rb.K                       # nominal noise 0.01 m, K = 50 samples
W0 = tuple(rb.WEIGHTS)                            # (10, 10, 10)
J_MAX, TOL, RESTARTS = 6, 10.0, 3                 # as run_ball.main
JITTER, MIN_POINTS = 0.02, 4                      # defaults of dp.algorithm1
TRAIN = dict(n_adam=2000, lr=5e-3, n_lbfgs=1000)  # as run_ball.main
E_BOUNDS = (rb.Ball.theta_spec["e"][1], rb.Ball.theta_spec["e"][2])   # (0.3, 1.0)
OUT_DEFAULT = HERE / "results" / "variants"
PAPER_JSON = HERE / "results" / "ball_paper.json"

# Settings that --tiny overrides (smoke tests only).
CFG = dict(train=dict(TRAIN), j_max=J_MAX, spurious_J=(4, 5, 6), tiny=False)


# ---------------------------------------------------------------------------
# Jobs
# ---------------------------------------------------------------------------
def _alg1(seed, sigma=SIGMA0, K=K0, weights=W0, init="dp"):
    return dict(kind="alg1", seed=seed, sigma=sigma, K=K, weights=list(weights), init=init)


JOBS = {"dp_init": dict(kind="dp_init"),
        "nominal_rerun": _alg1(0),
        "spurious_s0": dict(kind="spurious", seed=0)}
for _s in (0, 1, 2):
    JOBS[f"uniform_s{_s}"] = _alg1(_s, init="uniform")
for _s in (0, 1, 2):
    JOBS[f"K25_s{_s}"] = _alg1(_s, K=25)
JOBS["lam100_s0"] = _alg1(0, weights=(100.0, 100.0, 100.0))
for _s in (0, 1, 2):
    JOBS[f"noise2_s{_s}"] = _alg1(_s, sigma=0.02)
JOBS["lam1_s0"] = _alg1(0, weights=(1.0, 1.0, 1.0))
for _s in (0, 1, 2):
    JOBS[f"noise5_s{_s}"] = _alg1(_s, sigma=0.05)
JOB_ORDER = list(JOBS)          # the order in which workers claim jobs


# ---------------------------------------------------------------------------
# Data and initial jump times
# ---------------------------------------------------------------------------
def make_data(seed, K=K0, sigma=SIGMA0):
    """run_ball.make_data with K and sigma as arguments (same random stream)."""
    rng = np.random.default_rng(seed)
    tk = np.sort(rng.uniform(0, T, K))
    hk, _, _ = rb.exact(tk)
    return tk, (hk + rng.normal(0, sigma, K)).reshape(-1, 1)


def base_init(tk, yk, y_scale, J, init):
    """Unperturbed initial jump times: DP segmentation (paper) or evenly spaced."""
    if init == "uniform":
        return T * np.arange(1, J + 1) / (J + 1)
    return dp.segment_init(tk, yk, y_scale, J, min_points=MIN_POINTS)


def start_times(base, J, seed, c, r):
    """Initial jump times passed to set_jump_times by restart r of candidate c (as dp.algorithm1)."""
    rng = np.random.default_rng(seed + 1000 * J + 100 * c + r)
    return base + (JITTER * T * rng.standard_normal(J) if r else 0.0)


def realized_jump_times(taus):
    """The jump times that dp.set_jump_times writes into a model (sorted, clipped, minimum gap)."""
    taus = np.clip(np.sort(np.asarray(taus, dtype=float)), 1e-3 * T, (1 - 1e-3) * T)
    delta = np.maximum(np.diff(np.concatenate([[0.0], taus, [T]])), 1e-3 * T)
    return np.cumsum(T * delta / delta.sum())[:-1]


# ---------------------------------------------------------------------------
# Algorithm 1 with another initialization (copy of dp.algorithm1)
# ---------------------------------------------------------------------------
def algorithm1_copy(family, t_data, y_data, y_scale, J_max, tol, restarts=3, seed=0,
                    train_kwargs=None, model_kwargs=None, jitter=0.02, min_points=4, verbose=True,
                    init="uniform"):
    """dp.algorithm1, copied line by line; the ONLY change is the initial jump times:
    init = 'uniform': tau_j = T j / (J + 1), j = 1..J (evenly spaced);
    init = 'dp'     : dp.segment_init, i.e. identical to dp.algorithm1 (used to test this copy).
    Restarts r >= 1 still perturb the initial jump times by N(0, (jitter T)^2)."""
    train_kwargs = train_kwargs or {}
    model_kwargs = model_kwargs or {}
    record, best_overall = [], None
    for J in range(J_max + 1):
        best_J = None
        if init == "uniform":
            tau_init = family.T * np.arange(1, J + 1) / (J + 1)
        else:
            tau_init = dp.segment_init(t_data, y_data, y_scale, J, min_points=min_points)
        for c, (sigma0, guard_seq) in enumerate(family.candidates(J)):
            for r in range(restarts):
                t0 = time.perf_counter()
                model = dp.DAPINN(family, sigma0, guard_seq, t_data, y_data, y_scale,
                                  seed=seed + 1000 * J + 100 * c + r, **model_kwargs)
                rng = np.random.default_rng(seed + 1000 * J + 100 * c + r)
                dp.set_jump_times(model, tau_init + (jitter * family.T * rng.standard_normal(J) if r else 0.0))
                loss, terms = dp.train(model, **train_kwargs)
                entry = dict(J=J, sigma0=sigma0, guards=list(guard_seq), restart=r, loss=loss,
                             terms=terms, theta=model.theta_values(),
                             jump_times=model.jump_times().detach().numpy()[1:J + 1].tolist(),
                             seconds=time.perf_counter() - t0)
                record.append(entry)
                if verbose:
                    print(f"J = {J}  {sigma0}" + "".join(f" -{i}-> " for i in guard_seq) +
                          f"  restart {r}: loss {loss:.3e} ({entry['seconds']:.0f} s)", flush=True)
                if best_J is None or loss < best_J[0]:
                    best_J = (loss, model, entry)
        if best_overall is None or best_J[0] < best_overall[0]:
            best_overall = best_J
        if best_J[0] < tol:
            if verbose:
                print(f"Algorithm 1 stops at J = {J}: loss {best_J[0]:.3e} < tol {tol:.1e}", flush=True)
            return best_J[1], record
    if verbose:
        print(f"no candidate reached tol {tol:.1e}; returning the smallest loss {best_overall[0]:.3e}", flush=True)
    return best_overall[1], record


# ---------------------------------------------------------------------------
# Metrics
# ---------------------------------------------------------------------------
def match_impacts(tau_hat):
    """Optimal one-to-one assignment (min total |difference|) of trained jump times to the
    true impacts; trained jumps left over are 'extra', true impacts left over are 'missed'."""
    tau_hat = np.asarray(tau_hat, dtype=float)
    out = dict(matched=[], extra=[], missed=[])
    if len(tau_hat):
        C = np.abs(tau_hat[:, None] - TAUS[None, :])
        rows, cols = linear_sum_assignment(C)
        pairs = dict(zip(rows.tolist(), cols.tolist()))
    else:
        pairs = {}
    for i in range(len(tau_hat)):
        if i in pairs:
            k = pairs[i]
            out["matched"].append(dict(jump=i + 1, tau=float(tau_hat[i]), true_impact=k + 1,
                                       true_tau=float(TAUS[k]), error_ms=1e3 * float(abs(tau_hat[i] - TAUS[k]))))
        else:
            k = int(np.argmin(np.abs(TAUS - tau_hat[i])))
            out["extra"].append(dict(jump=i + 1, tau=float(tau_hat[i]), nearest_true_impact=k + 1,
                                     distance_to_nearest_true_ms=1e3 * float(abs(tau_hat[i] - TAUS[k]))))
    out["missed"] = [dict(true_impact=k + 1, true_tau=float(TAUS[k]))
                     for k in range(len(TAUS)) if k not in set(pairs.values())]
    out["matched_max_error_ms"] = max((m["error_ms"] for m in out["matched"]), default=None)
    return out


def constraint_report(model):
    """Violations of (P1)-(P4) and of theta in Theta at a trained model (ball family).

    jumps : h(tau_j^-) in mm (guard, ideally 0); reset residuals h^+ - h^- (mm) and
            v^+ + e_hat v^- (mm/s); the states before and after each jump.
    pieces: min of h over each piece on 2001 evenly spaced s in [0, 1] (flow condition h >= 0),
            in mm; the flow residual (xi' - f) / rate_scale on the 64 collocation points
            (RMS and max per component, dimensionless = units of the tolerance, and in
            physical units m/s and m/s^2).
    """
    fam = model.family
    J = model.J
    theta = model.theta()
    e_hat = float(theta["e"].detach())
    tau = model.jump_times().detach()
    delta = model.deltas().detach()
    rate = model.rate_scale
    one, zero = torch.ones(1, 1), torch.zeros(1, 1)
    jumps = []
    with torch.no_grad():
        for j in range(1, J + 1):
            xm = model.piece(j - 1, one)[0].numpy()
            xp = model.piece(j, zero)[0].numpy()
            jumps.append(dict(jump=j, tau=float(tau[j]),
                              h_minus_mm=1e3 * float(xm[0]), v_minus=float(xm[1]),
                              h_plus_mm=1e3 * float(xp[0]), v_plus=float(xp[1]),
                              reset_h_residual_mm=1e3 * float(xp[0] - xm[0]),
                              reset_v_residual_mm_s=1e3 * float(xp[1] + e_hat * xm[1])))
    s_fine = torch.linspace(0.0, 1.0, 2001, dtype=torch.float64).reshape(-1, 1)
    pieces, ms_weighted = [], np.zeros(fam.n_state)
    for j in range(J + 1):
        with torch.no_grad():
            xi = model.piece(j, s_fine).numpy()
        k = int(np.argmin(xi[:, 0]))
        xi_c, dxi_ds = model.piece(j, model.s_colloc, derivative=True)
        t_c = tau[j] + model.s_colloc[:, 0] * delta[j]
        r = ((dxi_ds / delta[j] - fam.f(model.modes[j], xi_c, t_c, theta)) / rate).detach().numpy()
        ms = (r ** 2).mean(0)
        ms_weighted += float(delta[j]) / T * ms
        pieces.append(dict(piece=j, t_start=float(tau[j]), t_end=float(tau[j + 1]), length=float(delta[j]),
                           h_start_mm=1e3 * float(xi[0, 0]), h_end_mm=1e3 * float(xi[-1, 0]),
                           h_min_mm=1e3 * float(xi[k, 0]), t_of_h_min=float(tau[j] + s_fine[k, 0] * delta[j]),
                           h_min_colloc_mm=1e3 * float(xi_c[:, 0].detach().min()),
                           flow_rms_rel=np.sqrt(ms).tolist(), flow_max_abs_rel=np.abs(r).max(0).tolist(),
                           flow_rms_phys=(np.sqrt(ms) * rate.numpy()).tolist()))
    terms = {k: float(v.detach()) for k, v in model.loss_terms().items()}
    return dict(
        units=dict(h="mm", v="m/s", reset_v_residual="mm/s",
                   flow_rms_rel="RMS of (xi' - f)/rate_scale per component (h, v), dimensionless",
                   flow_rms_phys="the same in m/s (h component) and m/s^2 (v component)"),
        tolerances=dict(guard_mm=1e3 * fam.guard_scale["impact"],
                        reset_mm_and_mm_s=(1e3 * np.asarray(fam.reset_scale)).tolist(),
                        rate_scale=rate.numpy().tolist()),
        e_hat=e_hat, e_bounds=list(E_BOUNDS), e_inside_bounds=bool(E_BOUNDS[0] < e_hat < E_BOUNDS[1]),
        e_parameterization="e = 0.3 + 0.7 * sigmoid(theta_raw); theta_raw = %.6g" % float(model.theta_raw[0]),
        jumps=jumps, pieces=pieces,
        max_abs_guard_mm=max((abs(d["h_minus_mm"]) for d in jumps), default=None),
        max_abs_reset_h_mm=max((abs(d["reset_h_residual_mm"]) for d in jumps), default=None),
        max_abs_reset_v_mm_s=max((abs(d["reset_v_residual_mm_s"]) for d in jumps), default=None),
        min_h_mm=min(p["h_min_mm"] for p in pieces),
        flow_rms_rel_time_weighted=np.sqrt(ms_weighted).tolist(),
        flow_term_check=dict(sum_time_weighted_ms=float(ms_weighted.sum()), loss_term_flow=terms["flow"]),
        loss_terms=terms)


def evaluate(model, record):
    """The metrics of run_ball.main for the model returned by Algorithm 1."""
    xi, _ = model.trajectory(T_FINE)
    tau_hat = model.jump_times().detach().numpy()[1:model.J + 1]
    e = model.theta_values()["e"]
    err = 1e3 * np.abs(tau_hat - TAUS) if model.J == len(TAUS) else None
    best = min((r for r in record if r["J"] == model.J), key=lambda r: r["loss"])
    total, _ = model.loss()
    return dict(J=model.J, jump_times=tau_hat.tolist(),
                jump_time_error_ms=None if err is None else err.tolist(),
                max_jump_time_error_ms=None if err is None else float(err.max()),
                impact_matching=match_impacts(tau_hat),
                e=e, e_rel_error_pct=100 * abs(e - E_TRUE) / E_TRUE,
                rel_l2_h=rb.rel_l2(xi[:, 0], H_EX), rel_l2_v=rb.rel_l2(xi[:, 1], V_EX),
                loss_by_J={str(J): min(r["loss"] for r in record if r["J"] == J)
                           for J in sorted({r["J"] for r in record})},
                returned_loss=best["loss"], returned_loss_recomputed=float(total.detach()),
                returned_restart=best["restart"], final_terms=best["terms"])


def environment():
    out = dict(dp.environment(), scipy=scipy.__version__, platform=platform.platform(),
               torch_threads=torch.get_num_threads())
    try:
        out["cpu"] = subprocess.run(["sysctl", "-n", "machdep.cpu.brand_string"], capture_output=True,
                                    text=True, timeout=5).stdout.strip()
    except Exception:  # noqa: BLE001
        out["cpu"] = platform.processor()
    return out


def _jsonable(o):
    if isinstance(o, np.bool_):
        return bool(o)
    if isinstance(o, np.integer):
        return int(o)
    if isinstance(o, np.floating):
        return float(o)
    if isinstance(o, np.ndarray):
        return o.tolist()
    if isinstance(o, torch.Tensor):
        return o.detach().cpu().numpy().tolist()
    raise TypeError(f"not JSON serializable: {type(o)}")


def write_json(path, obj):
    path = Path(path)
    tmp = path.with_name(path.name + ".tmp")
    with open(tmp, "w") as f:
        json.dump(obj, f, indent=1, default=_jsonable)
    os.replace(tmp, path)


# ---------------------------------------------------------------------------
# Job implementations
# ---------------------------------------------------------------------------
def job_alg1(name, spec, out_dir):
    seed, sigma, K, init = spec["seed"], spec["sigma"], spec["K"], spec["init"]
    W = tuple(spec["weights"])
    tk, yk = make_data(seed, K, sigma)
    fam = rb.Ball()
    kw = dict(restarts=RESTARTS, seed=seed, train_kwargs=dict(CFG["train"]), model_kwargs=dict(weights=W))
    t0 = time.perf_counter()
    if init == "dp":
        model, record = dp.algorithm1(fam, tk, yk, [sigma], CFG["j_max"], TOL, **kw)
    else:
        model, record = algorithm1_copy(fam, tk, yk, [sigma], CFG["j_max"], TOL, init=init, **kw)
    secs = time.perf_counter() - t0
    res = dict(settings=dict(seed=seed, sigma=sigma, K=K, weights=list(W), init=init, y_scale=[sigma],
                             J_max=CFG["j_max"], tol=TOL, restarts=RESTARTS, jitter=JITTER,
                             min_points=MIN_POINTS, train=CFG["train"]),
               true_jump_times=TAUS.tolist(), seconds=secs)
    res.update(evaluate(model, record))
    # initial jump times (before training) for each J tried; errors before/after training at J = 4
    init_by_J = {}
    for J in sorted({r["J"] for r in record}):
        base = base_init(tk, yk, [sigma], J, init)
        init_by_J[str(J)] = dict(
            base=base.tolist(),
            realized_by_restart=[realized_jump_times(start_times(base, J, seed, 0, r)).tolist()
                                 for r in range(RESTARTS)],
            dp_infeasible=bool(init == "dp" and K < MIN_POINTS * (J + 1)))
    res["init_by_J"] = init_by_J
    if str(len(TAUS)) in init_by_J:
        Jt = len(TAUS)
        res["before_after_J4"] = [
            dict(restart=r["restart"], loss=r["loss"], e=r["theta"]["e"],
                 init_error_ms=(1e3 * np.abs(np.asarray(init_by_J[str(Jt)]["realized_by_restart"][r["restart"]])
                                             - TAUS)).tolist(),
                 trained_error_ms=(1e3 * np.abs(np.asarray(r["jump_times"]) - TAUS)).tolist())
            for r in record if r["J"] == Jt]
    res["constraints"] = constraint_report(model)
    res["record"] = record
    res["data"] = dict(tk=tk.tolist(), yk=yk[:, 0].tolist())
    (out_dir / "models").mkdir(exist_ok=True)
    torch.save(dict(state_dict=model.state_dict(), J=model.J, guard_seq=list(model.guard_seq),
                    sigma0=model.modes[0], settings=res["settings"]), out_dir / "models" / f"{name}.pt")
    if name == "nominal_rerun" and PAPER_JSON.exists():
        paper = json.load(open(PAPER_JSON))["runs"][0]
        keys = ("J", "jump_times", "jump_time_error_ms", "e", "e_rel_error_pct", "rel_l2_h", "rel_l2_v",
                "loss_by_J", "final_terms", "seconds")
        res["paper_seed0"] = {k: paper[k] for k in keys}
        res["paper_vs_rerun_record"] = [
            dict(J=a["J"], restart=a["restart"], loss_paper=a["loss"], loss_rerun=b["loss"],
                 identical=bool(a["loss"] == b["loss"]), e_paper=a["theta"]["e"], e_rerun=b["theta"]["e"])
            for a, b in zip(paper["record"], record) if (a["J"], a["restart"]) == (b["J"], b["restart"])]
    return res


def job_spurious(name, spec, out_dir):
    """Train the J = 4, 5, 6 candidates on the nominal data with the seeding and initialization
    rules of dp.algorithm1 (seed + 1000 J + 100 c + r; DP init, + N(0, (0.02 T)^2) for r >= 1)."""
    seed = spec["seed"]
    tk, yk = make_data(seed)
    fam = rb.Ball()
    cands, best = [], {}
    for J in CFG["spurious_J"]:
        base = dp.segment_init(tk, yk, [SIGMA0], J, min_points=MIN_POINTS)
        for c, (sigma0, guard_seq) in enumerate(fam.candidates(J)):
            for r in range(RESTARTS):
                t0 = time.perf_counter()
                mseed = seed + 1000 * J + 100 * c + r
                model = dp.DAPINN(fam, sigma0, guard_seq, tk, yk, [SIGMA0], seed=mseed, weights=W0)
                start = start_times(base, J, seed, c, r)
                dp.set_jump_times(model, start)
                start_real = model.jump_times().detach().numpy()[1:J + 1].copy()
                loss, terms = dp.train(model, **CFG["train"])
                secs = time.perf_counter() - t0
                xi, _ = model.trajectory(T_FINE)
                tau_hat = model.jump_times().detach().numpy()[1:J + 1]
                e = model.theta_values()["e"]
                entry = dict(J=J, candidate=c, restart=r, model_seed=mseed, loss=loss, terms=terms, e=e,
                             e_rel_error_pct=100 * abs(e - E_TRUE) / E_TRUE,
                             start_jump_times=start_real.tolist(), jump_times=tau_hat.tolist(),
                             piece_lengths=model.deltas().detach().numpy().tolist(),
                             impact_matching=match_impacts(tau_hat),
                             rel_l2_h=rb.rel_l2(xi[:, 0], H_EX), rel_l2_v=rb.rel_l2(xi[:, 1], V_EX),
                             constraints=constraint_report(model), seconds=secs)
                cands.append(entry)
                print(f"[spurious] J = {J} restart {r}: loss {loss:.4e}, e = {e:.5f}, "
                      f"taus = {np.round(tau_hat, 4).tolist()} ({secs:.0f} s)", flush=True)
                if J not in best or loss < best[J]["loss"]:
                    best[J] = entry
    summary = {str(J): dict(best_loss=b["loss"], best_restart=b["restart"], e=b["e"],
                            e_rel_error_pct=b["e_rel_error_pct"], jump_times=b["jump_times"],
                            piece_lengths=b["piece_lengths"], terms=b["terms"],
                            extra_jumps=b["impact_matching"]["extra"],
                            matched_max_error_ms=b["impact_matching"]["matched_max_error_ms"],
                            rel_l2_h=b["rel_l2_h"], rel_l2_v=b["rel_l2_v"],
                            losses_all_restarts=[x["loss"] for x in cands if x["J"] == J])
               for J, b in best.items()}
    return dict(settings=dict(seed=seed, sigma=SIGMA0, K=K0, weights=list(W0), J=list(CFG["spurious_J"]),
                              restarts=RESTARTS, jitter=JITTER, min_points=MIN_POINTS, train=CFG["train"]),
                true_jump_times=TAUS.tolist(), best_by_J=summary, candidates=cands)


def job_dp_init(name, spec, out_dir):
    """(b) The dynamic-programming initialization alone (J = 4) vs. the true impacts."""
    paper = json.load(open(PAPER_JSON)) if PAPER_JSON.exists() else None
    rows = []
    for i, seed in enumerate((0, 1, 2)):
        tk, yk = make_data(seed)
        tk_rb, yk_rb = rb.make_data(seed)
        tau0 = dp.segment_init(tk, yk, [SIGMA0], 4, min_points=MIN_POINTS)
        err = 1e3 * np.abs(tau0 - TAUS)
        idx = np.clip(np.searchsorted(tk, TAUS), 1, len(tk) - 1)      # tk[idx-1] < tau <= tk[idx]
        row = dict(seed=seed, data_equal_to_run_ball=bool(np.array_equal(tk, tk_rb) and np.array_equal(yk, yk_rb)),
                   tau_init=tau0.tolist(), init_error_ms=err.tolist(), init_max_error_ms=float(err.max()),
                   bracketing_sample_gap_ms=(1e3 * (tk[idx] - tk[idx - 1])).tolist(),
                   bracketing_midpoint_error_ms=(1e3 * np.abs(0.5 * (tk[idx] + tk[idx - 1]) - TAUS)).tolist())
        if paper is not None:
            pr = paper["runs"][i]
            assert pr["seed"] == seed
            row.update(trained_error_ms_paper=pr["jump_time_error_ms"],
                       trained_max_error_ms_paper=float(max(pr["jump_time_error_ms"])),
                       ratio_init_max_to_trained_max=float(err.max() / max(pr["jump_time_error_ms"])))
        rows.append(row)
    others = []
    for sigma, K in ((0.02, K0), (0.05, K0), (SIGMA0, 25)):
        for seed in (0, 1, 2):
            tk, yk = make_data(seed, K, sigma)
            tau0 = dp.segment_init(tk, yk, [sigma], 4, min_points=MIN_POINTS)
            err = 1e3 * np.abs(tau0 - TAUS)
            others.append(dict(sigma=sigma, K=K, seed=seed, tau_init=tau0.tolist(), init_error_ms=err.tolist(),
                               init_max_error_ms=float(err.max())))
    return dict(true_jump_times=TAUS.tolist(), nominal=rows, other_datasets=others,
                note="breaks are placed midway between two consecutive samples (dp.segment_init); "
                     "bracketing_* give the sampling gap around each true impact")


# ---------------------------------------------------------------------------
# Running jobs
# ---------------------------------------------------------------------------
def run_job(name, out_dir):
    spec = JOBS[name]
    print(f"[{time.strftime('%H:%M:%S')}] start {name} (pid {os.getpid()}): {spec}", flush=True)
    t0 = time.perf_counter()
    try:
        fn = dict(alg1=job_alg1, spurious=job_spurious, dp_init=job_dp_init)[spec["kind"]]
        res = fn(name, spec, out_dir)
        res = dict(name=name, kind=spec["kind"], spec=spec, tiny=CFG["tiny"], environment=environment(),
                   job_seconds=time.perf_counter() - t0, finished=time.strftime("%Y-%m-%d %H:%M:%S"), **res)
        write_json(out_dir / f"{name}.json", res)
        if name == "nominal_rerun":
            write_json(out_dir / "constraints_nominal.json",
                       dict(source="nominal_rerun (model returned by Algorithm 1, sigma = 0.01, K = 50, seed 0)",
                            J=res["J"], e=res["e"], tiny=CFG["tiny"], constraints=res["constraints"]))
        print(f"[{time.strftime('%H:%M:%S')}] done {name} in {time.perf_counter() - t0:.0f} s", flush=True)
        return True
    except Exception:  # noqa: BLE001
        tb = traceback.format_exc()
        print(tb, flush=True)
        write_json(out_dir / f"{name}.error.json", dict(name=name, traceback=tb))
        return False


def worker(names, out_dir):
    claims = out_dir / ".claims"
    claims.mkdir(parents=True, exist_ok=True)
    for name in names:
        if (out_dir / f"{name}.json").exists() or (out_dir / f"{name}.error.json").exists():
            continue
        try:
            fd = os.open(claims / f"{name}.claim", os.O_CREAT | os.O_EXCL | os.O_WRONLY)
        except FileExistsError:
            continue
        os.write(fd, f"{os.getpid()} {time.ctime()}\n".encode())
        os.close(fd)
        if run_job(name, out_dir):
            (claims / f"{name}.claim").unlink()
    print(f"[{time.strftime('%H:%M:%S')}] worker {os.getpid()} finished", flush=True)


# ---------------------------------------------------------------------------
# Summary
# ---------------------------------------------------------------------------
def summarize(out_dir):
    rows, groups = [], {}
    for name in JOB_ORDER:
        path = out_dir / f"{name}.json"
        if not path.exists() or JOBS[name]["kind"] != "alg1":
            continue
        d = json.load(open(path))
        c = d["constraints"]
        row = dict(name=name, J=d["J"], loss_by_J=d["loss_by_J"], e=d["e"], e_rel_error_pct=d["e_rel_error_pct"],
                   jump_time_error_ms=d["jump_time_error_ms"], max_jump_time_error_ms=d["max_jump_time_error_ms"],
                   rel_l2_h=d["rel_l2_h"], rel_l2_v=d["rel_l2_v"], seconds=d["seconds"],
                   init_J4_error_ms=(d["before_after_J4"][0]["init_error_ms"] if d.get("before_after_J4") else None),
                   max_abs_guard_mm=c["max_abs_guard_mm"], max_abs_reset_h_mm=c["max_abs_reset_h_mm"],
                   max_abs_reset_v_mm_s=c["max_abs_reset_v_mm_s"], min_h_mm=c["min_h_mm"],
                   flow_rms_rel_time_weighted=c["flow_rms_rel_time_weighted"])
        rows.append(row)
        groups.setdefault(name.rsplit("_s", 1)[0], []).append(row)

    def ms(vals):
        vals = [v for v in vals if v is not None]
        return [float(np.mean(vals)), float(np.std(vals)), len(vals)] if vals else None

    stats = {g: dict(J=[r["J"] for r in rs], e=ms([r["e"] for r in rs]),
                     e_rel_error_pct=ms([r["e_rel_error_pct"] for r in rs]),
                     max_jump_time_error_ms=ms([r["max_jump_time_error_ms"] for r in rs]),
                     rel_l2_h=ms([r["rel_l2_h"] for r in rs]), rel_l2_v=ms([r["rel_l2_v"] for r in rs]),
                     seconds=ms([r["seconds"] for r in rs]))
             for g, rs in groups.items()}
    out = dict(note="mean, std (ddof=0), n over seeds", runs=rows, groups=stats)
    for extra in ("dp_init", "spurious_s0"):
        if (out_dir / f"{extra}.json").exists():
            d = json.load(open(out_dir / f"{extra}.json"))
            out[extra] = d["nominal"] if extra == "dp_init" else d["best_by_J"]
    if (out_dir / "constraints_nominal.json").exists():
        out["constraints_nominal"] = json.load(open(out_dir / "constraints_nominal.json"))
    write_json(out_dir / "summary.json", out)
    for r in rows:
        print(f"{r['name']:14s} J={r['J']}  e={r['e']:.5f} ({r['e_rel_error_pct']:.4g}%)  "
              f"max tau err={r['max_jump_time_error_ms']}  relL2 h={r['rel_l2_h']:.4g} v={r['rel_l2_v']:.4g}  "
              f"{r['seconds']:.0f} s  loss_by_J={ {k: float('%.4g' % v) for k, v in r['loss_by_J'].items()} }")
    print(json.dumps(stats, indent=1))


# ---------------------------------------------------------------------------
# Self-test (tiny budgets): data generator, the algorithm copy, realized_jump_times
# ---------------------------------------------------------------------------
def selftest():
    ok = True
    for seed in (0, 1, 2):
        a, b = make_data(seed), rb.make_data(seed)
        same = np.array_equal(a[0], b[0]) and np.array_equal(a[1], b[1])
        print(f"make_data({seed}) == run_ball.make_data({seed}): {same}")
        ok &= same
    tk, yk = make_data(0)
    kw = dict(restarts=2, seed=0, train_kwargs=dict(n_adam=15, lr=5e-3, n_lbfgs=5),
              model_kwargs=dict(weights=W0), verbose=False)
    _, rec_dp = dp.algorithm1(rb.Ball(), tk, yk, [SIGMA0], 2, 1e-30, **kw)
    _, rec_cp = algorithm1_copy(rb.Ball(), tk, yk, [SIGMA0], 2, 1e-30, init="dp", **kw)
    same = [x["loss"] == y["loss"] and x["jump_times"] == y["jump_times"] for x, y in zip(rec_dp, rec_cp)]
    print(f"algorithm1_copy(init='dp') reproduces dp.algorithm1 ({len(same)} candidates): {all(same)}")
    ok &= all(same) and len(rec_dp) == len(rec_cp)
    for J in (1, 4, 6):
        base = dp.segment_init(tk, yk, [SIGMA0], J, min_points=MIN_POINTS)
        for r in range(3):
            st = start_times(base, J, 0, 0, r)
            model = dp.DAPINN(rb.Ball(), "flight", ("impact",) * J, tk, yk, [SIGMA0], seed=0)
            dp.set_jump_times(model, st)
            diff = np.max(np.abs(model.jump_times().detach().numpy()[1:J + 1] - realized_jump_times(st)))
            ok &= diff < 1e-12
            print(f"realized_jump_times J={J} r={r}: max diff {diff:.2e}")
    u = T * np.arange(1, 5) / 5
    print("uniform init for J = 4:", u.tolist())
    print("SELFTEST", "PASSED" if ok else "FAILED")
    return ok


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--list", action="store_true", help="list the jobs")
    ap.add_argument("--worker", action="store_true", help="claim and run unfinished jobs one at a time")
    ap.add_argument("--jobs", nargs="*", help="restrict --worker to these jobs")
    ap.add_argument("--only", nargs="*", help="run these jobs in this process (no claiming)")
    ap.add_argument("--summary", action="store_true", help="write summary.json from the job JSONs")
    ap.add_argument("--selftest", action="store_true")
    ap.add_argument("--tiny", action="store_true", help="tiny training budgets (smoke test); requires --out")
    ap.add_argument("--out", default=None, help=f"output folder (default {OUT_DEFAULT})")
    args = ap.parse_args()
    if args.tiny:
        if args.out is None:
            raise SystemExit("--tiny needs --out (never write smoke tests into results/variants)")
        CFG.update(train=dict(n_adam=20, lr=5e-3, n_lbfgs=5), j_max=2, tiny=True)
    out_dir = Path(args.out) if args.out else OUT_DEFAULT
    if args.list:
        for name in JOB_ORDER:
            print(f"{name:14s} {JOBS[name]}")
        return
    if args.selftest:
        sys.exit(0 if selftest() else 1)
    out_dir.mkdir(parents=True, exist_ok=True)
    if args.summary:
        summarize(out_dir)
        return
    if args.only:
        bad = [n for n in args.only if n not in JOBS]
        if bad:
            raise SystemExit(f"unknown jobs {bad}; see --list")
        for name in args.only:
            run_job(name, out_dir)
        return
    if args.worker:
        names = args.jobs or JOB_ORDER
        bad = [n for n in names if n not in JOBS]
        if bad:
            raise SystemExit(f"unknown jobs {bad}; see --list")
        worker([n for n in JOB_ORDER if n in names], out_dir)
        return
    ap.print_help()


if __name__ == "__main__":
    main()
