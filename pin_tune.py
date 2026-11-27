"""pin_tune.py -- training configurations for the pin extraction (pin_model.py).

One run = one candidate of Algorithm 1 for the MuJoCo pin: the seed-0 data
(pin_model.measurements), the family PinExtraction in the units of the configuration, a
HybridPINN for the guard sequence of the configuration (default: the true one, J = 8) with
mu trainable from the centre of the box (0.5, 0.35), the initial jump times of Algorithm 1
(segment_init_fast on the data) and the training of hpinn.train with the budget of the
configuration.  The loss, its weights, the defect and the acceptance test are those of the
paper (config.py, pin_model.model_kwargs); only problem-specific settings vary: the units
(ell, v_ref, F_ref, t_unit), the networks (width, depth), the collocation points per
interval (n_colloc), the optimizer budget and learning rates, and the initialization.

Recorded (one JSON per configuration, and the final state_dict, in OUT):
  * every 2500 loss evaluations (train's callback; training is never stopped early): the
    defect components, rms/noise, the loss terms, mu, the jump times, the flow residual
    integral of every interval;
  * at the end: the defect, accept(), mu and its relative errors, the jump-time errors
    against the events of the data's source, the relative L2 errors of delta and v against
    the noise-free truth, residuals_by_interval, the wall time and the number of
    evaluations.

Configuration keys (CONFIGS; BASE gives the defaults = the ball's settings of config.py):
  ell, v_ref, F_ref, t_unit        units of PinExtraction
  width, depth, n_colloc           networks and collocation points per flow interval
  n_adam, lr, lr_final, n_lbfgs, n_lbfgs_fixed     hpinn.train
  init        None: Xavier weights, zero biases (hpinn.BatchedMLP);
              'v0': in addition, the output-layer weights and bias of the velocity output
              of every network are zero (v = 0 at the start, as in a stick);
              'lsq': 'v0', and the output layer of the deflection output of every network
              is a least-squares fit to the data on its initial interval (initialize)
  lr_tau_factor   in the Adam stage, the jump-time parameters (alpha) are trained with the
              learning rate lr * lr_tau_factor (default 1: hpinn.train unchanged; see
              tau_lr_factor); the L-BFGS stages are not affected
  restart     0: Algorithm 1's first initialization (segment_init_fast, model seed 0);
              r >= 1: jump times perturbed by N(0, jitter^2) (numpy default_rng(r)) and
              model seed r
  jitter      standard deviation of the perturbation of restart >= 1 [s] (2 ms)
  noise_seed  noise realization of the data (pin_model.measurements(noise_seed))
  data        'mujoco': the MuJoCo deflection; 'model': the reference solution of the model
              at mu_data, sampled like the data with the same noise draw, with its own events
  mu_data     mu of the model data (data = 'model')
  guards      'true' (b a b a b a b x, J = 8), 'arrest8' (b a b a b a b a: J = 8 ending in
              an arrest instead of the exit), 'j7' (b a b a b a b, J = 7)

Usage (from the code directory):
    KMP_DUPLICATE_LIB_OK=TRUE python3 pin_tune.py --list
    KMP_DUPLICATE_LIB_OK=TRUE python3 pin_tune.py L-v0          # one configuration, one thread
    KMP_DUPLICATE_LIB_OK=TRUE python3 pin_tune.py --report L L-v0 ...   # table from the JSONs
"""
from __future__ import annotations

import os

os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")

import argparse
import json
import math
import sys
import time

import numpy as np
import torch

import config as cf          # settings of the method; one torch thread, float64
import hpinn as hp
import pin_model as pm

torch.set_num_threads(1)

OUT = os.environ.get("PIN_TUNE_OUT", "/private/tmp/claude-501/-Users-shivanshutripathi-Dyassembly-robotics-LCSS-new/"
                                     "e5fd39bb-fd33-4aef-958f-f6b6cc1f48d1/scratchpad/pin/tune")
CHECK_EVERY = 2500
MU_INIT = (0.5, 0.35)        # centre of the box M
GUARDS = {"true": pm.TRUE_GUARDS,
          "arrest8": ("breakaway", "arrest") * 4,
          "j7": ("breakaway", "arrest") * 3 + ("breakaway",)}

BASE = dict(ell=0.01, v_ref=1.0, F_ref=10.0, t_unit=1.0,
            width=cf.WIDTH, depth=cf.DEPTH, n_colloc=cf.N_COLLOC,
            n_adam=3000, lr=5e-3, lr_final=1e-4, n_lbfgs=2000, n_lbfgs_fixed=1000,
            init=None, lr_tau_factor=1.0, restart=0, jitter=2e-3, noise_seed=0, data="mujoco",
            mu_data=(0.4515, 0.30), guards="true")
LONG = dict(n_adam=20000, lr=5e-3, lr_final=1e-4, n_lbfgs=15000, n_lbfgs_fixed=5000)

CONFIGS = {
    # round 1: the long budget, one change at a time
    "L": dict(LONG),
    "L-c256": dict(LONG, n_colloc=256),
    "L-v01": dict(LONG, v_ref=0.1),
    "L-v0": dict(LONG, init="v0"),
    "L-w64": dict(LONG, width=64, depth=3),
    "L-lr": dict(LONG, lr=1e-2, lr_final=1e-5),
    "L-v01t": dict(LONG, v_ref=0.1, t_unit=0.1),
}


def config(name):
    """The full configuration dict of a named configuration (BASE updated with CONFIGS[name])."""
    if name not in CONFIGS:
        raise KeyError(f"unknown configuration {name!r}; known: {', '.join(CONFIGS)}")
    c = dict(BASE)
    c.update(CONFIGS[name])
    return c


# =============================================================================
# Building blocks
# =============================================================================
def build_data(c, fam):
    """The data of configuration c: (meas-like dict with t, y [m], noise, truth, events, mu_true).

    'mujoco': pin_model.measurements(noise_seed).  'model': the reference solution of the
    model at mu_data on the 4 kHz grid, its deflection sampled at the data times with the
    same noise draw as measurements(noise_seed), and its own events."""
    meas = pm.measurements(seed=c["noise_seed"])
    if c["data"] == "mujoco":
        return dict(meas, mu_true=tuple(pm.MU_TRUE))
    if c["data"] != "model":
        raise ValueError(f"unknown data {c['data']!r}")
    tr = meas["truth"]
    zeta = meas["y"][:, 0] - tr["delta"][::pm.EVERY]           # the noise draw of measurements()
    ref = pm.reference_solution(c["mu_data"], tr["t"], fam=fam)
    if np.isnan(ref["delta"]).any():
        raise RuntimeError("reference solution does not cover the window")
    truth = dict(tr, delta=ref["delta"], v=ref["v"], x=ref["x"], F=ref["F"], state=ref["mode_code"])
    y = (ref["delta"][::pm.EVERY] + zeta).reshape(-1, 1)
    return dict(meas, y=y, truth=truth, events=[(float(te), str(i)) for te, i in ref["events"]],
                mu_true=tuple(map(float, c["mu_data"])))


def hidden_features(net, S):
    """Last hidden layer of a BatchedMLP at normalized times S (P, N): (P, N, width)."""
    z = (2.0 * S - 1.0).unsqueeze(-1)
    for k in range(len(net.W) - 1):
        z = net.act(torch.baddbmm(net.b[k], z, net.W[k]))
    return z


def initialize(model, init, ridge=1e-6):
    """Initialization option of the configuration (applied after HybridPINN's own init and
    after the initial jump times are set).

    'v0'   the output-layer weights and bias of the velocity output (component 1) are zero
    'lsq'  in addition, the deflection output (component 0) of each network is fitted by
           least squares to the data on its initial interval: its output-layer weights and
           bias solve a ridge-regularized least-squares problem in the (random) features of
           the last hidden layer (ridge * number of samples on the diagonal)"""
    if init in (None, "none"):
        return
    if init not in ("v0", "lsq"):
        raise ValueError(f"unknown init {init!r}")
    with torch.no_grad():
        model.net.W[-1][:, :, 1] = 0.0
        model.net.b[-1][:, :, 1] = 0.0
        if init == "v0":
            return
        taus, deltas = model.taus(), model.deltas()
        jk = model.data_assignment(taus)
        scale0 = float(model.net.out_scale[0])
        for j in range(model.J + 1):
            m = jk == j
            n = int(m.sum())
            if n == 0:
                continue
            s = ((model.t_data[m] - taus[j]) / deltas[j]).view(1, -1)
            S = torch.zeros(model.J + 1, n)
            S[j] = s
            H = hidden_features(model.net, S)[j]                                    # (n, width)
            A = torch.cat([H, torch.ones(n, 1)], 1)
            y = model.y_data[m, 0] / scale0
            c = torch.linalg.solve(A.T @ A + ridge * n * torch.eye(A.shape[1]), A.T @ y)
            model.net.W[-1][j, :, 0] = c[:-1]
            model.net.b[-1][j, 0, 0] = c[-1]


def build(c):
    """(family, data, model, initial jump times [s]) for configuration c."""
    fam = pm.PinExtraction(ell=c["ell"], v_ref=c["v_ref"], F_ref=c["F_ref"], t_unit=c["t_unit"])
    data = build_data(c, fam)
    t_s, y_s, noise_s = fam.scaled_data(data)
    guard_seq = GUARDS[c["guards"]]
    J = len(guard_seq)
    tau0 = hp.segment_init_fast(t_s, y_s, J) * fam.t_unit                     # seconds
    r = int(c["restart"])
    if r:
        tau0 = tau0 + c["jitter"] * np.random.default_rng(r).standard_normal(J)
    model = hp.HybridPINN(fam, guard_seq, t_s, y_s,
                          **pm.model_kwargs(fam, noise=data["noise"], seed=r, width=c["width"], depth=c["depth"],
                                            n_colloc=c["n_colloc"], mu_init=MU_INIT))
    model.set_jump_times(tau0 / fam.t_unit)
    initialize(model, c["init"])
    return fam, data, model, tau0


class _ScaledTauAdam(torch.optim.Adam):
    """torch.optim.Adam with two parameter groups: the jump-time parameters (alpha) get the
    learning rate lr * factor, everything else lr; ExponentialLR decays both by the same
    factor.  Installed in hpinn's namespace by tau_lr_factor() for the Adam stage of
    hpinn.train, which is otherwise unchanged."""
    alpha = None
    factor = 1.0

    def __init__(self, params, lr=1e-3, **kw):
        params = list(params)
        a = _ScaledTauAdam.alpha
        rest = [p for p in params if p is not a]
        groups = [dict(params=rest, lr=lr)]
        if any(p is a for p in params):
            groups.append(dict(params=[a], lr=lr * _ScaledTauAdam.factor))
        super().__init__(groups, lr=lr, **kw)


class tau_lr_factor:
    """Context manager: during hpinn.train, Adam uses the learning rate lr * factor for the
    jump times (model.alpha).  factor = 1: plain hpinn.train."""

    def __init__(self, model, factor):
        self.model, self.factor = model, float(factor)

    def __enter__(self):
        if self.factor != 1.0:
            _ScaledTauAdam.alpha, _ScaledTauAdam.factor = self.model.alpha, self.factor
            self._saved = hp.torch.optim.Adam
            hp.torch.optim.Adam = _ScaledTauAdam
        return self

    def __exit__(self, *exc):
        if self.factor != 1.0:
            hp.torch.optim.Adam = self._saved
            _ScaledTauAdam.alpha, _ScaledTauAdam.factor = None, 1.0
        return False


def flow_l1_by_interval(model, n_fine=4001):
    """Integral of |flow residual| on every interval (its share of delta_flow)."""
    P = model.J + 1
    with torch.no_grad():
        sf = torch.linspace(0.0, 1.0, n_fine)
        xi, xd = model.intervals(sf.expand(P, -1))
        e = (xd - model._flow_field(xi, model.mu())).norm(dim=-1)
        w = torch.full((n_fine,), 1.0 / (n_fine - 1))
        w[0] = w[-1] = 0.5 / (n_fine - 1)
        return (model.deltas() * (e * w).sum(1)).tolist()


def largest(defect):
    keys = ("init", "flow", "jump", "guard", "C", "D")
    k = max(keys, key=lambda a: defect[a])
    return k


# =============================================================================
# One run
# =============================================================================
def run(name, c=None, out=OUT, verbose=True):
    c = config(name) if c is None else c
    os.makedirs(out, exist_ok=True)
    torch.set_num_threads(1)
    t_start = time.perf_counter()
    fam, data, model, tau0 = build(c)
    noise_s = data["noise"] / fam.ell
    events_true = np.array([te for te, _ in data["events"]])
    checkpoints = []

    def callback(m, it, stage):
        d = m.defect()
        with torch.no_grad():
            terms = {k: float(v) for k, v in m.loss_terms().items()}
        total = sum(m.weights[k] * v for k, v in terms.items() if m.weights.get(k, 0.0) > 0)
        taus = m.tau_value() * fam.t_unit
        row = dict(it=int(it), stage=stage, seconds=time.perf_counter() - t_start, defect=d,
                   rms_over_noise=d["rms"] / noise_s, largest=largest(d), loss=total, terms=terms,
                   mu=m.mu_value().tolist(), taus=taus.tolist(), flow_l1=flow_l1_by_interval(m),
                   accepted=hp.accept(d, cf.DELTA_TOL, noise_s, cf.KAPPA, cf.RMS_FLOOR))
        if len(taus) == len(events_true):
            row["max_tau_err"] = float(np.abs(taus - events_true).max())
        checkpoints.append(row)
        if verbose:
            print(f"[{name}] {stage:15s} it {it:6d} t {row['seconds']:6.0f}s loss {total:.3e} "
                  f"delta {d['delta']:.3e} ({row['largest']}) flow {d['flow']:.2e} jump {d['jump']:.2e} "
                  f"guard {d['guard']:.2e} C {d['C']:.1e} D {d['D']:.1e} init {d['init']:.1e} "
                  f"rms/noise {row['rms_over_noise']:.2f} mu {np.round(row['mu'], 4).tolist()}"
                  + (f" max|dtau| {row['max_tau_err'] * 1e3:.2f} ms" if "max_tau_err" in row else "")
                  + (" ACCEPT" if row["accepted"] else ""), flush=True)
        return False                                   # never stop early

    if verbose:
        print(f"[{name}] config {json.dumps(c)}", flush=True)
        print(f"[{name}] initial jump times [s] {np.round(tau0, 5).tolist()}", flush=True)
    with tau_lr_factor(model, c.get("lr_tau_factor", 1.0)):
        hist = hp.train(model, n_adam=c["n_adam"], lr=c["lr"], lr_final=c["lr_final"], n_lbfgs=c["n_lbfgs"],
                        n_lbfgs_fixed=c["n_lbfgs_fixed"], history_every=100, callback=callback,
                        callback_every=CHECK_EVERY)
    seconds_train = hist["seconds"]
    d = model.defect()
    ok = hp.accept(d, cf.DELTA_TOL, noise_s, cf.KAPPA, cf.RMS_FLOOR)
    errs = pm.candidate_errors(model, fam, data)
    errs["mu"] = pm.mu_errors(model.mu_value(), mu_true=data["mu_true"])
    xk, _ = model.predict(np.asarray(data["t"]) / fam.t_unit)
    truth_k = np.asarray(data["truth"]["delta"])[::pm.EVERY]
    final = dict(defect=d, largest=largest(d), rms_over_noise=d["rms"] / noise_s, accepted=ok,
                 rms_m=d["rms"] * fam.ell, rms_vs_truth_m=float(np.sqrt(np.mean((xk[:, 0] * fam.ell - truth_k) ** 2))),
                 loss=hist["total"][-1], terms=hist["terms"][-1], mu=model.mu_value().tolist(),
                 taus=(model.tau_value() * fam.t_unit).tolist(), flow_l1=flow_l1_by_interval(model))
    by_stage = {}
    for s, it in zip(hist["stage"], hist["it"]):
        by_stage[s] = it
    res = dict(name=name, config=c, family=fam.describe(), guards=list(model.guard_seq), modes="".join(model.modes),
               weights=model.weights, noise_scaled=noise_s,
               tolerances=dict(delta_tol=cf.DELTA_TOL, kappa=cf.KAPPA, rms_floor=cf.RMS_FLOOR,
                               rms_tol=max(cf.KAPPA * noise_s, cf.RMS_FLOOR)),
               data=dict(source=c["data"], noise_seed=c["noise_seed"], K=int(len(data["t"])),
                         events=[[te, i] for te, i in data["events"]], mu_true=list(data["mu_true"])),
               tau0=tau0.tolist(), checkpoints=checkpoints, final=final, errors=errs,
               by_interval=pm.residuals_by_interval(model),
               n_evals=int(hist["n_evals"]), seconds_train=seconds_train,
               seconds_total=time.perf_counter() - t_start, ms_per_eval=1e3 * seconds_train / max(hist["n_evals"], 1),
               stage_end_it=by_stage,
               history=dict(it=hist["it"], stage=hist["stage"], total=hist["total"], terms=hist["terms"],
                            mu=hist["mu"], tau=[(np.asarray(x) * fam.t_unit).tolist() for x in hist["tau"]],
                            time=hist["time"]),
               environment=hp.environment())
    hp.save_json(res, os.path.join(out, f"{name}.json"))
    torch.save(model.state_dict(), os.path.join(out, f"{name}.pt"))
    if verbose:
        print(f"[{name}] FINAL delta {d['delta']:.3e} ({final['largest']}) " +
              " ".join(f"{k} {d[k]:.2e}" for k in ("init", "flow", "jump", "guard", "C", "D")) +
              f" rms/noise {final['rms_over_noise']:.3f} {'ACCEPTED' if ok else 'rejected'} "
              f"mu {np.round(final['mu'], 5).tolist()} rel ({errs['mu']['rel_mu_s']:.2e}, {errs['mu']['rel_mu_k']:.2e}) "
              f"max|dtau| {errs['events']['max_abs'] if errs['events']['max_abs'] is not None else float('nan'):.2e} s "
              f"relL2 delta {errs['trajectory']['rel_L2_delta']:.3e} v {errs['trajectory']['rel_L2_v']:.3e} "
              f"evals {res['n_evals']} time {seconds_train:.0f}s ({res['ms_per_eval']:.1f} ms/eval)", flush=True)
    return res


# =============================================================================
# Report
# =============================================================================
def load(name, out=OUT):
    with open(os.path.join(out, f"{name}.json")) as fh:
        return json.load(fh)


def report(names, out=OUT):
    for name in names:
        try:
            r = load(name, out)
        except OSError:
            print(f"{name}: no result")
            continue
        f, e = r["final"], r["errors"]
        print(f"=== {name}: {json.dumps(r['config'])}")
        print("  checkpoints (it: delta [largest] rms/noise):")
        print("   " + "; ".join(f"{cp['it']}:{cp['defect']['delta']:.3g}[{cp['largest']}] {cp['rms_over_noise']:.2f}"
                                for cp in r["checkpoints"]))
        d = f["defect"]
        print(f"  final: delta {d['delta']:.3e} ({f['largest']}); " +
              ", ".join(f"{k} {d[k]:.2e}" for k in ("init", "flow", "jump", "guard", "C", "D")) +
              f"; rms/noise {f['rms_over_noise']:.3f}; {'ACCEPTED' if f['accepted'] else 'rejected'}")
        mt = e["events"]["max_abs"]
        print(f"  mu {np.round(f['mu'], 5).tolist()} rel errors ({e['mu']['rel_mu_s']:.2e}, {e['mu']['rel_mu_k']:.2e}); "
              f"max |tau - t_event| {mt * 1e3 if mt is not None else float('nan'):.2f} ms; "
              f"rel L2 delta {e['trajectory']['rel_L2_delta']:.3e}, v {e['trajectory']['rel_L2_v']:.3e}; "
              f"evals {r['n_evals']}, {r['seconds_train']:.0f} s ({r['ms_per_eval']:.1f} ms/eval)")
        rows = r["by_interval"]["intervals"]
        print("  flow_l1 by interval: " + ", ".join(f"{row['mode']}{j}:{row['flow_l1']:.1e}" for j, row in enumerate(rows)))
        print("  data rms by interval [scaled]: " + ", ".join(
            f"{row['mode']}{j}:{row['data_rms']:.1e}" if row["data_rms"] is not None else f"{row['mode']}{j}:-"
            for j, row in enumerate(rows)))


def main():
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("name", nargs="*", help="configuration name(s)")
    p.add_argument("--list", action="store_true", help="print the configurations")
    p.add_argument("--report", action="store_true", help="print the results of the named configurations")
    a = p.parse_args()
    if a.list:
        for n in CONFIGS:
            diff = {k: v for k, v in config(n).items() if BASE.get(k) != v}
            print(f"{n:14s} {json.dumps(diff)}")
        return
    if a.report:
        report(a.name or list(CONFIGS))
        return
    if len(a.name) != 1:
        p.error("give one configuration name (or --list / --report)")
    run(a.name[0])


if __name__ == "__main__":
    main()
