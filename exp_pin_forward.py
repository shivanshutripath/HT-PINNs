"""exp_pin_forward.py -- Section 5.2.1 of the paper: the forward problem of the pin extraction.

Problem 1 for the hybrid model (18) of the press-fitted pin: the friction coefficients are known,
mu = (mu_s, mu_k) = (0.45, 0.30) (the values set in MuJoCo), the hook height U(t) is the recorded
one, and no data are used (lambda_1 = 0).  For J = 0, ..., J_MAX and every admissible guard
sequence, one candidate is trained and its defect (17) is evaluated (Algorithm 1, forward problem:
the defect is the only test).

Family and units are those of the inverse problem (exp_pin.py): pin_model.PinLift in the natural
units of the pin on its spring.

Training of a candidate.  A slip lasts 17 ms and a stick up to 0.6 s, and without data nothing holds
the jump times: trained together from equally spaced jump times, the networks end in a local minimum
with wrong jump times (--no-march reproduces this).  The solution on a flow interval depends only on
the intervals before it, so the candidate is trained in the order of its flow intervals:
  1. time marching (time in units of T1 = 10 ms): for j = 0, ..., J, network j and the jump time
     tau_{j+1} are trained alone, with the earlier networks and jump times fixed (class MarchingPINN,
     function march): (i) the flow equation on an interval of guessed length, from the reset of the
     end state of network j-1; (ii) if the triggering guard vanishes inside this interval, the
     interval is cut at the first such time; (iii) the guard term is added and tau_{j+1} is trained.
     Guessed lengths: pi / omega for a slip (the half period of the pin on its spring, 15.7 ms), an
     equal share of the remaining time for the other intervals.  Each part uses the schedule of
     Table 1 (Adam 3000 steps, L-BFGS at most 2000 iterations);
  2. all networks together with the jump times fixed, the last stage of the inverse problem: N2
     L-BFGS iterations with the time in units of T2 = 0.1 s.  (--free-tau trains the jump times in
     this stage too; the defect then decreases further, but the jump times drift by several ms.)

The reference is the event-driven solution of the same model (pin_model.reference_solution,
DOP853 with event detection); it is used only to evaluate the errors.

Outputs (results/): pin_forward.json (settings, every candidate, the returned candidate with its
errors, the reference), pin_forward_records.jsonl (one line per trained candidate),
pin_forward_curves.npz (curves of the returned candidate for the figures), pin_forward_ckpt/*.pt.

    cd code && KMP_DUPLICATE_LIB_OK=TRUE python3 exp_pin_forward.py --workers 7     # about 20 min
    KMP_DUPLICATE_LIB_OK=TRUE python3 exp_pin_forward.py --report                   # json/npz from the records
"""
import os

os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")

import argparse
import json
import time
from concurrent.futures import ProcessPoolExecutor, as_completed

import numpy as np
import torch

import config as cf
import hpinn as hp
import pin_model as pm

T1, T2 = 0.01, 0.1          # s, units of time of the two training stages (as in exp_pin.py)
N2 = 12000                  # L-BFGS iterations of stage 2
J_MAX = 9
MARCH = dict(n_adam=3000, n_lbfgs=2000)  # per flow interval of the time marching (the schedule of Table 1)
U_SHRINK = 0.9                           # march: shorten an interval if its guard vanishes before this u
MU = pm.MU_TRUE             # the known parameter of the forward problem
OUT = cf.RESULTS
TAG = "pin_forward"


def paths(tag=TAG):
    return dict(ckpt=os.path.join(OUT, tag + "_ckpt"), records=os.path.join(OUT, tag + "_records.jsonl"),
                json=os.path.join(OUT, tag + ".json"), curves=os.path.join(OUT, tag + "_curves.npz"),
                log=os.path.join(OUT, "logs", tag + ".log"))


def log(msg, tag=TAG):
    p = paths(tag)["log"]
    os.makedirs(os.path.dirname(p), exist_ok=True)
    line = time.strftime("%H:%M:%S ") + msg
    print(line, flush=True)
    with open(p, "a") as fh:
        fh.write(line + "\n")


class MarchingPINN(hp.HybridPINN):
    """HybridPINN that can be trained one flow interval at a time (time marching, forward problem).

    March step a (1 <= a <= J), set by start_step(a, guess): the loss has the initial term, the flow
    term of the intervals 0..a-1, the jump terms of the jumps 1..a-1 and the guard terms of the jumps
    1..a.  Only network a-1 and the jump time tau_a are trained: the jump times tau_1..tau_{a-1} keep
    their values, tau_a = tau_{a-1} + (T - tau_{a-1}) sigmoid(march_raw), and the gradients of the
    other networks are set to zero.  Network a-1 thus starts from the reset of the end state of
    network a-2 and is trained until its triggering guard vanishes, which fixes tau_a.  The later
    networks and jump times do not enter.  end_march() writes the jump times back and restores the
    loss (13) with all variables trainable.  Without data only."""

    def __init__(self, *args, **kw):
        super().__init__(*args, **kw)
        self.march_raw = torch.nn.Parameter(torch.zeros(()))
        self.n_active = None            # number of active flow intervals (None: all, the loss (13))
        self.guard_last = True          # include the guard term of jump a (the end of interval a-1)
        self._done = None               # lengths of the intervals 0..a-2 (fixed during step a)
        self._hooks = []

    # ------------------------------------------------------------- jump times during a march step
    def deltas(self):
        if self.n_active is None:
            return super().deltas()
        a = self.n_active
        left = self.T - self._done.sum()
        if a == self.J + 1:                       # the last interval ends at T
            return torch.cat([self._done, left.reshape(1)])
        d_new = left * torch.sigmoid(self.march_raw)
        later = ((left - d_new) / (self.J + 1 - a)).expand(self.J + 1 - a)
        return torch.cat([self._done, d_new.reshape(1), later])

    def start_step(self, a, guess):
        """Begin march step a; `guess`: initial length of interval a-1 (in the model's unit of time)."""
        self.end_march()
        with torch.no_grad():
            done = super().deltas()[:a - 1].clone()
            left = self.T - float(done.sum())
            p = min(max(float(guess) / left, 1e-4), 1 - 1e-4)
            self.march_raw.copy_(torch.log(torch.tensor(p / (1 - p))))
            if a <= self.J:                      # jump times after tau_a: equally spaced in what is left
                later = (left - float(guess)) / (self.J + 1 - a)
                super().set_jump_times(np.cumsum(np.concatenate([done.numpy(), [float(guess)],
                                                                 np.full(self.J - a, later)])))
        self._done, self.n_active = done, a
        mask = torch.zeros(self.J + 1, 1, 1)
        mask[a - 1] = 1.0
        for prm in list(self.net.W) + list(self.net.b):
            self._hooks.append(prm.register_hook(lambda g, m=mask: g * m))

    def end_march(self):
        if self.n_active is not None:
            taus = self.taus().detach().numpy()[1:self.J + 1]
            self.n_active, self._done = None, None
            self.set_jump_times(taus)
        for h in self._hooks:
            h.remove()
        self._hooks = []

    # ------------------------------------------------------------------------------- restricted loss
    def loss_terms(self):
        a = self.n_active
        if a is None:
            return super().loss_terms()
        fam, mu = self.family, self.mu()
        S = self.s_colloc.expand(self.J + 1, -1)
        xi, xidot = self.intervals(S)
        e = xidot - self._flow_field(xi, mu)
        out = {"data": torch.zeros(()), "flow": (e[:a] ** 2).sum(-1).mean()}
        x0, x1 = self.endpoints()
        out["init"] = ((x0[0] - self.xi0) ** 2).sum()
        lj, lg = torch.zeros(()), torch.zeros(())
        for j in range(1, min(a, self.J) + 1):
            i, m = self.guard_seq[j - 1], self.modes[j - 1]
            if j < a:
                lj = lj + ((x0[j] - fam.reset(m, i, x1[j - 1], mu)) ** 2).sum()
            if j < a or self.guard_last:
                lg = lg + fam.gamma(m, i, x1[j - 1], mu) ** 2
        out["jump"], out["guard"] = lj, lg
        return out


def build(guards, t_unit, sd, mu=MU):
    """Family and candidate of a jump structure (no data, mu fixed) with the time in units of t_unit."""
    fam = pm.PinLift(t_unit=t_unit)
    model = MarchingPINN(fam, tuple(guards), width=cf.WIDTH, depth=cf.DEPTH, act=cf.ACT, n_colloc=cf.N_COLLOC,
                         weights=cf.weights(data=False), mu_fixed=np.asarray(mu, dtype=float), seed=sd)
    return fam, model


def interval_guess(fam, modes, a, t0):
    """Initial length (s) of flow interval a-1, which starts at t0: a slip (mode K) gets pi / omega, the
    half period of the pin on its spring (15.7 ms); another interval gets an equal share of what is left
    of [t0, T] after the later slips."""
    half = np.pi / np.sqrt(fam.k / fam.m)
    rest = modes[a - 1:]
    left = fam.T_si - t0
    n_k = sum(m == "K" for m in rest)
    if modes[a - 1] == "K":
        return min(half, 0.5 * left)
    return max(left - n_k * half, 0.5 * left) / (len(rest) - n_k)


def first_guard_zero(model, a, n=2001, u_min=0.02):
    """The first normalized time u in (u_min, 1] at which the triggering guard of jump a vanishes along
    network a-1 (a change of sign from positive to non-positive on a grid of n points), or None.
    u_min skips the start of the interval, where a guard can vanish right after a reset (the arrest
    guard gamma = v at a breakaway)."""
    fam, m, i = model.family, model.modes[a - 1], model.guard_seq[a - 1]
    with torch.no_grad():
        u = torch.linspace(0.0, 1.0, n)
        xi, _ = model.intervals(u.expand(model.J + 1, -1))
        g = fam.gamma(m, i, xi[a - 1], model.mu()).numpy()
    u = u.numpy()
    k = np.nonzero((u[1:] > u_min) & (g[:-1] > 0) & (g[1:] <= 0))[0]
    if len(k) == 0:
        return None
    k = int(k[0])
    return float(u[k] + (u[k + 1] - u[k]) * g[k] / (g[k] - g[k + 1]))


def march(model, fam, n_adam, n_lbfgs, verbose=False):
    """Time marching: for a = 1, ..., J, train network a-1 and the jump time tau_a alone.
    (i)   An initial value problem: the length of interval a-1 is fixed at its guess, and network a-1 is
          trained on the flow equation from the reset of the end state of network a-2 (Adam, then L-BFGS).
    (ii)  If the triggering guard of jump a vanishes along this network before the end of the interval,
          the interval is shortened to the first such time, and (i) is repeated with L-BFGS.
    (iii) The guard term of jump a is added, and tau_a is trained together with the network (L-BFGS).
    Returns the number of loss evaluations."""
    n_evals = 0
    for a in range(1, model.J + 1):
        t0 = float(model.taus().detach()[a - 1]) * fam.t_unit
        guess = interval_guess(fam, model.modes, a, t0) / fam.t_unit
        model.start_step(a, guess)
        model.guard_last = False
        model.march_raw.requires_grad_(False)
        h = hp.train(model, n_adam=n_adam, lr=cf.TRAIN["lr"], lr_final=cf.TRAIN["lr_final"], n_lbfgs=n_lbfgs,
                     n_lbfgs_fixed=0)
        n_evals += h["n_evals"]
        u = first_guard_zero(model, a)
        if u is not None and u < U_SHRINK:
            model.start_step(a, u * guess)
            model.guard_last = False
            model.march_raw.requires_grad_(False)
            h = hp.train(model, n_adam=n_adam, lr=cf.TRAIN["lr"], lr_final=cf.TRAIN["lr_final"], n_lbfgs=n_lbfgs,
                         n_lbfgs_fixed=0)
            n_evals += h["n_evals"]
        model.guard_last = True
        model.march_raw.requires_grad_(True)
        h = hp.train(model, n_adam=0, n_lbfgs=n_lbfgs, n_lbfgs_fixed=0)
        n_evals += h["n_evals"]
        if verbose:
            print(f"  march {a}/{model.J}: first zero of the guard at u = {u}, loss {h['total'][-1]:.3e}, tau "
                  f"{np.round(model.taus().detach().numpy()[1:a + 1] * fam.t_unit, 4)}", flush=True)
        model.end_march()
    # the last flow interval, [tau_J, T]: an initial value problem without a guard
    model.start_step(model.J + 1, 0.0)
    model.march_raw.requires_grad_(False)
    h = hp.train(model, n_adam=n_adam, lr=cf.TRAIN["lr"], lr_final=cf.TRAIN["lr_final"], n_lbfgs=n_lbfgs, n_lbfgs_fixed=0)
    n_evals += h["n_evals"]
    model.march_raw.requires_grad_(True)
    if verbose:
        print(f"  march {model.J + 1}/{model.J + 1} (last interval): loss {h['total'][-1]:.3e}", flush=True)
    model.end_march()
    return n_evals


def copy_state(src, dst):
    dst.load_state_dict({k: v for k, v in src.state_dict().items() if k not in ("t_data", "y_data")}, strict=False)


def reference(mu=MU, t=None):
    """Event-driven solution of the model at mu on the 4 kHz grid of the pull (SI units)."""
    if t is None:
        t = pm.measurements(0)["truth"]["t"]
    return pm.reference_solution(mu, np.asarray(t), fam=pm.PinExtraction())


def errors_vs_reference(model, fam, ref):
    """Errors of a candidate against the event-driven solution `ref` of the same model."""
    taus = np.asarray(model.tau_value()) * fam.t_unit
    out = dict(J=model.J, modes="".join(model.modes), taus=taus.tolist(), match=tuple(model.guard_seq) == tuple(ref["guards"]))
    xi, j = model.predict(np.asarray(ref["t"]) / fam.t_unit)
    y, v, _ = fam.si_state(xi)
    out.update(rel_L2_y=pm.rel_l2(y, ref["delta"]), rel_L2_v=pm.rel_l2(v, ref["v"]),
               max_abs_y=float(np.abs(y - ref["delta"]).max()), max_abs_v=float(np.abs(v - ref["v"]).max()))
    if out["match"]:
        d = taus - np.asarray(ref["taus"])
        out.update(tau_err=float(np.abs(d).max()) if len(d) else 0.0, tau_err_j=d.tolist())
        # error of Theorem 1 (iii): sup over the common part of each flow interval, scaled units (q/L, v/(omega L))
        th = np.concatenate([[0.0], taus, [fam.T_si]])
        ts = np.concatenate([[0.0], np.asarray(ref["taus"]), [fam.T_si]])
        e = 0.0
        for q in range(model.J + 1):
            a, b = max(th[q], ts[q]), min(th[q + 1], ts[q + 1])
            m = (np.asarray(ref["t"]) >= a) & (np.asarray(ref["t"]) <= b) & (np.asarray(ref["segment"]) == q) & (j == q)
            if m.any():
                dq = (fam.lift(xi[m]) - np.asarray(ref["x"])[m]) / fam.ell
                dv = (v[m] - np.asarray(ref["v"])[m]) / fam.v_ref
                e = max(e, float(np.sqrt(dq ** 2 + dv ** 2).max()))
        out["traj_err"] = e
    return out


def train_candidate(task):
    """Stage 1 and stage 2 for one jump structure of the forward problem."""
    torch.set_num_threads(1)
    J, c, guards = task["J"], task["c"], tuple(task["guards"])
    tag, n2, fix_tau = task.get("tag", TAG), int(task.get("N2", N2)), bool(task.get("fix_tau", True))
    mu = task.get("mu", MU)
    sd = 1000 * J + 100 * c + int(task.get("seed", 0))
    t0 = time.perf_counter()
    try:
        fam1, m1 = build(guards, T1, sd, mu)
        tau0 = np.asarray(task["tau0"], dtype=float)                  # s
        m1.set_jump_times(tau0 / T1)
        n_march = 0
        ck = paths(tag)["ckpt"]
        os.makedirs(ck, exist_ok=True)
        march_file = os.path.join(paths(task.get("march_from") or tag)["ckpt"], f"J{J}_c{c}_march.pt")
        if task.get("march", True) and J:
            if task.get("march_from") and os.path.exists(march_file):
                st = torch.load(march_file)
                m1.load_state_dict(st["state"], strict=False)
                n_march = st["n_evals"]
            else:
                n_march = march(m1, fam1, int(task.get("march_adam", MARCH["n_adam"])),
                                int(task.get("march_lbfgs", MARCH["n_lbfgs"])), verbose=bool(task.get("verbose")))
                torch.save(dict(state=m1.state_dict(), n_evals=n_march), os.path.join(ck, f"J{J}_c{c}_march.pt"))
            tau_march = (np.asarray(m1.tau_value()) * T1).tolist()
            d_march = m1.defect()
            if task.get("verbose"):
                print(f"  after the march: delta {d_march['delta']:.3e} " +
                      " ".join(f"{k} {v:.1e}" for k, v in d_march.items() if k not in ("delta", "rms")), flush=True)
            if task.get("joint", "t2") == "full":
                h1 = hp.train(m1, n_adam=0, n_lbfgs=cf.TRAIN["n_lbfgs"], n_lbfgs_fixed=cf.TRAIN["n_lbfgs_fixed"])
            else:
                h1 = hp.train(m1, n_adam=0, n_lbfgs=0, n_lbfgs_fixed=0)
        else:
            tau_march, d_march = None, None
            h1 = hp.train(m1, **cf.TRAIN)
        d1 = m1.defect()
        fam2, m2 = build(guards, T2, sd, mu)
        copy_state(m1, m2)
        if task.get("joint", "t2") == "none":
            h2 = hp.train(m2, n_adam=0, n_lbfgs=0, n_lbfgs_fixed=0)
        elif J and not fix_tau:
            h2 = hp.train(m2, n_adam=0, n_lbfgs=n2, n_lbfgs_fixed=0)
        elif J:
            h2 = hp.train(m2, n_adam=0, n_lbfgs=0, n_lbfgs_fixed=n2)
        else:
            h2 = hp.train(m2, n_adam=0, n_lbfgs=n2, n_lbfgs_fixed=0)
        d2 = m2.defect()
        ok = bool(d2["delta"] <= cf.DELTA_TOL)
        ref = reference(mu)
        err = errors_vs_reference(m2, fam2, ref)
        torch.save(m2.state_dict(), os.path.join(ck, f"J{J}_c{c}.pt"))
        return dict(J=J, c=c, guards=list(guards), modes="".join(m2.modes), model_seed=sd, mu=list(map(float, mu)),
                    tau0=tau0.tolist(), defect_stage1=d1, defect=d2, accepted=ok,
                    tau=(np.asarray(m2.tau_value()) * T2).tolist(), loss=h2["total"][-1], terms=h2["terms"][-1],
                    loss_stage1=h1["total"][-1], errors=err, tau_march=tau_march, defect_march=d_march,
                    n_evals_march=n_march,
                    n_evals=n_march + h1["n_evals"] + h2["n_evals"],
                    n_evals_stage2=h2["n_evals"], seconds=time.perf_counter() - t0)
    except Exception as exc:                                          # pragma: no cover - reported
        import traceback
        return dict(J=J, c=c, guards=list(guards), model_seed=sd, failed=repr(exc) + traceback.format_exc(),
                    seconds=time.perf_counter() - t0)


def initial_jump_times(fam, guards, init="slip"):
    """Initial jump times of a jump structure in the forward problem (no data), in seconds.

    'equal': equally spaced in (0, T), as for the ball.
    'slip' : every slip interval (mode K) has the length pi / omega, the half period of the pin on
             its spring (omega = sqrt(k / m); 15.7 ms), and the other intervals share the rest of
             [0, T] equally.  A slip lasts about half a period, and a stick up to 0.6 s."""
    J = len(guards)
    if init == "equal" or J == 0:
        return np.linspace(0.0, fam.T_si, J + 2)[1:-1]
    modes = fam.mode_sequence(tuple(guards))
    half = np.pi / np.sqrt(fam.k / fam.m)
    n_k = sum(m == "K" for m in modes)
    rest = (fam.T_si - n_k * half) / (len(modes) - n_k)
    return np.cumsum([half if m == "K" else rest for m in modes])[:-1]


def tasks_for(j_max, init="slip", **extra):
    fam = pm.PinLift()
    out = []
    for J in range(j_max + 1):
        for c, guards in enumerate(fam.candidates(J)):
            tau0 = initial_jump_times(fam, guards, init)
            out.append(dict(J=J, c=c, guards=list(guards), tau0=np.asarray(tau0).tolist(), init=init, **extra))
    return out


def read_records(tag=TAG):
    recs = {}
    p = paths(tag)["records"]
    if os.path.exists(p):
        with open(p) as fh:
            for line in fh:
                rec = json.loads(line)
                recs[(rec["J"], rec["c"])] = rec
    return recs


def report(tag=TAG):
    recs = sorted((r for r in read_records(tag).values() if "failed" not in r), key=lambda r: (r["J"], r["c"]))
    failed = [r for r in read_records(tag).values() if "failed" in r]
    ref = reference()
    returned = None
    for J in sorted({r["J"] for r in recs}):                         # Algorithm 1: smallest J with an accepted candidate
        acc = [r for r in recs if r["J"] == J and r["accepted"]]
        if acc:
            returned = min(acc, key=lambda r: r["defect"]["delta"])
            break
    res = dict(settings=dict(T1=T1, T2=T2, N2=N2, j_max=J_MAX, mu=list(MU), train_stage1=cf.TRAIN, width=cf.WIDTH,
                             depth=cf.DEPTH, act=cf.ACT, n_colloc=cf.N_COLLOC, lambda_phys=cf.LAMBDA_PHYS,
                             delta_tol=cf.DELTA_TOL, T=pm.T_WINDOW, march=MARCH, u_shrink=U_SHRINK,
                             training="time marching (T1), then L-BFGS with the jump times fixed (T2, N2 iterations)",
                             family=pm.PinLift(t_unit=T2).describe()),
               environment=hp.environment(), candidates=recs, failed=failed, returned=returned,
               reference=dict(mu=list(MU), modes="".join(ref["modes"]), guards=list(ref["guards"]),
                              taus=np.asarray(ref["taus"]).tolist()),
               mujoco_events=pm.measurements(0)["events"])
    if returned is not None:
        fam, model = build(returned["guards"], T2, 0)
        st = torch.load(os.path.join(paths(tag)["ckpt"], f"J{returned['J']}_c{returned['c']}.pt"))
        model.load_state_dict({k: v for k, v in st.items() if k not in ("t_data", "y_data")}, strict=False)
        xi, j = model.predict(np.asarray(ref["t"]) / fam.t_unit)
        y, v, _ = fam.si_state(xi)
        np.savez(paths(tag)["curves"], t=ref["t"], y=y, v=v, x=fam.lift(xi), j=j,
                 ref_y=ref["delta"], ref_v=ref["v"], ref_x=ref["x"], ref_taus=np.asarray(ref["taus"]),
                 tau_hat=np.asarray(returned["tau"]), modes=np.array(list(returned["modes"])),
                 U=fam.hook.numpy(np.asarray(ref["t"])))
    hp.save_json(res, paths(tag)["json"])
    log(f"report: {len(recs)} candidates ({len(failed)} failed); returned "
        f"{None if returned is None else (returned['modes'], returned['defect']['delta'], returned['errors'].get('tau_err'))}", tag)
    return res


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--workers", type=int, default=7)
    ap.add_argument("--jmax", type=int, default=J_MAX)
    ap.add_argument("--only-true", action="store_true", help="train only the correct jump structure (test)")
    ap.add_argument("--free-tau", action="store_true", help="train the jump times in stage 2 too")
    ap.add_argument("--n2", type=int, default=N2)
    ap.add_argument("--init", default="slip", choices=["slip", "equal"], help="initial jump times")
    ap.add_argument("--seed", type=int, default=0, help="offset of the network seed")
    ap.add_argument("--tag", default=TAG)
    ap.add_argument("--no-march", action="store_true", help="train all flow intervals together from the start")
    ap.add_argument("--verbose", action="store_true")
    ap.add_argument("--march-from", default=None, help="tag of a run whose marched candidates are reused")
    ap.add_argument("--joint", default="t2", choices=["full", "t2", "none"],
                    help="training of all intervals together after the march: both stages, stage 2 only, none")
    ap.add_argument("--march-adam", type=int, default=MARCH["n_adam"])
    ap.add_argument("--march-lbfgs", type=int, default=MARCH["n_lbfgs"])
    ap.add_argument("--report", action="store_true")
    args = ap.parse_args()
    if args.report:
        report(args.tag)
        return
    done = read_records(args.tag)
    tasks = [t for t in tasks_for(args.jmax, init=args.init, tag=args.tag, N2=args.n2, fix_tau=not args.free_tau,
                                       seed=args.seed, march=not args.no_march, verbose=args.verbose,
                                       joint=args.joint, march_adam=args.march_adam, march_lbfgs=args.march_lbfgs,
                                       march_from=args.march_from) if (t["J"], t["c"]) not in done]
    if args.only_true:
        tasks = [t for t in tasks if tuple(t["guards"]) == tuple(pm.TRUE_GUARDS)]
    log(f"exp_pin_forward: {len(tasks)} trainings ({len(done)} done), {args.workers} workers; mu = {MU}, T1 = {T1} s, "
        f"T2 = {T2} s, N2 = {args.n2}, fix_tau = {not args.free_tau}, march = {not args.no_march}, joint = {args.joint}", args.tag)
    t0 = time.perf_counter()
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        futs = [pool.submit(train_candidate, t) for t in tasks]
        for k, f in enumerate(as_completed(futs)):
            rec = f.result()
            with open(paths(args.tag)["records"], "a") as fh:
                fh.write(json.dumps(rec, default=float) + "\n")
            if "failed" in rec:
                log(f"[{k + 1}/{len(tasks)}] J={rec['J']} c={rec['c']}: FAILED {rec['failed']}", args.tag)
                continue
            d, e = rec["defect"], rec["errors"]
            log(f"[{k + 1}/{len(tasks)}] J={rec['J']} {rec['modes']}: loss {rec['loss']:.3e} delta {d['delta']:.3e} "
                f"(stage 1 {rec['defect_stage1']['delta']:.2e}; flow {d['flow']:.1e}, jump {d['jump']:.1e}, guard "
                f"{d['guard']:.1e}, C {d['C']:.1e}, D {d['D']:.1e}) tau_err {e.get('tau_err')} relL2 y {e['rel_L2_y']:.2e} "
                f"v {e['rel_L2_v']:.2e} {'ACCEPT' if rec['accepted'] else 'reject'} [{rec['seconds']:.0f} s]", args.tag)
    log(f"exp_pin_forward: done in {time.perf_counter() - t0:.0f} s", args.tag)
    if not args.only_true:
        report(args.tag)


if __name__ == "__main__":
    main()
