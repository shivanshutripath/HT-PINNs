"""exp_pin.py -- Section 5.2 of the paper: the robotic-disassembly example (the MuJoCo pin extraction).

Algorithm 1 on the press-fitted pin of pin_sim.py: for J = 0, ..., J_MAX and every admissible
guard sequence, train one candidate, evaluate its defect (17) and its data misfit, and apply the
acceptance test of Section 3.3 (DELTA_TOL = 1e-2, KAPPA = 1.5); per noise realization, the result
is the accepted candidate with the smallest defect at the smallest J that has one.  To show every
candidate, J <= J_MAX is trained for the first noise realization and J <= J_MAX - 1 for the
others (Algorithm 1 stops at J = 8).

Family: pin_model.PinLift -- state (x, v, t) (lift and velocity of the pin, time), resets that
set v = 0 at a breakaway and at an arrest, output y = U(t) - x -- in the natural units of the
pin on its spring: lengths in units of the fit length L, velocities in units of omega L,
forces in units of k L (omega = sqrt(k/m)).

Training of a candidate, in two stages:
  stage 1  the schedule of Table 1 (config.TRAIN: Adam, then L-BFGS, then L-BFGS with the jump
           times fixed), with the time in units of T1 = 10 ms;
  stage 2  L-BFGS with the jump times fixed, N2 iterations, with the time in units of T2 = 0.1 s.
The networks, the jump times and mu carry over unchanged (each network sees the normalized time
of its interval); only the weight of the flow term in the loss (13) changes with the unit of
time.  A slip changes the velocity of the pin by 0.5 m/s in 17 ms, while a stick lasts up to
0.6 s: with time in seconds the flow term of the slips dominates the loss and the networks of
the short intervals end in states that ignore the data; with T1 = 10 ms the loss is balanced
within the slips but enforces the flow in the long sticks only loosely, and stage 2 tightens it.
Of the components of the defect (17), only delta_D depends on the unit of time (it is proportional
to it); delta_D = 0 for every training of the correct structure, and all defects are reported with
the time in units of T2.

Initialization (one per jump structure): jump times from the piecewise-quadratic segmentation
of the data (hpinn.segment_init_fast), Xavier weights with a fixed seed, mu at the center of M.

Outputs (results/): pin.json (settings, environment, every candidate, the accepted candidate of
each noise realization with its errors, the summary), pin_records.jsonl (one line per trained
candidate, written as it finishes), pin_curves.npz (the curves of the first noise realization
for the figures), pin_ckpt/*.pt (every trained candidate), logs/pin.log.

    cd code && KMP_DUPLICATE_LIB_OK=TRUE python3 exp_pin.py --seeds 0 1 2 3 4 --workers 7
    KMP_DUPLICATE_LIB_OK=TRUE python3 exp_pin.py --report     # json/npz from records and checkpoints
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

T1, T2 = 0.01, 0.1          # s, units of time of the two training stages
N2 = 12000                  # L-BFGS iterations (jump times fixed) of stage 2; with 6000 the stage
                            # stops while the defect of the correct structure still decreases
RMS_FLOOR = 1e-3            # r_min of the acceptance test in scaled units (L / 1000 = 19.5 um); it
                            # only matters for noise-free data: kappa * noise = 37.5 um is larger
J_MAX = 9
SEEDS = (0, 1, 2, 3, 4)     # noise realizations
OUT = cf.RESULTS
CKPT = os.path.join(OUT, "pin_ckpt")
RECORDS = os.path.join(OUT, "pin_records.jsonl")
LOG = os.path.join(OUT, "logs", "pin.log")


def log(msg):
    os.makedirs(os.path.dirname(LOG), exist_ok=True)
    line = time.strftime("%H:%M:%S ") + msg
    print(line, flush=True)
    with open(LOG, "a") as fh:
        fh.write(line + "\n")


def ckpt_path(seed, J, c):
    return os.path.join(CKPT, f"s{seed}_J{J}_c{c}.pt")


def build(seed, guards, t_unit, sd, meas=None):
    """Data, family and candidate of a jump structure with the time in units of t_unit."""
    meas = pm.measurements(seed) if meas is None else meas
    fam = pm.PinLift(t_unit=t_unit)
    t_s, y_s, noise_s = fam.scaled_data(meas)
    model = hp.HybridPINN(fam, tuple(guards), t_s, y_s, **pm.model_kwargs(fam, noise=meas["noise"], seed=sd))
    return meas, fam, model, noise_s


def load_candidate(seed, guards, path, t_unit=T2):
    """A trained candidate from its checkpoint (stage-2 units)."""
    meas, fam, model, noise_s = build(seed, guards, t_unit, 0)
    st = torch.load(path)
    model.load_state_dict({k: v for k, v in st.items() if k not in ("t_data", "y_data")}, strict=False)
    return meas, fam, model, noise_s


def train_candidate(task):
    """Stage 1 and stage 2 for one (noise seed, J, guard sequence)."""
    torch.set_num_threads(1)
    seed, J, c, guards = task["seed"], task["J"], task["c"], tuple(task["guards"])
    sd = 10000 * seed + 1000 * J + 100 * c
    t0 = time.perf_counter()
    try:
        meas, fam1, m1, noise_s = build(seed, guards, T1, sd)
        tau0 = np.asarray(task["tau0"], dtype=float)                  # s
        m1.set_jump_times(tau0 / T1)
        h1 = hp.train(m1, **cf.TRAIN)
        d1 = m1.defect()
        _, fam2, m2, _ = build(seed, guards, T2, sd, meas)
        m2.load_state_dict({k: v for k, v in m1.state_dict().items() if k not in ("t_data", "y_data")}, strict=False)
        h2 = hp.train(m2, n_adam=0, n_lbfgs=0, n_lbfgs_fixed=N2) if J else hp.train(m2, n_adam=0, n_lbfgs=N2,
                                                                                     n_lbfgs_fixed=0)
        d2 = m2.defect()
        ok = hp.accept(d2, cf.DELTA_TOL, noise_s, cf.KAPPA, RMS_FLOOR)
        err = pm.candidate_errors(m2, fam2, meas)
        os.makedirs(CKPT, exist_ok=True)
        torch.save(m2.state_dict(), ckpt_path(seed, J, c))
        return dict(seed=seed, J=J, c=c, guards=list(guards), modes="".join(m2.modes), model_seed=sd,
                    tau0=tau0.tolist(), defect_stage1=d1, defect=d2, rms_over_noise=d2["rms"] / noise_s,
                    accepted=ok, mu=m2.mu_value().tolist(), tau=(np.asarray(m2.tau_value()) * T2).tolist(),
                    loss=h2["total"][-1], terms=h2["terms"][-1], loss_stage1=h1["total"][-1],
                    errors=err, n_evals=h1["n_evals"] + h2["n_evals"], n_evals_stage2=h2["n_evals"],
                    seconds=time.perf_counter() - t0)
    except Exception as exc:                                          # pragma: no cover - reported
        return dict(seed=seed, J=J, c=c, guards=list(guards), model_seed=sd, failed=repr(exc),
                    seconds=time.perf_counter() - t0)


def tasks_for(seed, j_max):
    meas = pm.measurements(seed)
    t, y = np.asarray(meas["t"], dtype=float), np.asarray(meas["y"], dtype=float) / pm.PinLift().ell
    cost = hp.segment_costs(t, y)
    fam = pm.PinLift()
    out = []
    for J in range(j_max + 1):
        tau0 = hp.segment_init_fast(t, y, J, cost=cost)
        for c, guards in enumerate(fam.candidates(J)):
            out.append(dict(seed=seed, J=J, c=c, guards=list(guards), tau0=np.asarray(tau0).tolist()))
    return out


def read_records():
    recs = {}
    if os.path.exists(RECORDS):
        with open(RECORDS) as fh:
            for line in fh:
                rec = json.loads(line)
                recs[(rec["seed"], rec["J"], rec["c"])] = rec
    return recs


def algorithm1(recs, seed):
    """Algorithm 1 on the trained candidates of one noise realization."""
    rs = [x for x in recs if x["seed"] == seed and "failed" not in x]
    for J in sorted({x["J"] for x in rs}):
        acc = [x for x in rs if x["J"] == J and x["accepted"]]
        if acc:
            return min(acc, key=lambda x: x["defect"]["delta"])
    return None


def candidates_of(recs, seed):
    """The trained candidates of one noise realization, one per jump structure, ordered by (J, c)."""
    return sorted((x for x in recs if x["seed"] == seed and "failed" not in x), key=lambda x: (x["J"], x["c"]))


def evaluate_accepted(acc):
    """Curves and the event-driven reference at the identified mu for the accepted candidate."""
    meas, fam, model, noise_s = load_candidate(acc["seed"], acc["guards"],
                                               ckpt_path(acc["seed"], acc["J"], acc["c"]))
    truth = meas["truth"]
    xi, j = model.predict(np.asarray(truth["t"]) / fam.t_unit)
    delta, v, _ = fam.si_state(xi)
    x = fam.lift(xi)
    ref_fam = pm.PinExtraction()
    ref = pm.reference_solution(acc["mu"], np.asarray(truth["t"]), fam=ref_fam)
    ref_events = [float(te) for te, _ in ref["events"]] if "events" in ref else None
    out = dict(curves=dict(t=truth["t"], delta=delta, v=v, x=x, j=j), reference=ref)
    out["reference_events"] = ref_events
    return out


def accept_record(rec):
    """The acceptance test of Section 3.4 for a stored candidate (recomputed from its defect and misfit)."""
    noise_s = pm.NOISE / pm.PinLift().ell
    return bool(rec["defect"]["delta"] <= cf.DELTA_TOL and rec["defect"]["rms"] <= max(cf.KAPPA * noise_s, RMS_FLOOR))


def report(seeds):
    recs_d = read_records()
    recs = list(recs_d.values())
    for rec in recs:                       # the acceptance test, recomputed from the stored defect and misfit
        if "failed" not in rec:
            rec["accepted"] = accept_record(rec)
    failed = [x for x in recs if "failed" in x]
    res = dict(settings=dict(T1=T1, T2=T2, N2=N2, j_max=J_MAX,
                             train_stage1=cf.TRAIN, width=cf.WIDTH, depth=cf.DEPTH, act=cf.ACT,
                             n_colloc=cf.N_COLLOC, lambda_phys=cf.LAMBDA_PHYS, delta_tol=cf.DELTA_TOL,
                             kappa=cf.KAPPA, rms_floor=RMS_FLOOR, noise=pm.NOISE, T=pm.T_WINDOW, mu_box=pm.MU_BOX,
                             mu_init="center of M", family=pm.PinLift(t_unit=T2).describe()),
               environment=hp.environment(), mujoco_events=pm.measurements(0)["events"], seeds={},
               n_records=len(recs), failed=failed)
    for seed in seeds:
        res["seeds"][str(seed)] = dict(accepted=algorithm1(recs, seed), candidates=candidates_of(recs, seed))
    accs = [res["seeds"][str(s)]["accepted"] for s in seeds if res["seeds"][str(s)]["accepted"]]
    true_g = list(pm.TRUE_GUARDS)
    summ = dict(n_seeds=len(seeds), n_accepted=len(accs),
                correct_structure=sum(1 for a in accs if a["guards"] == true_g),
                J_hat=[(a["J"] if a else None) for a in (res["seeds"][str(s)]["accepted"] for s in seeds)])
    if accs:
        def ms(vals):
            vals = np.asarray(vals, dtype=float)
            return dict(mean=float(vals.mean()), std=float(vals.std(ddof=1)) if len(vals) > 1 else 0.0,
                        min=float(vals.min()), max=float(vals.max()))
        ok = [a for a in accs if a["guards"] == true_g]
        if ok:
            summ.update(mu_s=ms([a["mu"][0] for a in ok]), mu_k=ms([a["mu"][1] for a in ok]),
                        rel_mu_s=ms([a["errors"]["mu"]["rel_mu_s"] for a in ok]),
                        rel_mu_k=ms([a["errors"]["mu"]["rel_mu_k"] for a in ok]),
                        max_event_error=ms([a["errors"]["events"]["max_abs"] for a in ok]),
                        rel_L2_delta=ms([a["errors"]["trajectory"]["rel_L2_delta"] for a in ok]),
                        rel_L2_v=ms([a["errors"]["trajectory"]["rel_L2_v"] for a in ok]),
                        delta=ms([a["defect"]["delta"] for a in ok]), rms_over_noise=ms([a["rms_over_noise"] for a in ok]))
    res["summary"] = summ
    s0 = res["seeds"].get(str(seeds[0]), {})
    if s0.get("accepted"):
        ev = evaluate_accepted(s0["accepted"])
        s0["reference_events_at_mu_hat"] = ev["reference_events"]
        meas = pm.measurements(seeds[0])
        best = s0["candidates"]
        np.savez(os.path.join(OUT, "pin_curves.npz"), t=ev["curves"]["t"], delta=ev["curves"]["delta"],
                 v=ev["curves"]["v"], x=ev["curves"]["x"], j=ev["curves"]["j"],
                 tk=np.asarray(meas["t"]), yk=np.asarray(meas["y"])[:, 0],
                 truth_delta=meas["truth"]["delta"], truth_v=meas["truth"]["v"], truth_x=meas["truth"]["x"],
                 truth_F=meas["truth"]["F"], truth_state=meas["truth"]["state"], truth_U=meas["truth"]["U"],
                 tau_hat=np.asarray(s0["accepted"]["tau"]), modes=np.array(list(s0["accepted"]["modes"])),
                 mujoco_events=np.array([te for te, _ in meas["events"]]),
                 cand_J=np.array([b["J"] for b in best]), cand_c=np.array([b["c"] for b in best]),
                 cand_last=np.array([b["guards"][-1] if b["guards"] else "" for b in best]),
                 cand_delta=np.array([b["defect"]["delta"] for b in best]),
                 cand_flow=np.array([b["defect"]["flow"] for b in best]),
                 cand_C=np.array([b["defect"]["C"] for b in best]),
                 cand_D=np.array([b["defect"]["D"] for b in best]),
                 cand_rms=np.array([b["rms_over_noise"] for b in best]),
                 cand_accepted=np.array([b["accepted"] for b in best]),
                 ref_delta=np.asarray(ev["reference"]["delta"]) if "delta" in ev["reference"] else np.zeros(0))
    hp.save_json(res, os.path.join(OUT, "pin.json"))
    log(f"report: {len(recs)} records ({len(failed)} failed); summary {json.dumps(summ)[:600]}")
    return res


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--seeds", type=int, nargs="*", default=list(SEEDS))
    ap.add_argument("--workers", type=int, default=7)
    ap.add_argument("--jmax", type=int, default=J_MAX, help="J_max of the first seed")
    ap.add_argument("--jmax-others", type=int, default=J_MAX - 1, help="J_max of the other seeds")
    ap.add_argument("--report", action="store_true", help="only rebuild pin.json / pin_curves.npz")
    args = ap.parse_args()
    if args.report:
        report(args.seeds)
        return
    done = read_records()
    tasks = [t for s in args.seeds for t in tasks_for(s, args.jmax if s == args.seeds[0] else args.jmax_others)
             if (t["seed"], t["J"], t["c"]) not in done]
    log(f"exp_pin: {len(tasks)} trainings to run ({len(done)} already done), {args.workers} workers; "
        f"T1 = {T1} s, T2 = {T2} s, N2 = {N2}, seeds {args.seeds}, J <= {args.jmax} "
        f"(first seed), {args.jmax_others} (others)")
    t0 = time.perf_counter()
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        futs = [pool.submit(train_candidate, t) for t in tasks]
        for k, f in enumerate(as_completed(futs)):
            rec = f.result()
            with open(RECORDS, "a") as fh:
                fh.write(json.dumps(rec, default=float) + "\n")
            if "failed" in rec:
                log(f"[{k + 1}/{len(tasks)}] seed {rec['seed']} J={rec['J']} c={rec['c']}: FAILED {rec['failed']}")
                continue
            d = rec["defect"]
            log(f"[{k + 1}/{len(tasks)}] seed {rec['seed']} J={rec['J']} {rec['modes']}: "
                f"delta {d['delta']:.3e} (flow {d['flow']:.1e}, jump {d['jump']:.1e}, guard {d['guard']:.1e}, "
                f"C {d['C']:.1e}, D {d['D']:.1e}) rms/noise {rec['rms_over_noise']:.2f} mu "
                f"({rec['mu'][0]:.4f}, {rec['mu'][1]:.4f}) {'ACCEPT' if rec['accepted'] else 'reject'} "
                f"[{rec['seconds']:.0f} s]")
    log(f"exp_pin: all trainings done in {time.perf_counter() - t0:.0f} s")
    report(args.seeds)


if __name__ == "__main__":
    main()
