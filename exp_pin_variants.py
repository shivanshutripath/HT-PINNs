"""exp_pin_variants.py -- Appendix D: why the pin family and the training of Section 5.2.

The correct structure of the first noise realization (guards breakaway, arrest, ..., breakaway,
exit), trained once each (the network seed and the initial jump times of this candidate in
exp_pin.py) in the natural units L, omega L, k L, with:
  lift_t1   the family of the paper (pin_model.PinLift) and the schedule of Table 1 with the
            time in seconds, without the continuation;
  delta_v0  the deflection delta = U - x as state variable (stick: delta' = U' - v), resets v+ = 0,
            with the two training stages of exp_pin.py;
  delta_id  the deflection as state variable and identity resets (the state and resets of the
            earlier paper), two stages;
  lift_id   the lift as state variable (PinLift) with identity resets, two stages.
Writes results/pin_variants/<variant>.json (defect, misfit and mu after each stage, errors).

    cd code && KMP_DUPLICATE_LIB_OK=TRUE python3 exp_pin_variants.py            # all four, 4 processes, ~15 min
    KMP_DUPLICATE_LIB_OK=TRUE python3 exp_pin_variants.py delta_id              # one variant
"""
import os

os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")

import sys
import time
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import torch

import config as cf
import exp_pin as ep
import hpinn as hp
import pin_model as pm

VARIANTS = ("lift_t1", "delta_v0", "delta_id", "lift_id")
J_TRUE = len(pm.TRUE_GUARDS)
SEED = 1000 * J_TRUE + 100 * pm.PinLift().candidates(J_TRUE).index(tuple(pm.TRUE_GUARDS))   # as in exp_pin.py
OUT = os.path.join(cf.RESULTS, "pin_variants")


class DeltaV0(pm.PinExtraction):
    """Deflection as state variable, resets v+ = 0 at breakaway and arrest."""

    def reset(self, mode, i, xi, mu):
        if i in ("breakaway", "arrest"):
            return torch.stack([xi[..., 0], 0.0 * xi[..., 1], xi[..., 2]], -1)
        return xi


class LiftId(pm.PinLift):
    """Lift as state variable, identity resets."""

    def reset(self, mode, i, xi, mu):
        return xi


def run(v):
    torch.set_num_threads(1)
    fam0 = pm.PinLift()
    units = dict(ell=fam0.ell, v_ref=fam0.v_ref, F_ref=fam0.F_ref)        # L, omega L, k L
    meas = pm.measurements(0)

    def build(tu):
        if v == "lift_t1":
            fam = pm.PinLift(t_unit=tu)
        elif v == "lift_id":
            fam = LiftId(t_unit=tu)
        elif v == "delta_v0":
            fam = DeltaV0(t_unit=tu, **units)
        else:
            fam = pm.PinExtraction(t_unit=tu, **units)
        t_s, y_s, ns = fam.scaled_data(meas)
        return fam, hp.HybridPINN(fam, pm.TRUE_GUARDS, t_s, y_s,
                                  **pm.model_kwargs(fam, noise=meas["noise"], seed=SEED)), ns

    t0 = time.perf_counter()
    tu1 = 1.0 if v == "lift_t1" else 0.01
    fam, m, ns = build(tu1)
    t = np.asarray(meas["t"])
    y = np.asarray(meas["y"]) / fam.ell
    m.set_jump_times(hp.segment_init_fast(t, y, len(pm.TRUE_GUARDS)) / tu1)
    hp.train(m, **cf.TRAIN)
    d1 = m.defect()
    out = dict(variant=v, seed=SEED, N2=ep.N2, stage1=dict(defect=d1, rms_over_noise=d1["rms"] / ns, mu=m.mu_value().tolist()))
    if v != "lift_t1":
        fam2, m2, _ = build(0.1)
        m2.load_state_dict({k: w for k, w in m.state_dict().items() if k not in ("t_data", "y_data")}, strict=False)
        hp.train(m2, n_adam=0, n_lbfgs=0, n_lbfgs_fixed=ep.N2)
        d2 = m2.defect()
        m, fam = m2, fam2
        out["stage2"] = dict(defect=d2, rms_over_noise=d2["rms"] / ns, mu=m2.mu_value().tolist())
    err = pm.candidate_errors(m, fam, meas)
    out.update(events=err["events"], trajectory=err["trajectory"], seconds=time.perf_counter() - t0)
    os.makedirs(OUT, exist_ok=True)
    hp.save_json(out, os.path.join(OUT, v + ".json"))
    last = out.get("stage2", out["stage1"])
    print(f"{v}: delta {last['defect']['delta']:.4f}, misfit/noise {last['rms_over_noise']:.2f}, "
          f"mu ({last['mu'][0]:.4f}, {last['mu'][1]:.4f}) [{out['seconds']:.0f} s]", flush=True)
    return out


if __name__ == "__main__":
    todo = sys.argv[1:] or list(VARIANTS)
    with ProcessPoolExecutor(max_workers=min(4, len(todo))) as pool:
        list(pool.map(run, todo))
