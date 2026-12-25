"""summarize_pin.py - one table of the pin revision experiments (results/variants/*.json).

For every variant: the returned J and whether the mode sequence is the true one,
theta and its errors, the largest event-time error, the errors of the unmeasured
velocity, the range of tolerances eps that would return the same J (from the best
loss of each J), the segmentation (initial) event-time errors, the constraint
violations at the returned solution, and the training time.
Writes results/variants/summary.json and prints a table.
"""
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
V = HERE / "results" / "variants"
ORDER = ["paper", "seed0", "seed1", "seed2", "noise50", "noise100", "rate250", "rate100", "colloc256",
         "lam0.1", "lam10", "uniform", "J10", "nominal_diag"]


def eps_range(loss_by_J, J):
    """Tolerances eps for which Algorithm 1 returns J: loss(J) < eps <= min_{J'<J} loss(J')."""
    lo = loss_by_J[str(J)]
    hi = min([loss_by_J[str(j)] for j in range(J) if str(j) in loss_by_J], default=float("inf"))
    return (lo, hi) if hi > lo else None


def load(name):
    if name == "paper":
        d = json.load(open(HERE / "results" / "pin_paper.json"))
        ref = d["reference"]
        return dict(variant="paper", J=d["J"], modes_correct=d["modes_correct"], theta=d["theta"],
                    theta_rel_err_pct={k: 100 * (d["theta"][k] - ref[k]) / ref[k] for k in ("mu_s", "mu_k")},
                    jump_time_err_ms=d["jump_time_error_ms"], loss=d["loss"], loss_by_J=d["loss_by_J"],
                    diagnostics={"rel_l2_delta": d["rel_l2"]["delta"], "rel_l2_v": d["rel_l2"]["v"]},
                    train_seconds_total=sum(r["seconds"] for r in d["record"]), n_trainings=len(d["record"]),
                    init_jump_time_err_ms=None, K=1481)
    f = V / f"{name}.json"
    return json.load(open(f)) if f.exists() else None


def main():
    rows = {}
    for name in ORDER:
        d = load(name)
        if d is None:
            continue
        dg = d.get("diagnostics", {})
        jumps = dg.get("jumps", [])
        row = dict(J=d["J"], modes_correct=d["modes_correct"],
                   mu_s=d["theta"]["mu_s"], mu_k=d["theta"]["mu_k"],
                   mu_s_err=d["theta_rel_err_pct"]["mu_s"], mu_k_err=d["theta_rel_err_pct"]["mu_k"],
                   max_event_err_ms=max(d["jump_time_err_ms"]) if d.get("jump_time_err_ms") else None,
                   max_init_err_ms=max(d["init_jump_time_err_ms"]) if d.get("init_jump_time_err_ms") else None,
                   loss=d["loss"], terms=d.get("terms"), rel_l2_delta=dg.get("rel_l2_delta"), rel_l2_v=dg.get("rel_l2_v"),
                   eps_range=eps_range(d["loss_by_J"], d["J"]) if len(d["loss_by_J"]) > 1 else None,
                   loss_by_J=d["loss_by_J"], K=d.get("K"),
                   train_seconds_total=d.get("train_seconds_total"), n_trainings=d.get("n_trainings"))
        if jumps:
            row["max_breakaway_guard_N"] = max(abs(j["guard_N"]) for j in jumps if "guard_N" in j)
            row["max_arrest_v_mps"] = max(j["v_minus_mps"] for j in jumps if "v_minus_mps" in j)
            row["max_arrest_net_minus_kinetic_N"] = max(j["net_minus_kinetic_N"] for j in jumps
                                                        if "net_minus_kinetic_N" in j)
            row["exit_gap_mm"] = [1e3 * j["exit_gap_m"] for j in jumps if "exit_gap_m" in j]
            row["max_reset_delta_um"] = max(abs(j["reset_delta_m"]) * 1e6 for j in jumps)
            row["max_reset_v_mmps"] = max(abs(j["reset_v_mps"]) * 1e3 for j in jumps)
            mins = [v for p in dg["pieces"] for k, v in p.items() if k.startswith("min_breakaway")]
            row["min_flow_breakaway_N"] = min(mins) if mins else None
            row["flow_rms_rel"] = dg.get("flow_rms_rel")
        rows[name] = row
    with open(V / "summary.json", "w") as f:
        json.dump(rows, f, indent=1, default=float)
    hdr = f"{'variant':12s} {'K':>5s} {'J':>2s} ok {'mu_s':>7s} {'err%':>6s} {'mu_k':>7s} {'err%':>6s} " \
          f"{'dtau':>5s} {'init':>5s} {'loss':>7s} {'eL2v':>6s} {'eps range':>17s} {'train s':>8s}"
    print(hdr)
    for name, r in rows.items():
        er = r["eps_range"]
        print(f"{name:12s} {str(r['K']):>5s} {r['J']:2d} {'Y' if r['modes_correct'] else 'N'}  "
              f"{r['mu_s']:7.4f} {r['mu_s_err']:6.2f} {r['mu_k']:7.4f} {r['mu_k_err']:6.2f} "
              f"{(r['max_event_err_ms'] or float('nan')):5.2f} {(r['max_init_err_ms'] or float('nan')):5.1f} "
              f"{r['loss']:7.3f} {(r['rel_l2_v'] or float('nan')):6.3f} "
              f"{('(%.2f, %.2f]' % er) if er else '-':>17s} {(r['train_seconds_total'] or 0):8.0f}")
    print("\nconstraint violations at the returned solutions:")
    for name, r in rows.items():
        if "max_breakaway_guard_N" in r:
            print(f"  {name:12s} |breakaway guard| <= {r['max_breakaway_guard_N']:.3f} N, arrest v- <= "
                  f"{r['max_arrest_v_mps']:.2e} m/s, net-Fk <= {r['max_arrest_net_minus_kinetic_N']:.2f} N, "
                  f"exit gap {['%.3f' % g for g in r['exit_gap_mm']]} mm, reset |d delta| <= "
                  f"{r['max_reset_delta_um']:.3f} um, |d v| <= {r['max_reset_v_mmps']:.3f} mm/s, "
                  f"min flow breakaway guard {r['min_flow_breakaway_N']:.3f} N, flow rms {r['flow_rms_rel']}")
    print("\nloss by J:")
    for name, r in rows.items():
        print(f"  {name:12s}", {k: round(v, 2) for k, v in r["loss_by_J"].items()})


if __name__ == "__main__":
    main()
