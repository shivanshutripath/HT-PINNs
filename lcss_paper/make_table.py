"""make_table.py - every number of the revision (Table I of the revised paper and
the rebuttal), collected from the result files of the revision experiments.

Reads
  bouncing_ball/results/ball_paper.json            the submitted paper's ball runs
  bouncing_ball/results/variants/*.json            ball_variants.py
  pin_extraction/results/pin_paper.json            the submitted paper's pin run
  pin_extraction/results/variants/*.json           pin_variants.py
  pin_extraction/results/single/*.json             pin_single.py
  pin_extraction/results/onenet/*.json             pin_onenet.py, pin_fourier.py
  pin_extraction/results/budget/*.json             pin_budget.py
  model_based/results/summary.json                 model_based/shooting.py
Writes results/summary_revision.json and prints the rows.
Usage: python3 make_table.py
"""
import glob
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
OUT = HERE / "results"


def load(path):
    path = HERE / path
    return json.load(open(path)) if path.exists() else None


def rng(xs, fmt="{:.2f}"):
    xs = [x for x in xs if x is not None]
    if not xs:
        return "n/a"
    lo, hi = min(xs), max(xs)
    return fmt.format(lo) if abs(hi - lo) < 1e-12 else f"{fmt.format(lo)}--{fmt.format(hi)}"


def eps_range(loss_by_J, J):
    lo = loss_by_J[str(J)]
    hi = min([loss_by_J[str(j)] for j in range(J) if str(j) in loss_by_J], default=float("inf"))
    return [lo, hi]


def ball():
    out = {}
    paper = load("bouncing_ball/results/ball_paper.json")
    runs = paper["runs"]
    out["paper"] = dict(J=[r["J"] for r in runs], e=[r["e"] for r in runs],
                        e_err_pct=[r["e_rel_error_pct"] for r in runs],
                        max_dt_ms=[max(r["jump_time_error_ms"]) for r in runs],
                        rel_l2_v_pct=[100 * r["rel_l2_v"] for r in runs],
                        rel_l2_h_pct=[100 * r["rel_l2_h"] for r in runs],
                        seconds=[r["seconds"] for r in runs],
                        loss_J4=[r["loss_by_J"]["4"] for r in runs], loss_J3=[r["loss_by_J"]["3"] for r in runs],
                        eps_range_all_seeds=[max(r["loss_by_J"]["4"] for r in runs),
                                             min(r["loss_by_J"]["3"] for r in runs)],
                        data_only_rel_l2_v_pct=[100 * r["smooth_fit"]["rel_l2_v"] for r in runs],
                        data_only_impacts=[r["smooth_fit"]["impacts"] for r in runs],
                        smooth_pinn_loss=[r["smooth_pinn"]["loss"] for r in runs])
    groups = {}
    for f in sorted(glob.glob(str(HERE / "bouncing_ball/results/variants/*.json"))):
        d = json.load(open(f))
        if d.get("kind") != "alg1":
            continue
        name = Path(f).stem
        g = name.rsplit("_s", 1)[0] if "_s" in name else name
        groups.setdefault(g, []).append(d)
    for g, ds in groups.items():
        out[g] = dict(seeds=[d["spec"]["seed"] for d in ds], J=[d["J"] for d in ds], e=[d["e"] for d in ds],
                      e_err_pct=[d["e_rel_error_pct"] for d in ds],
                      max_dt_ms=[d.get("max_jump_time_error_ms") for d in ds],
                      rel_l2_v_pct=[100 * d["rel_l2_v"] for d in ds], rel_l2_h_pct=[100 * d["rel_l2_h"] for d in ds],
                      returned_loss=[d["loss_by_J"][str(d["J"])] for d in ds],
                      loss_by_J=[d["loss_by_J"] for d in ds], seconds=[d["seconds"] for d in ds])
    dp = load("bouncing_ball/results/variants/dp_init.json")
    if dp:
        out["dp_init_max_err_ms"] = [r["init_max_error_ms"] for r in dp["nominal"]]
    sp = load("bouncing_ball/results/variants/spurious_s0.json")
    if sp:
        out["spurious_best_loss"] = {J: b["best_loss"] for J, b in sp["best_by_J"].items()}
    c = load("bouncing_ball/results/variants/constraints_nominal.json")
    if c:
        c = c["constraints"]
        out["constraints"] = {k: c[k] for k in ("max_abs_guard_mm", "max_abs_reset_h_mm", "max_abs_reset_v_mm_s",
                                                "min_h_mm", "flow_rms_rel_time_weighted", "e_inside_bounds")}
    return out


def pin():
    out = {}
    s = load("pin_extraction/results/variants/summary.json")
    if s:
        for name, r in s.items():
            out[name] = {k: r.get(k) for k in
                         ("K", "J", "modes_correct", "mu_s", "mu_k", "mu_s_err", "mu_k_err", "max_event_err_ms",
                          "max_init_err_ms", "loss", "rel_l2_delta", "rel_l2_v", "eps_range", "loss_by_J",
                          "max_breakaway_guard_N", "max_arrest_v_mps", "exit_gap_mm", "max_reset_delta_um",
                          "max_reset_v_mmps", "min_flow_breakaway_N", "train_seconds_total", "n_trainings", "terms")}
    single = {}
    for f in sorted(glob.glob(str(HERE / "pin_extraction/results/single/b*.json"))):
        b = json.load(open(f))
        single[Path(f).stem] = dict(loss=b["loss"], theta=b.get("theta"), err=b.get("theta_rel_err_pct"),
                                    rel_l2=b["rel_l2"], slips=b.get("slips", {}).get("n"), seconds=b["seconds"])
    out["single"] = single
    # Algorithm 1 with one network of t/T in place of the per-piece networks (pin_onenet.py)
    keys = ("J", "guards", "modes_correct", "loss", "terms", "theta", "theta_rel_err_pct", "jump_time_err_ms",
            "rel_l2_delta", "rel_l2_v")
    one = {}
    for f in sorted(glob.glob(str(HERE / "pin_extraction/results/onenet/seed*.json"))):
        d = json.load(open(f))
        one[Path(f).stem] = dict(J=d["J"], rule=d["rule"], n_weights=d["architecture"]["n_weights"],
                                 n_colloc_per_piece=d["config"]["n_colloc"],
                                 chosen={k: d["chosen"][k] for k in keys},
                                 true_sequence={k: d["true_sequence"][k] for k in keys} if d["true_sequence"] else None,
                                 true_sequence_losses=d["true_sequence_losses"], loss_by_J=d["loss_by_J"],
                                 wall_seconds=d["wall_seconds"], train_seconds_total=d["train_seconds_total"],
                                 n_trainings=d["n_trainings"],
                                 seconds_range=[min(e["seconds"] for e in d["record"]),
                                                max(e["seconds"] for e in d["record"])])
    out["onenet"] = one
    diag = {}
    for f in sorted(glob.glob(str(HERE / "pin_extraction/results/onenet/diag_*.json"))):
        d = json.load(open(f))
        b = d["best"]
        diag[d["variant"]] = dict(losses=d["losses"], best_loss=b["loss"], terms=b["terms"],
                                  theta_rel_err_pct=b["theta_rel_err_pct"], max_event_err_ms=max(b["jump_time_err_ms"]),
                                  rel_l2_delta=b["rel_l2_delta"], rel_l2_v=b["rel_l2_v"], n_weights=b["n_weights"])
    out["onenet_diag"] = diag
    # the single network with Fourier features (pin_fourier.py)
    fourier = {}
    for f in sorted(glob.glob(str(HERE / "pin_extraction/results/onenet/fourier_*.json"))):
        d = json.load(open(f))
        b = d["best"]
        fourier[d["variant"]] = dict(losses=d["losses"], best_loss=b["loss"], terms=b["terms"], J=b["J"],
                                     theta_rel_err_pct=b["theta_rel_err_pct"],
                                     max_event_err_ms=max(b["jump_time_err_ms"]) if b["jump_time_err_ms"] else None,
                                     rel_l2_v=b["rel_l2_v"], n_weights=d["n_weights"], n_colloc=b["n_colloc"],
                                     flow_on_2960_per_piece=b["flow_on_2960_per_piece"])
    out["fourier"] = fourier
    # longer training of selected candidates (pin_budget.py)
    budget = {}
    for f in sorted(glob.glob(str(HERE / "pin_extraction/results/budget/*.json"))):
        d = json.load(open(f))
        budget[d["task"]] = {k: d[k] for k in ("stored_loss", "reproduces_stored", "extra_evaluations", "loss_after",
                                               "terms_after", "theta_rel_err_pct_after", "n_colloc",
                                               "flow_after_on_576_per_piece", "flow_after_on_2960_per_piece")}
    out["budget"] = budget
    return out


def shooting():
    s = load("model_based/results/summary.json")
    if not s:
        return {}
    out = dict(ball=[dict(seed=b["seed"], local={k: b["local"][k] for k in
                                                 ("e", "e_rel_error_pct", "impacts", "max_impact_time_error_ms",
                                                  "rel_l2_v", "n_sim", "wall_s", "cpu_s")},
                          multistart_all_converged=b["multistart"]["n_starts_within_1pct_of_best_cost"])
                     for b in s["ball"]])
    out["pin"] = [{k: r.get(k) for k in ("seed", "method", "mu_s", "mu_k", "n_events", "sequence_correct",
                                         "max_event_time_error_ms", "cost", "rel_l2_delta", "rel_l2_v", "n_sim",
                                         "wall_s", "cpu_s")} for r in s["pin"]["runs"]]
    out["pin_validation"] = {k: s["pin"]["validation"][k] for k in ("max_abs_event_time_error_ms", "rel_l2_delta")}
    out["pin_landscape"] = s["pin"]["landscape_seed0"]["local_minima"]["n_total"]
    return out


def main():
    OUT.mkdir(exist_ok=True)
    res = dict(ball=ball(), pin=pin(), shooting=shooting())
    with open(OUT / "summary_revision.json", "w") as f:
        json.dump(res, f, indent=1, default=float)
    b = res["ball"]
    print("BALL")
    for g in ["paper", "nominal_rerun", "noise2", "noise5", "K25", "uniform", "lam1", "lam100"]:
        if g in b:
            r = b[g]
            print(f"  {g:14s} J={r['J']}  e err % {rng(r['e_err_pct'], '{:.3f}')}  max dt ms {rng(r['max_dt_ms'])}  "
                  f"v % {rng(r['rel_l2_v_pct'], '{:.1f}')}  h % {rng(r['rel_l2_h_pct'], '{:.2f}')}"
                  + (f"  loss {rng(r['returned_loss'])}" if "returned_loss" in r else ""))
    print("  eps range, paper seeds:", b["paper"]["eps_range_all_seeds"])
    for k in ("dp_init_max_err_ms", "spurious_best_loss", "constraints"):
        if k in b:
            print(f"  {k}: {b[k]}")
    print("PIN")
    for name, r in res["pin"].items():
        if name in ("single", "onenet", "onenet_diag", "fourier", "budget"):
            continue
        er = r.get("eps_range")
        print(f"  {name:12s} K={r['K']} J={r['J']} ok={r['modes_correct']} mu_s {r['mu_s']:.4f} ({r['mu_s_err']:+.2f}%) "
              f"mu_k {r['mu_k']:.4f} ({r['mu_k_err']:+.2f}%) dtau {r['max_event_err_ms']} ms  "
              f"v {100 * (r['rel_l2_v'] or float('nan')):.1f}%  delta {100 * (r['rel_l2_delta'] or float('nan')):.2f}%  "
              f"loss {r['loss']:.2f}  eps {er}  train s {r['train_seconds_total']:.0f}")
    for name, r in res["pin"]["onenet"].items():
        ch, ts = r["chosen"], r["true_sequence"]
        print(f"  onenet {name}: J={r['J']} ({r['rule']}), loss {ch['loss']:.2f}, theta err % {ch['theta_rel_err_pct']}; "
              f"true sequence loss {ts['loss']:.1f}, theta err % {ts['theta_rel_err_pct']}, max event err "
              f"{max(ts['jump_time_err_ms']):.0f} ms; {r['n_weights']} weights; wall {r['wall_seconds']:.0f} s")
    for name, r in res["pin"]["onenet_diag"].items():
        print(f"  onenet check {name}: best loss {r['best_loss']:.1f} {r['terms']}, theta err % {r['theta_rel_err_pct']}, "
              f"max event err {r['max_event_err_ms']:.1f} ms, v {100 * r['rel_l2_v']:.0f} %")
    print("SHOOTING")
    for r in res["shooting"].get("ball", []):
        print("  ball", r)
    for r in res["shooting"].get("pin", []):
        print("  pin ", r)


if __name__ == "__main__":
    main()
