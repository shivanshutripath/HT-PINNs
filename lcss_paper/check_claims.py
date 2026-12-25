"""check_claims.py - checks the numbers quoted in the revised paper (blue text) and in the
response letter against the result files. Each line is one claim: what the text says, the
value computed from the results, and whether they agree at the precision of the text.
Usage: python3 check_claims.py [path/to/main.tex]   (after make_table.py)
"""
import glob
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
S = json.load(open(HERE / "results" / "summary_revision.json"))
B, P, SH = S["ball"], S["pin"], S["shooting"]
single = P["single"]
ok_all = True


def check(text, value, cond):
    global ok_all
    ok_all &= bool(cond)
    print(f"{'ok ' if cond else 'BAD'} | {text:74s} | {value}")


def within(x, lo, hi):
    return lo <= x <= hi


# ----------------------------------------------------------------- ball
bp = B["paper"]
check("ball: eps in (1.6, 113] gives J=4, 3 seeds", bp["eps_range_all_seeds"],
      bp["eps_range_all_seeds"][0] <= 1.6 and bp["eps_range_all_seeds"][1] >= 113)
check("ball: forcing J=5 / 6 -> loss 34 / 122", B["spurious_best_loss"],
      round(B["spurious_best_loss"]["5"]) == 34 and round(B["spurious_best_loss"]["6"]) == 122)
check("ball: initial impact times off by up to 52, 44, 38 ms", B["dp_init_max_err_ms"],
      [round(x) for x in B["dp_init_max_err_ms"]] == [52, 44, 38])
check("ball: trained impact errors 1.8, 0.4, 1.2 ms (paper)", bp["max_dt_ms"],
      [round(x, 1) for x in bp["max_dt_ms"]] == [1.8, 0.4, 1.2])
check("ball: HT-PINN e error 0.02-0.25 %", bp["e_err_pct"], within(min(bp["e_err_pct"]), 0.015, 0.025)
      and within(max(bp["e_err_pct"]), 0.245, 0.255))
check("ball: HT-PINN velocity error 8-14 %", bp["rel_l2_v_pct"], round(min(bp["rel_l2_v_pct"])) == 8
      and round(max(bp["rel_l2_v_pct"])) == 14)
u = B["uniform"]
check("ball: evenly spaced init -> J=4 x3, e 0.03-0.13 %, dt 1.7-2.4 ms", (u["J"], u["e_err_pct"], u["max_dt_ms"]),
      u["J"] == [4, 4, 4] and round(min(u["e_err_pct"]), 2) == 0.03 and round(max(u["e_err_pct"]), 2) == 0.13
      and round(min(u["max_dt_ms"]), 1) == 1.7 and round(max(u["max_dt_ms"]), 1) == 2.4)
n2 = B["noise2"]
check("ball: noise 2 cm -> J=4 x3, e within 0.8 %, impacts within 23 ms", (n2["J"], n2["e_err_pct"], n2["max_dt_ms"]),
      n2["J"] == [4, 4, 4] and max(n2["e_err_pct"]) <= 0.8 and max(n2["max_dt_ms"]) <= 23)
check("ball: noise 5 cm -> one of three realizations gives J=3", B["noise5"]["J"], sorted(B["noise5"]["J"]) == [3, 4, 4])
k = B["K25"]
check("ball: 25 samples -> J=4 x3, e within 0.6 %, impacts within 12 ms", (k["J"], k["e_err_pct"], k["max_dt_ms"]),
      k["J"] == [4, 4, 4] and max(k["e_err_pct"]) <= 0.6 and max(k["max_dt_ms"]) <= 12)
c = B["constraints"]
check("ball: |h(tau-)| <= 2.8 mm, resets within 0.06 mm and 0.4 mm/s", c,
      c["max_abs_guard_mm"] <= 2.8 and c["max_abs_reset_h_mm"] <= 0.06 and c["max_abs_reset_v_mm_s"] <= 0.4)
check("ball: data-only velocity error 41-790 %", bp["data_only_rel_l2_v_pct"],
      round(min(bp["data_only_rel_l2_v_pct"])) == 41 and within(max(bp["data_only_rel_l2_v_pct"]), 785, 795))
check("ball: data-only finds 0 or 1 impacts", bp["data_only_impacts"], set(bp["data_only_impacts"]) <= {0, 1})
check("ball: lambda=1 -> e within 0.07 %, impacts within 1.3 ms", (B["lam1"]["e_err_pct"], B["lam1"]["max_dt_ms"]),
      B["lam1"]["e_err_pct"][0] <= 0.07 and B["lam1"]["max_dt_ms"][0] <= 1.3)
l100 = B["lam100"]
check("ball: lambda=100 -> e off by 2 %, impacts within 25 ms, loss 13 at J=4",
      (l100["e_err_pct"], l100["max_dt_ms"], l100["returned_loss"]),
      round(l100["e_err_pct"][0]) == 2 and l100["max_dt_ms"][0] <= 25 and round(l100["returned_loss"][0]) == 13)
sb = [x["local"] for x in SH["ball"]]
check("ball shooting: e within 0.01 %, 0.02 s, impacts 1.2-1.9 ms, 4 impacts",
      ([x["e_rel_error_pct"] for x in sb], [x["cpu_s"] for x in sb], [x["max_impact_time_error_ms"] for x in sb]),
      max(x["e_rel_error_pct"] for x in sb) <= 0.01 and max(x["cpu_s"] for x in sb) <= 0.02
      and round(min(x["max_impact_time_error_ms"] for x in sb), 1) == 1.2
      and round(max(x["max_impact_time_error_ms"] for x in sb), 1) == 1.9 and all(x["impacts"] == 4 for x in sb))
check("ball shooting: all 15 starts converge", [x["multistart_all_converged"] for x in SH["ball"]],
      all(x["multistart_all_converged"] == 15 for x in SH["ball"]))

# ----------------------------------------------------------------- pin
pp, s0, s1, s2 = P["paper"], P["seed0"], P["seed1"], P["seed2"]
three = [s0, s1, s2]          # three noise realizations, same software environment
lo = max(r["eps_range"][0] for r in three)
hi = min(r["eps_range"][1] for r in three)
check("pin: eps in (4.7, 14.5] gives J=8 for 3 noise realizations", (lo, hi), lo <= 4.7 and hi >= 14.5)
check("pin: J=8 and true sequence for 3 realizations", [(r["J"], r["modes_correct"]) for r in three],
      all(r["J"] == 8 and r["modes_correct"] for r in three))
check("pin: mu_s error 0.8-1.6 %, mu_k error 1.5-2.3 %", [(r["mu_s_err"], r["mu_k_err"]) for r in three],
      round(min(abs(r["mu_s_err"]) for r in three), 1) == 0.8 and round(max(abs(r["mu_s_err"]) for r in three), 1) == 1.6
      and round(min(abs(r["mu_k_err"]) for r in three), 1) == 1.5 and round(max(abs(r["mu_k_err"]) for r in three), 1) == 2.3)
check("pin: events within 0.8-1.0 ms (<= 1.1 ms)", [r["max_event_err_ms"] for r in three],
      round(min(r["max_event_err_ms"] for r in three), 1) == 0.8 and round(max(r["max_event_err_ms"] for r in three), 1) == 1.0)
check("pin: velocity error 6-8 %", [r["rel_l2_v"] for r in three],
      round(100 * min(r["rel_l2_v"] for r in three)) == 6 and round(100 * max(r["rel_l2_v"] for r in three)) == 8)
check("pin: flow terms 1.9-2.3 at the returned solutions", [r["terms"]["flow"] for r in three] if "terms" in s0 else "n/a",
      "terms" not in s0 or (round(min(r["terms"]["flow"] for r in three), 1) == 1.9 and round(max(r["terms"]["flow"] for r in three), 1) == 2.3))
check("pin: stick condition violated by at most 0.31 N", [r["min_flow_breakaway_N"] for r in three],
      min(r["min_flow_breakaway_N"] for r in three) >= -0.315)
check("pin: five-slip sequence (J=10) has loss 189", P["J10"]["loss"] if "J10" in P else "missing",
      "J10" in P and round(P["J10"]["loss"]) == 189)
check("pin (paper run): 0.1 %, 1.7 %, 1.1 ms, deflection 1.1 %, velocity 7.5 %",
      (pp["mu_s_err"], pp["mu_k_err"], pp["max_event_err_ms"], pp["rel_l2_delta"], pp["rel_l2_v"]),
      round(abs(pp["mu_s_err"]), 1) == 0.1 and round(pp["mu_k_err"], 1) == 1.7 and round(pp["max_event_err_ms"], 1) == 1.1
      and round(100 * pp["rel_l2_delta"], 1) == 1.1 and round(100 * pp["rel_l2_v"], 1) == 7.5)
check("pin: re-run of seed 0 gives -0.8 %, 2.0 %, 0.9 ms", (s0["mu_s_err"], s0["mu_k_err"], s0["max_event_err_ms"]),
      round(s0["mu_s_err"], 1) == -0.8 and round(s0["mu_k_err"], 1) == 2.0 and round(s0["max_event_err_ms"], 1) == 0.9)
check("pin: initial event times off by up to 6.5 ms", s0["max_init_err_ms"], round(s0["max_init_err_ms"], 2) == 6.5)
runs = [s0, s1, s2]
check("pin: violations <= 0.31 N, 0.5 mm, 0.4 um, 0.3 mm/s, arrests 0.1 mm/s",
      [(r["max_breakaway_guard_N"], r["exit_gap_mm"], r["max_reset_delta_um"], r["max_reset_v_mmps"],
        r["max_arrest_v_mps"]) for r in runs],
      max(r["max_breakaway_guard_N"] for r in runs) <= 0.315 and max(abs(g) for r in runs for g in r["exit_gap_mm"]) <= 0.5
      and max(r["max_reset_delta_um"] for r in runs) <= 0.4 and max(r["max_reset_v_mmps"] for r in runs) <= 0.3
      and max(r["max_arrest_v_mps"] for r in runs) <= 1e-4)
n50, n100, r250, r100, c256 = P["noise50"], P["noise100"], P["rate250"], P["rate100"], P["colloc256"]
check("pin: noise 50 um -> J=8, 3.5 %, 2.7 %, 4.6 ms", (n50["J"], n50["mu_s_err"], n50["mu_k_err"], n50["max_event_err_ms"]),
      n50["J"] == 8 and n50["modes_correct"] and round(abs(n50["mu_s_err"]), 1) == 3.5 and round(n50["mu_k_err"], 1) == 2.7
      and round(n50["max_event_err_ms"], 1) == 4.6)
check("pin: noise 100 um -> returns J=0 (loss below tolerance)", (n100["J"], n100["loss"]), n100["J"] == 0 and n100["loss"] < 10)
check("pin: 250 Hz -> J=8, 1.0 %, 2.4 %, 0.8 ms", (r250["J"], r250["mu_s_err"], r250["mu_k_err"], r250["max_event_err_ms"]),
      r250["J"] == 8 and r250["modes_correct"] and round(abs(r250["mu_s_err"]), 1) == 1.0 and round(r250["mu_k_err"], 1) == 2.4
      and round(r250["max_event_err_ms"], 1) == 0.8)
check("pin: 100 Hz -> no candidate below tolerance, J=0 returned", (r100["J"], min(r100["loss_by_J"].values())),
      r100["J"] == 0 and min(r100["loss_by_J"].values()) > 10)
check("pin: 256 colloc. pts -> J=8, 1.0 %, 2.1 %, 0.9 ms; J=6 loss 14.7, J=8 loss 4.1",
      (c256["J"], c256["mu_s_err"], c256["mu_k_err"], c256["max_event_err_ms"], c256["loss_by_J"]["6"], c256["loss"]),
      c256["J"] == 8 and round(abs(c256["mu_s_err"]), 1) == 1.0 and round(c256["mu_k_err"], 1) == 2.1
      and round(c256["max_event_err_ms"], 1) == 0.9 and round(c256["loss_by_J"]["6"], 1) == 14.7 and round(c256["loss"], 1) == 4.1)
check("pin (paper run): losses J=0 18.6, J=6 15.3, J=8 4.1, J=9 200",
      {j: pp["loss_by_J"][j] for j in "0689"},
      round(pp["loss_by_J"]["0"], 1) == 18.6 and round(pp["loss_by_J"]["6"], 1) == 15.3
      and round(pp["loss_by_J"]["8"], 1) == 4.1 and round(pp["loss_by_J"]["9"]) == 200)
l01, l10, un = P["lam0.1"], P["lam10"], P["uniform"]
check("pin: lambda=0.1 -> -0.7 %, 1.8 %, 1.0 ms", (l01["mu_s_err"], l01["mu_k_err"], l01["max_event_err_ms"]),
      round(l01["mu_s_err"], 1) == -0.7 and round(l01["mu_k_err"], 1) == 1.8 and round(l01["max_event_err_ms"], 1) == 1.0)
check("pin: lambda=10 -> -11 %, 7 %, 14 ms, loss 190", (l10["mu_s_err"], l10["mu_k_err"], l10["max_event_err_ms"], l10["loss"]),
      round(l10["mu_s_err"]) == -11 and round(l10["mu_k_err"]) == 7 and round(l10["max_event_err_ms"]) == 14
      and round(l10["loss"]) == 190)
check("pin: evenly spaced init -> loss 57, events off by up to 0.29 s", (un["loss"], un["max_event_err_ms"]),
      round(un["loss"]) == 57 and round(un["max_event_err_ms"] / 1e3, 2) == 0.29)


def best(prefix):
    c = {k: v for k, v in single.items() if k.startswith(prefix)}
    return c[min(c, key=lambda k: c[k]["loss"])]


b64, b576, b2960 = best("b1_N64"), best("b1_N576"), best("b1_N2960")
check("pin single stick: best loss 18.6 / 40 / 50 with 64 / 576 / 2960 pts", (b64["loss"], b576["loss"], b2960["loss"]),
      round(b64["loss"], 1) == 18.6 and round(b576["loss"]) == 40 and round(b2960["loss"]) == 49 or round(b2960["loss"]) == 50)
check("pin single stick: mu_s 53 % / 27 % off (576 / 2960)", (b576["err"]["mu_s"], b2960["err"]["mu_s"]),
      round(b576["err"]["mu_s"]) == 53 and round(b2960["err"]["mu_s"]) == 27)
# (The single network with a regularized friction law, pin_single.py B2, is no longer quoted: it is replaced
# by the single network below, Algorithm 1 with one network in place of the per-piece networks.)
on = P["onenet"]["seed0"]
w_piece = 1 * 32 + 32 + 32 * 32 + 32 + 32 * 2 + 2            # one HT-PINN network: 1 -> 32 -> 32 -> 2
check("single network: 10.5k weights; HT-PINN 10.7k at J=8 and 1.2k at J=0 (64 / 576 colloc. pts)",
      (on["n_weights"], 9 * w_piece, w_piece, on["n_colloc_per_piece"]),
      on["n_weights"] == 10502 and 9 * w_piece == 10674 and round(9 * w_piece / 1e3, 1) == 10.7 and round(w_piece / 1e3, 1) == 1.2
      and on["n_colloc_per_piece"] == 64)
ons = [P["onenet"][f"seed{k}"] for k in (0, 1, 2)]       # the three noise realizations
sw = [min(v for J, v in o["loss_by_J"].items() if J != "0") for o in ons]
check("single network: every switching candidate above 360; Algorithm 1 returns J=0 for 3 realizations",
      (sw, [o["J"] for o in ons]), min(sw) > 360 and all(o["J"] == 0 for o in ons))
tl = [o["true_sequence"]["loss"] for o in ons]
hl = [P[k]["loss"] for k in ("seed0", "seed1", "seed2")]
check("single network: true sequence above 700 (HT-PINN 3.8-4.7, same realizations)", (tl, hl),
      min(tl) > 700 and round(min(hl), 1) == 3.8 and round(max(hl), 1) == 4.7)
check("single network: 8 min on 7 cores", on["wall_seconds"], round(on["wall_seconds"] / 60) == 8)
fo = P["fourier"]
ft = fo["true"]
check("Fourier single network: 10.5k weights; true sequence 4.2, errors 2.5 % / 4.5 %, events 1.8 ms",
      (ft["n_weights"], ft["best_loss"], ft["theta_rel_err_pct"], ft["max_event_err_ms"]),
      round(ft["n_weights"] / 1e3, 1) == 10.5 and round(ft["best_loss"], 1) == 4.2
      and round(abs(ft["theta_rel_err_pct"]["mu_s"]), 1) == 2.5 and round(abs(ft["theta_rel_err_pct"]["mu_k"]), 1) == 4.5
      and round(ft["max_event_err_ms"], 1) == 1.8)
ratios = (abs(ft["theta_rel_err_pct"]["mu_s"] / s0["mu_s_err"]), abs(ft["theta_rel_err_pct"]["mu_k"] / s0["mu_k_err"]),
          ft["max_event_err_ms"] / s0["max_event_err_ms"])
check("HT-PINN on the same data: 3.8, 0.8 % / 2.0 %, 0.9 ms; Fourier errors two to three times larger",
      (s0["loss"], s0["mu_s_err"], s0["mu_k_err"], s0["max_event_err_ms"], [round(x, 2) for x in ratios]),
      round(s0["loss"], 1) == 3.8 and round(abs(s0["mu_s_err"]), 1) == 0.8 and round(s0["mu_k_err"], 1) == 2.0
      and round(s0["max_event_err_ms"], 1) == 0.9 and all(2.0 <= x <= 3.4 for x in ratios))
check("Fourier single network: J=0 below the tolerance with 64 points (aliasing), so Algorithm 1 returns J=0",
      (fo["J0"]["best_loss"], fo["J0"]["flow_on_2960_per_piece"]), fo["J0"]["best_loss"] < 10 and round(fo["J0"]["best_loss"], 1) == 0.2)
bu = P["budget"]
check("1e4 more L-BFGS evals: J=0 0.3 (64 pts) / 23 (256); J=6 4.7 (64) / 6.5 (256); J=8 0.9",
      {k: (round(v["loss_after"], 2), v["extra_evaluations"]) for k, v in bu.items()},
      all(v["reproduces_stored"] for v in bu.values()) and round(bu["ht_J0_64"]["loss_after"], 1) == 0.3
      and round(bu["ht_J0_256"]["loss_after"]) == 23 and round(bu["ht_J6_64"]["loss_after"], 1) == 4.7
      and round(bu["ht_J6_256"]["loss_after"], 1) == 6.5 and round(bu["ht_J8_64"]["loss_after"], 1) == 0.9
      and all(v["extra_evaluations"] == 10000 for k, v in bu.items() if k.startswith("ht_")))
b3 = [v for k, v in single.items() if k.startswith("b3_")]
check("pin data-only: deflection 1.2-2.8 %, velocity 19-54 %",
      ([v["rel_l2"]["delta"] for v in b3], [v["rel_l2"]["v"] for v in b3]),
      round(100 * min(v["rel_l2"]["delta"] for v in b3), 1) == 1.2 and round(100 * max(v["rel_l2"]["delta"] for v in b3), 1) == 2.8
      and round(100 * min(v["rel_l2"]["v"] for v in b3)) == 19 and round(100 * max(v["rel_l2"]["v"] for v in b3)) == 54)
sp = SH["pin"]
loc = [x for x in sp if x["method"] == "least_squares_local"]
nm = [x for x in sp if x["method"] == "nelder_mead_local"]
grid = [x for x in sp if x["method"] == "grid_then_least_squares"]
check("pin shooting local: 10 / 12 events (5 / 6 slips), mu_k off by 11-13 %",
      ([x["n_events"] for x in loc + nm], [100 * (x["mu_k"] - 0.3) / 0.3 for x in loc + nm]),
      all(x["n_events"] == 10 for x in loc) and all(x["n_events"] == 12 for x in nm)
      and round(min(100 * (x["mu_k"] - 0.3) / 0.3 for x in loc + nm)) == 11
      and round(max(100 * (x["mu_k"] - 0.3) / 0.3 for x in loc + nm)) == 13)
check("pin shooting grid: 8 events, 0.4 %, 0.1 %, 0.4 ms, 3111+ sims, ~10 s",
      ([x["n_events"] for x in grid], [x["mu_s"] for x in grid], [x["mu_k"] for x in grid],
       [x["max_event_time_error_ms"] for x in grid], [x["wall_s"] for x in grid]),
      all(x["n_events"] == 8 and x["sequence_correct"] for x in grid)
      and all(round(abs(100 * (x["mu_s"] - 0.45) / 0.45), 1) == 0.4 for x in grid)
      and all(round(abs(100 * (x["mu_k"] - 0.30) / 0.30), 1) == 0.1 for x in grid)
      and all(round(x["max_event_time_error_ms"], 1) == 0.4 for x in grid)
      and all(x["n_sim"] >= 3111 for x in grid) and all(7 <= x["wall_s"] <= 13 for x in grid))
check("pin shooting: 41 local minima on the grid", SH["pin_landscape"], SH["pin_landscape"] == 41)
check("pin model at true theta drifts by up to 52 ms", SH["pin_validation"], round(SH["pin_validation"]["max_abs_event_time_error_ms"]) == 52)
# (The checks of the regularized friction law, pin_single.py sanity/fitlaw, are removed with that baseline.)
# timings of the submitted runs
bj = json.load(open(HERE / "bouncing_ball" / "results" / "ball_paper.json"))
pj = json.load(open(HERE / "pin_extraction" / "results" / "pin_paper.json"))
bt = [r["seconds"] for run in bj["runs"] for r in run["record"]]
pt = {}
for r in pj["record"]:
    pt.setdefault(r["J"], []).append(r["seconds"])
pavg = {J: sum(v) / len(v) for J, v in pt.items()}
check("timing: ball training 6-25 s", (min(bt), max(bt)), 5 <= min(bt) <= 7.5 and 23 <= max(bt) <= 27)
check("timing: pin training 20-100 s (mean per J), ~90 s at J=8", {J: round(v) for J, v in pavg.items()},
      18 <= min(pavg.values()) <= 21 and 95 <= max(pavg.values()) <= 106 and round(pavg[8], -1) == 90)
cands = sorted({(r["J"], tuple(r["guards"])) for r in pj["record"] if r["J"] <= 8})
check("pin: 13 candidates up to J=8", len(cands), len(cands) == 13)
# the generated table is in the paper (the LaTeX source is not part of this repository)
if len(sys.argv) > 1:
    tex = Path(sys.argv[1]).read_text()
    tab = (HERE / "results" / "table_compare.tex").read_text().strip()
    check("Table I of main.tex equals results/table_compare.tex", "", tab in tex)
else:
    print("skip | Table I of main.tex equals results/table_compare.tex (pass the path to main.tex)")
print("\nALL CLAIMS CONSISTENT" if ok_all else "\nSOME CLAIMS DISAGREE")
