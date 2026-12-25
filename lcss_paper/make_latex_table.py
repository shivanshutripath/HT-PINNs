"""make_latex_table.py - the rows of Table I of the revised paper, generated from
results/summary_revision.json (run make_table.py first), so that no number is typed
by hand. Errors of theta are absolute values in percent; for the pin, (mu_s, mu_k). Shooting times are CPU seconds
(the wall times were measured on a loaded machine).
Usage: python3 make_table.py && python3 make_latex_table.py
Writes results/table_compare.tex and prints it.
"""
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
S = json.load(open(HERE / "results" / "summary_revision.json"))
B, P, SH = S["ball"], S["pin"], S["shooting"]


def r(xs, nd):
    """A value or a range, rounded to nd decimals."""
    xs = [abs(x) for x in xs]
    lo, hi = min(xs), max(xs)
    f = "{:." + str(nd) + "f}"
    return f.format(lo) if f.format(lo) == f.format(hi) else f"{f.format(lo)}--{f.format(hi)}"


def sig(x):
    """Two significant digits for errors below 10, else integer."""
    x = abs(x)
    if x >= 9.95:
        return f"{x:.0f}"
    if x >= 0.995:
        return f"{x:.1f}"
    return f"{x:.2g}"


def ball_row(label, g, time=""):
    d = B[g]
    J = ", ".join(str(j) for j in d["J"])
    ok = all(j == 4 for j in d["J"])
    return (f"  & {label} & {J} & {r(d['e_err_pct'], 2)} & "
            f"{r([x for x in d['max_dt_ms'] if x is not None], 1) if ok else '--'} & "
            f"{r(d['rel_l2_v_pct'], 0)} & {time} \\\\")


def pin_row(label, names, time=""):
    ds = [P[n] for n in names]
    J = ", ".join(str(d["J"]) if d["modes_correct"] or d["J"] != 8 else f"{d['J']}" for d in ds)
    ok = all(d["modes_correct"] for d in ds)
    if not ok:
        return f"  & {label} & {J} (wrong) & -- & -- & -- & {time} \\\\"
    return (f"  & {label} & {J} & {r([d['mu_s_err'] for d in ds], 1)}, {r([d['mu_k_err'] for d in ds], 1)} & "
            f"{r([d['max_event_err_ms'] for d in ds], 1)} & {r([100 * d['rel_l2_v'] for d in ds], 0)} & {time} \\\\")


rows = []
rows.append(ball_row("HT-PINN, 3 seeds", "paper", "4 min").replace("  &", "  \\multirow{NB}{*}{\\rotatebox{90}{ball}} &", 1))
for g, lab in [("noise2", "\\ \\ noise 2 cm"), ("noise5", "\\ \\ noise 5 cm"), ("K25", "\\ \\ 25 samples")]:
    if g in B:
        rows.append(ball_row(lab, g))
sb = SH["ball"]
rows.append(f"  & shooting, $e_0=0.5$ & {', '.join(str(x['local']['impacts']) for x in sb)} & "
            f"{r([x['local']['e_rel_error_pct'] for x in sb], 3)} & "
            f"{r([x['local']['max_impact_time_error_ms'] for x in sb], 1)} & "
            f"{r([100 * x['local']['rel_l2_v'] for x in sb], 0)} & "
            f"{max(x['local']['cpu_s'] for x in sb):.2f} s \\\\ \\hline")
nb = len(rows)
rows[0] = rows[0].replace("NB", str(nb))
pin_rows = []
if "seed1" in P and "seed2" in P:
    # three noise realizations, all run in the same software environment (seed0 is the re-run of the
    # realization of the submitted paper, whose original run gave 0.1 %, 1.7 % and 1.1 ms)
    pin_rows.append(pin_row("HT-PINN, 3 seeds", ["seed0", "seed1", "seed2"], "7 min$^\\ast$"))
else:
    pin_rows.append(pin_row("HT-PINN, Fig.~\\ref{fig:pin}", ["paper"], "7 min$^\\ast$"))
# noise100 and rate100 fail (Algorithm 1 returns J = 0); they are reported in the text.
for n, lab in [("noise50", "\\ \\ noise 50 $\\mu$m"), ("rate250", "\\ \\ 250 Hz"),
               ("colloc256", "\\ \\ 256 colloc.\\ pts")]:
    if n in P:
        pin_rows.append(pin_row(lab, [n]))
single = P["single"]


def best(prefix):
    c = {k: v for k, v in single.items() if k.startswith(prefix)}
    k = min(c, key=lambda k: c[k]["loss"])
    return k, c[k]


# Single network (pin_onenet.py): Algorithm 1 with one network of t/T in place of the per-piece networks.
# The first row is what Algorithm 1 returns (no J reaches the tolerance, so the smallest loss, J = 0, where mu_k
# does not enter); the second row is the true sequence (J = 8, best of its 3 starts). The former rows "single
# net., stick" (b1, the J = 0 candidate with 2960 points) and "single net., friction" (b2) are replaced by these.
ons = [P["onenet"][f"seed{s}"] for s in (0, 1, 2)]           # the three noise realizations of the HT-PINN row
chs, tss = [o["chosen"] for o in ons], [o["true_sequence"] for o in ons]
assert all(c["J"] == 0 for c in chs)                            # mu_k does not enter mode S
pin_rows.append(f"  & single network & {', '.join(str(c['J']) for c in chs)} & "
                f"{r([c['theta_rel_err_pct']['mu_s'] for c in chs], 0)}, -- & -- & "
                f"{r([100 * c['rel_l2_v'] for c in chs], 0)} & {ons[0]['wall_seconds'] / 60:.0f} min$^\\ast$ \\\\")
# The same single network with Fourier features (pin_fourier.py) on the true sequence: noise seed 0, best of 3
# starts. (It replaces the plain network's true-sequence row, whose pieces collapse; the text gives that loss.)
fo = P["fourier"]["true"]
pin_rows.append(f"  & \\ \\ Fourier, true seq. & {fo['J']} & {abs(fo['theta_rel_err_pct']['mu_s']):.1f}, "
                f"{abs(fo['theta_rel_err_pct']['mu_k']):.1f} & {fo['max_event_err_ms']:.1f} & {100 * fo['rel_l2_v']:.0f} &  \\\\")
b3 = [v for k, v in single.items() if k.startswith("b3_")]
pin_rows.append(f"  & data only & 4 slips & -- & -- & {r([100 * v['rel_l2']['v'] for v in b3], 0)} & "
                f"{max(v['seconds'] for v in b3):.0f} s \\\\")
sp = SH["pin"]
loc = [x for x in sp if x["method"] == "least_squares_local"]
grid = [x for x in sp if x["method"] == "grid_then_least_squares"]
pin_rows.append(f"  & shooting, $\\theta_0$ & {', '.join(str(x['n_events']) for x in loc)} & "
                f"{r([100 * (x['mu_s'] - 0.45) / 0.45 for x in loc], 1)}, "
                f"{r([100 * (x['mu_k'] - 0.30) / 0.30 for x in loc], 0)} & -- & "
                f"{r([100 * x['rel_l2_v'] for x in loc], 0)} & {max(x['cpu_s'] for x in loc):.1f} s \\\\")
pin_rows.append(f"  & shooting, grid & {', '.join(str(x['n_events']) for x in grid)} & "
                f"{r([100 * (x['mu_s'] - 0.45) / 0.45 for x in grid], 1)}, "
                f"{r([100 * (x['mu_k'] - 0.30) / 0.30 for x in grid], 1)} & "
                f"{r([x['max_event_time_error_ms'] for x in grid], 1)} & "
                f"{r([100 * x['rel_l2_v'] for x in grid], 0)} & {max(x['cpu_s'] for x in grid):.0f} s \\\\ \\hline")
pin_rows[0] = pin_rows[0].replace("  &", f"  \\multirow{{{len(pin_rows)}}}{{*}}{{\\rotatebox{{90}}{{pin}}}} &", 1)
tex = ("\\begin{tabular}{llccccc}\\hline\n"
       "  & method / setting & events & $\\hat\\theta$ error (\\%) & $\\Delta\\tau$ (ms) & $v$ (\\%) & time \\\\ \\hline\n"
       + "\n".join(rows + pin_rows) + "\n  \\end{tabular}")
(HERE / "results" / "table_compare.tex").write_text(tex + "\n")
print(tex)
