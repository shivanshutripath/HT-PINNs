"""Figures of Section 5 and Appendix D at their print size, in the colors of plotstyle.py.

The paper has a text width of 6.5 in and 10 pt Times.  Every figure is drawn at the size at
which it is printed (no scaling in LaTeX), with 8 pt labels and 7 pt tick labels.  In the
figures drawn with matplotlib, the HT-PINN has one color per network, the exact solution is a
thin black dashed line on top of it, data are gray dots, and tolerances are dashed lines labeled
next to the line; the pgfplots figures of Section 5 take their style from paper/figures/figplots.tex.

    hybrid_solution.pdf     the solution of a hybrid system (Section 2), compiled alone, 13.9 x 4.2 cm
    fig1_htpinn.pdf         Figure 1 compiled alone, 16 x 13 cm (the paper includes this PDF)
    fig2_forward_data.tex   data of Figure 2 (forward problem), which is drawn in LaTeX;
    fig2_forward.pdf        Figure 2 compiled alone, 15 x 5 cm (the paper includes this PDF)
    error_vs_defect.pdf     5.4 x 2.55 in   two panels     (forward problem)
    fig4_inverse_search_data.tex, fig4_inverse_search.pdf   the same for Figure 3 (inverse problem)
    inverse_trajectory.pdf  6.5 x 2.75 in   two panels     (inverse problem)
    baselines.pdf           6.5 x 2.30 in   three panels   (one per method)
    data_study.pdf          6.5 x 2.20 in   three panels   (Appendix D)
    training_history.pdf    5.4 x 2.30 in   two panels     (Appendix D)
    <name>_data.tex and <name>.pdf for the two-panel figures drawn in LaTeX with pgfplots
    (<name>.tex; the paper includes <name>.pdf):
        ball_transfer, ball_surrogate     transfer learning and surrogate of the ball
        pin_forward, pin_search           structure search of the pin (forward and inverse problem)
        pin_trajectory, pin_surrogate     returned candidate and surrogate of the pin

The script reads results/*.json and the cached models; it trains nothing.  Figure 1 (the
architecture, paper/figures/fig1_htpinn.tex) and several figures of Section 5 are drawn in LaTeX,
the latter with pgfplots and the shared style paper/figures/figplots.tex.  For those, the script
writes the data file <name>_data.tex and compiles <name>.tex alone into <name>.pdf
(build_tikz_figure).  The paper includes these PDFs, so after an edit of <name>.tex or of
figplots.tex, run the script again for that figure (--only ...).

    cd code && KMP_DUPLICATE_LIB_OK=TRUE python3 make_figures.py            # -> ../paper/figures
    KMP_DUPLICATE_LIB_OK=TRUE python3 make_figures.py --only transfer --png
"""
import argparse
import json
import math
import os
import shutil
import subprocess
import sys
import tempfile

CODE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, CODE)

import numpy as np  # noqa: E402
import torch  # noqa: E402

import config as cf  # noqa: E402
import plotstyle as ps  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.legend_handler import HandlerTuple  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402
from matplotlib.patches import Patch  # noqa: E402
from matplotlib.ticker import FixedLocator, NullFormatter  # noqa: E402

FULL, WIDE = ps.TEXTWIDTH, ps.WIDE
C, K, WHITE = ps.C, ps.K, ps.WHITE
DASH, DOT = ps.DASH, ps.DOT
JUMP = (0, (2.6, 1.8))                                  # the dashed arrow of a jump
title = ps.title
RES = cf.RESULTS
OUT = os.path.join(CODE, "..", "paper", "figures")
PNG = False


def save(fig, name):
    os.makedirs(OUT, exist_ok=True)
    fig.savefig(os.path.join(OUT, name + ".pdf"))
    if PNG:
        fig.savefig(os.path.join(OUT, name + ".png"), dpi=200)
    plt.close(fig)
    print("wrote", os.path.normpath(os.path.join(OUT, name + ".pdf")), flush=True)


def load(name):
    with open(os.path.join(RES, name + ".json")) as fh:
        return json.load(fh)


def log_ticks(ax, lo, hi, axis="y", every=1):
    """Major ticks at the decades in [lo, hi], no minor labels."""
    e0, e1 = int(math.ceil(math.log10(lo) - 1e-9)), int(math.floor(math.log10(hi) + 1e-9))
    ticks = [10.0 ** e for e in range(e0, e1 + 1)][::every]
    a = ax.yaxis if axis == "y" else ax.xaxis
    a.set_major_locator(FixedLocator(ticks))
    a.set_minor_formatter(NullFormatter())


def hline_label(ax, y, text, x=0.02, above=True, ls=DASH, lw=0.8, color=None, fontsize=7.5):
    """A horizontal reference line with its label next to it (x in axes coordinates)."""
    color = C["dark"] if color is None else color
    ax.axhline(y, color=color, lw=lw, ls=ls, zorder=1)
    ax.annotate(text, xy=(x, y), xycoords=ax.get_yaxis_transform(), xytext=(0, 2.0 if above else -2.0),
                textcoords="offset points", ha="left" if x < 0.5 else "right",
                va="bottom" if above else "top", fontsize=fontsize, color=color)


def network_handles(n):
    """Legend handle of the HT-PINN: one short line per network, in the colors of the networks."""
    return tuple(Line2D([], [], color=ps.INTERVAL[j], lw=ps.LW_FIT, solid_capstyle="butt") for j in range(n))


def build_tikz_figure(name):
    """A figure drawn in LaTeX as a separate file: compiles <name>.tex of the output folder alone,
    through standalone.tex, to <name>.pdf and, with --png, to <name>.png.  The paper includes
    <name>.pdf, so this has to run after every edit of <name>.tex or figplots.tex; the PNG is a preview.
    Needs pdflatex, and Ghostscript for the PNG; without them the figure files are left as they are.
    """
    folder = os.path.basename(os.path.abspath(OUT))      # the figure files are addressed as figures/...
    if folder != "figures" or not all(os.path.exists(os.path.join(OUT, f)) for f in ("standalone.tex", name + ".tex")):
        return                                           # e.g. --out points to another folder
    pdf = os.path.join(OUT, name + ".pdf")
    pdflatex = shutil.which("pdflatex") or "/Library/TeX/texbin/pdflatex"
    if not os.path.exists(pdflatex):
        print(f"note: pdflatex not found, {name}.pdf was not rebuilt (see the head of standalone.tex)")
        return
    paper = os.path.dirname(os.path.abspath(OUT))
    with tempfile.TemporaryDirectory() as tmp:
        run = subprocess.run([pdflatex, "-interaction=nonstopmode", "-halt-on-error", f"-jobname={name}",
                              f"-output-directory={tmp}", rf"\def\figname{{{name}}}\input{{figures/standalone}}"],
                             cwd=paper, capture_output=True, text=True)
        if run.returncode != 0:
            print(f"note: pdflatex failed, {name}.pdf was not rebuilt:\n" + run.stdout[-1500:])
            return
        shutil.copyfile(os.path.join(tmp, name + ".pdf"), pdf)
    print("wrote", os.path.normpath(pdf), flush=True)
    if PNG:
        gs = shutil.which("gs")
        if gs is None:
            print(f"note: Ghostscript (gs) not found, {name}.png was not rebuilt")
            return
        subprocess.run([gs, "-q", "-dNOPAUSE", "-dBATCH", "-sDEVICE=png16m", "-r200", "-dTextAlphaBits=4",
                        "-dGraphicsAlphaBits=4", "-sOutputFile=" + os.path.join(OUT, name + ".png"), pdf], check=True)


def write_tex(name, lines):
    """Write the data file <name>.tex of a figure drawn in LaTeX into the output folder."""
    os.makedirs(OUT, exist_ok=True)
    path = os.path.join(OUT, name + ".tex")
    with open(path, "w") as fh:
        fh.write("\n".join(lines) + "\n")
    print("wrote", os.path.normpath(path), flush=True)


# ----------------------------------------------------------------------------- Section 2
def fig_hybrid_solution():
    """The solution of a hybrid system in Section 2, which is drawn by hand in LaTeX
    (paper/figures/hybrid_solution.tex) and has no data: compiles it alone into hybrid_solution.pdf
    (and .png with --png)."""
    build_tikz_figure("hybrid_solution")


# ----------------------------------------------------------------------------- forward problem
def fig_htpinn():
    """Figure 1 (the architecture), which is drawn by hand in LaTeX (paper/figures/fig1_htpinn.tex) and
    has no data: compiles it alone into fig1_htpinn.pdf (and .png with --png)."""
    build_tikz_figure("fig1_htpinn")


def fig_forward():
    """Data of Figure 2, which is drawn in LaTeX (paper/figures/fig2_forward.tex).

    Writes fig2_forward_data.tex: the final loss and the defect of the candidate of every J as a
    pgfplots table, the correct number of jumps, the tolerance of the defect, and the same tolerance
    expressed as a loss: lambda_phys * delta_tol^2, the value of a loss term whose residual equals
    the tolerance.  Then compiles the figure alone into fig2_forward.pdf (and .png with --png).
    """
    sweep = load("forward")["sweep"]
    recs = sweep["records"]                              # one candidate for every J
    Jst = cf.reference().J
    w = sweep["weights"]
    phys = {w[k] for k in ("flow", "jump", "guard", "init")}
    assert len(phys) == 1, "the four physics terms are expected to have the same weight"
    loss_tol = phys.pop() * cf.DELTA_TOL ** 2
    rows = [f"{r['J']:d} {r['loss']:.4e} {r['defect']['delta']:.4e}" for r in recs]
    write_tex("fig2_forward_data", [
        "% Written by code/make_figures.py from code/results/forward.json. Do not edit by hand.",
        "% Data of Figure 2 (figures/fig2_forward.tex): forward problem, one trained candidate for every J.",
        rf"\def\fwdJstar{{{Jst:d}}}%              correct number of jumps",
        rf"\def\fwdTol{{{cf.DELTA_TOL:.4e}}}%       tolerance on the defect, delta_tol",
        rf"\def\fwdLossTol{{{loss_tol:.4e}}}%   the same tolerance as a loss, lambda_phys * delta_tol^2",
        r"\pgfplotstableread{",
        "J loss defect"] + rows + [r"}\fwdTable"])
    build_tikz_figure("fig2_forward")


def fig_error_vs_defect():
    """Errors against the defect.  A point is one network at one moment of its training."""
    ev = load("forward")["error_vs_defect"]
    runs, summ = ev["runs"], ev["summary"]
    dm = ev["c_emp_delta_max"]
    ck = [c for r in runs for c in r["checkpoints"]]
    fin = [r["final"] for r in runs]
    d_ck = np.array([c["delta"] for c in ck])
    d_fin = np.array([f["delta"] for f in fin])
    small = d_ck <= dm
    alld = np.concatenate([d_ck, d_fin])
    xlo, xhi = alld.min() / 2.2, alld.max() * 2.2
    fig, axes = plt.subplots(1, 2, figsize=(WIDE, 2.55))
    keys = (("tau_err", r"jump-time error $e_\tau$ (s)", "(a) Jump times", r"\,\mathrm{s}"),
            ("traj_err", r"trajectory error $e_\xi$", "(b) Trajectory", ""))
    lines = []
    for ax, (key, ylab, ttl, unit) in zip(axes, keys):
        e_ck = np.array([max(c[key], 1e-12) for c in ck])
        e_fin = np.array([f[key] for f in fin])
        Cemp = summ[f"C_emp_{key}"]
        ax.axvspan(dm, xhi, color=C["shade"], lw=0, zorder=0)
        ax.loglog(d_ck[~small], e_ck[~small], "o", ms=2.6, mfc=C["light"], mec="none", zorder=2)
        ax.loglog(d_ck[small], e_ck[small], "o", ms=2.8, mfc=C["sky"], mec=C["blue"], mew=0.35, zorder=3)
        ax.loglog(d_fin, e_fin, "D", ms=5.0, mfc=C["vermillion"], mec=K, mew=0.6, zorder=5)
        x1 = np.array([xlo, dm])
        ax.loglog(x1, Cemp * x1, color=K, lw=1.1, zorder=4)
        ax.set_xlim(xlo, xhi)
        ax.set_ylim(min(e_ck.min(), e_fin.min(), Cemp * xlo) / 2.5, max(e_ck.max(), Cemp * dm) * 4)
        ax.text(math.sqrt(dm * xhi), 0.035, rf"$\delta>{dm:g}$", transform=ax.get_xaxis_transform(),
                fontsize=7.5, ha="center", va="bottom", color=C["dark"])
        ax.set_xlabel(r"defect $\delta$")
        ax.set_ylabel(ylab)
        log_ticks(ax, xlo, xhi, axis="x")
        title(ax, ttl)
        lines.append((ax, Cemp, unit))
    h = [Line2D([], [], ls="none", marker="D", ms=5.0, mfc=C["vermillion"], mec=K, mew=0.6),
         (Line2D([], [], ls="none", marker="o", ms=2.8, mfc=C["sky"], mec=C["blue"], mew=0.35),
          Line2D([], [], ls="none", marker="o", ms=2.6, mfc=C["light"], mec="none")),
         Line2D([], [], color=K, lw=1.1)]
    fig.legend(h, ["after training", "during training", r"largest ratio of error to defect, for $\delta\leq%g$" % dm],
               loc="outside lower center", ncol=3, fontsize=7.5, handletextpad=0.5, columnspacing=1.8,
               handler_map={tuple: HandlerTuple(ndivide=None, pad=0.3)}, borderaxespad=0.0)
    fig.draw_without_rendering()                           # fixes the layout: the labels follow the lines
    for ax, Cemp, unit in lines:
        xa, xb = xlo * 1.5, xlo * 15
        pa, pb = ax.transData.transform((xa, Cemp * xa)), ax.transData.transform((xb, Cemp * xb))
        ang = math.degrees(math.atan2(pb[1] - pa[1], pb[0] - pa[0]))
        xm = xlo * 2.2
        ax.annotate(f"${Cemp:#.2g}{unit}\\times\\delta$", xy=(xm, Cemp * xm), xytext=(0, 3.0),
                    textcoords="offset points", rotation=ang, rotation_mode="anchor", ha="left", va="bottom",
                    fontsize=7.5)
    save(fig, "error_vs_defect")


# ----------------------------------------------------------------------------- inverse problem
def fig_inverse_search():
    """Data of Figure 4, which is drawn in LaTeX (paper/figures/fig4_inverse_search.tex).

    Writes fig4_inverse_search_data.tex for the first noise realization: the defect and the data
    misfit (in cm) of the candidate of every J as a pgfplots table, the two tolerances of the
    acceptance test, and the number of jumps of the accepted candidate.  Then compiles the figure
    alone into fig4_inverse_search.pdf (and .png with --png).
    """
    res = load("inverse")
    s0 = res["seeds"][0]
    cands = s0["candidates"]                              # one candidate for every J
    Jhat = s0["J_hat"]                                    # None if no candidate is accepted
    noise = float(res["settings"]["NOISE"])
    misfit_tol = 100 * max(cf.KAPPA * noise, cf.RMS_FLOOR)                         # cm
    rows = [f"{c['J']:d} {c['defect']['delta']:.4e} {100 * c['rms']:.4e}" for c in cands]
    write_tex("fig4_inverse_search_data", [
        "% Written by code/make_figures.py from code/results/inverse.json. Do not edit by hand.",
        "% Data of Figure 4 (figures/fig4_inverse_search.tex): inverse problem, first noise realization,",
        "% one trained candidate for every J.",
        rf"\def\invJhat{{{-99 if Jhat is None else Jhat:d}}}%               number of jumps of the accepted candidate (-99: none)",
        rf"\def\invTol{{{cf.DELTA_TOL:.4e}}}%        tolerance on the defect, delta_tol",
        rf"\def\invMisfitTol{{{misfit_tol:.4e}}}%  tolerance on the data misfit, kappa * noise level, in cm",
        r"\pgfplotstableread{",
        "J defect misfit"] + rows + [r"}\invTable"])
    build_tikz_figure("fig4_inverse_search")


def fig_inverse_trajectory():
    """The returned candidate of the first noise realization (Figure 4), drawn as in the paper: the HT-PINN
    in the color of its network on each flow interval, the exact solution (dashed), the data, the identified
    jump times (dotted), and in (b) the states just before (open circles) and just after (filled circles)
    each jump.  The labels are inside the axes: in (a) a legend in the free upper right corner (data, exact
    solution, and a strip of the network colors followed by 'one color per network', as in Figure 5); the
    dotted lines of the jump times end below it, with their labels on top; in (b) the two states of the
    first jump are named beside their circles."""
    res = load("inverse")
    s0 = res["seeds"][0]
    J = s0["J_hat"]
    A = s0["arcs"][str(J)]
    th = A["taus"]
    ref = cf.reference()
    tfull = ref.tau_full()
    fig, axs = plt.subplots(1, 2, figsize=(FULL, 2.4))
    top = 0.74                                  # (a): the dotted lines of the jump times end here, under the legend
    for k, comp in enumerate(("q", "v")):
        ax = axs[k]
        for tj in th[1:-1]:
            if k == 0:
                ax.plot([tj, tj], [-0.04, top], color=C["dark"], lw=0.6, ls=DOT, zorder=1)
            else:
                ax.axvline(tj, color=C["dark"], lw=0.6, ls=DOT, zorder=1)
        for j, arc in enumerate(A["arcs"]):
            ax.plot(arc["t"], arc[comp], color=ps.INTERVAL[j], lw=1.6, zorder=2, solid_capstyle="butt")
        for j in range(ref.J + 1):
            tt = np.linspace(tfull[j], tfull[j + 1], 400)
            ax.plot(tt, ref.arc(j, tt)[:, k], color=K, lw=0.7, ls=DASH, zorder=3)
        ax.set_xlim(0, cf.T)
        ax.set_xticks([0, 0.5, 1, 1.5, 2])
        ax.set_xlabel("time $t$ (s)")

    # (a) height: data, jump times, and the name of each network in its flight
    ax = axs[0]
    ax.plot(s0["data"]["t"], s0["data"]["y"], "o", ms=2.8, color=C["gray"], mec="none", zorder=4)
    ax.set_ylabel("height $q$ (m)")
    ax.set_ylim(-0.04, 1.12)
    for j, tj in enumerate(th[1:-1]):
        ax.text(tj, top + 0.01, rf"$\hat\tau_{j + 1}$", ha="center", va="bottom", fontsize=8)
    h = [Line2D([], [], marker="o", ls="none", ms=2.8, color=C["gray"], mec="none"),
         Line2D([], [], color=K, lw=0.7, ls=DASH), network_handles(J + 1)]
    ax.legend(h, ["data $y_k$", "exact solution", "one color per network"], loc="upper right",
              bbox_to_anchor=(1.0, 1.0), fontsize=7, handlelength=2.2, handletextpad=0.5, labelspacing=0.3,
              borderaxespad=0.0, borderpad=0.0, handler_map={tuple: HandlerTuple(ndivide=None, pad=0.0)})
    title(ax, "(a) Height (measured)")

    # (b) velocity: the states just before and just after each jump, named at the first jump
    ax = axs[1]
    for jmp, j in zip(A["jumps"], range(1, J + 1)):
        ax.plot([jmp["tau"]], [jmp["minus"][1]], "o", ms=4.2, mfc=WHITE, mec=ps.INTERVAL[j - 1], mew=1.0, zorder=5)
        ax.plot([jmp["tau"]], [jmp["plus"][1]], "o", ms=4.2, mfc=ps.INTERVAL[j], mec=ps.INTERVAL[j], mew=1.0,
                zorder=5)
    ax.axhline(0, color=C["light"], lw=0.5, zorder=0)
    j1 = A["jumps"][0]
    ax.text(j1["tau"] + 0.06, j1["minus"][1], r"before jump, $\hat\xi_1^-$", ha="left", va="center",
            fontsize=7.5, zorder=9)
    ax.text(j1["tau"] + 0.06, j1["plus"][1], r"after jump, $\hat\xi_1^+$", ha="left", va="center",
            fontsize=7.5, zorder=9)
    ax.set_ylabel("velocity $v$ (m/s)")
    ax.set_ylim(-5.0, 4.6)
    title(ax, "(b) Velocity (not measured)")
    save(fig, "inverse_trajectory")


def fig_training_history():
    """Figure 13 (appendix): training of the returned candidate. The design is that of the printed
    figure, which was drawn by the earlier version of this script (gray flow term, 5.4 in x 2.2 in)."""
    res = load("inverse")
    s0 = res["seeds"][0]
    H = s0["history_Jstar"]
    it = np.array(H["it"])
    st = H["stage"]
    sw = [it[st.index(x)] for x in ("lbfgs", "lbfgs_fixed_tau") if x in st]
    ref = cf.reference()
    fig, (ax, bx) = plt.subplots(1, 2, figsize=(WIDE, 2.2))
    cols = dict(data=K, flow=C["gray"], jump=C["orange"], guard=C["green"], init=C["blue"])
    labs = dict(data=r"$\lambda_1\mathcal{L}_{\mathrm{data}}$", flow=r"$\lambda_2\mathcal{L}_{\mathrm{flow}}$",
                jump=r"$\lambda_3\mathcal{L}_{\mathrm{jump}}$", guard=r"$\lambda_4\mathcal{L}_{\mathrm{guard}}$",
                init=r"$\lambda_5\mathcal{L}_{\mathrm{init}}$")
    for k in ("data", "flow", "jump", "guard", "init"):
        v = np.array([tm[k] for tm in H["terms"]]) * H["weights"][k]
        ax.plot(it, np.maximum(v, 1e-300), color=cols[k], lw=1.1 if k == "data" else 0.9, label=labs[k])
    ax.set_yscale("log")
    ax.set_ylabel("weighted loss term")
    lo_, hi_ = ax.get_ylim()
    ax.set_ylim(lo_, hi_ * 20)
    ax.legend(loc="upper right", bbox_to_anchor=(0.80, 0.90), borderaxespad=0.1, handlelength=1.5,
              labelspacing=0.2)
    title(ax, "(a) Loss terms")

    mu_e = np.abs(np.array([m[0] for m in H["mu"]]) - cf.MU_STAR)
    tau_e = np.array([np.max(np.abs(np.array(tt) - np.array(ref.taus))) for tt in H["tau"]])
    bx.plot(it, mu_e, color=C["blue"], lw=1.1, label=r"$e_\mu$")
    bx.plot(it, tau_e, color=C["vermillion"], lw=1.1, label=r"$e_\tau$ (s)")
    ls_ = s0["ls"]
    bx.axhline(ls_["abs_err"], color=C["blue"], lw=0.8, ls=DOT)
    bx.axhline(ls_["tau_err_LS"], color=C["vermillion"], lw=0.8, ls=DOT)
    bx.plot([], [], color=C["dark"], lw=0.8, ls=DOT, label="least squares")
    bx.set_yscale("log")
    bx.set_ylabel("error")
    lo_, hi_ = bx.get_ylim()
    bx.set_ylim(lo_ / 300, hi_ * 6)
    bx.legend(loc="lower left", borderaxespad=0.3, handlelength=1.5, labelspacing=0.2)
    title(bx, "(b) Errors")
    bounds = [0] + list(sw) + [it[-1]]
    names = ["Adam", "L-BFGS", "L-BFGS,\n" + r"$\tau$ fixed"]
    for a_ in (ax, bx):
        a_.set_xlim(0, it[-1])
        a_.set_xlabel("loss evaluations")
        for x in sw:
            a_.axvline(x, color=C["dark"], lw=0.6, ls=":", zorder=0)
        for a, b, nm in zip(bounds[:-1], bounds[1:], names):
            a_.text(0.5 * (a + b), 0.985, nm, transform=a_.get_xaxis_transform(), ha="center", va="top",
                    fontsize=7, color=C["dark"], linespacing=0.95)
    save(fig, "training_history")


# ----------------------------------------------------------------------------- single smooth networks
def fig_baselines():
    """One panel per method (Figure 5): the measured height, the exact solution and the method.  The labels
    are inside the axes: a legend in the empty upper part of (a), for all three panels, and in (c) a strip
    of the network colors followed by 'one color per network'."""
    import exp_baselines as eb
    res = load("baselines")
    R = eb.Runner(os.path.join(RES, "baselines_runs"), force=False, smoke=False)
    ours = R.build_ours(R.cached("ours"))
    donly = R.build_dataonly()
    comp = R.build_compliant(R.cached(res["compliant_best_overall"]))
    REF, T = eb.REF, cf.T
    tt = np.linspace(0.0, T, 4001)
    xd = donly.predict(tt)
    xc, _ = comp.predict(tt)
    th = ours.taus().detach().numpy()
    ts_full = REF.tau_full()
    # (a) has its own height axis, so that the whole oscillation of the data-only network (up to 5.1 m) is
    # shown; (b) and (c) share the range of the exact solution.
    fig, axes = plt.subplots(1, 3, figsize=(FULL, 2.3))
    axes[2].sharey(axes[1])
    axes[2].tick_params(labelleft=False)
    names = ("(a) Data-only network", "(b) Single network PINN", "(c) HT-PINN")
    for ax, name in zip(axes, names):
        ps.data(ax, R.t, R.y[:, 0], zorder=2)
        for j in range(REF.J + 1):
            ts = np.linspace(ts_full[j], ts_full[j + 1], 400)
            ps.exact(ax, ts, REF.arc(j, ts)[:, 0])
        ax.set_xlabel("time $t$ (s)")
        ax.set_xlim(0, T)
        ax.set_xticks([0, 0.5, 1, 1.5, 2])
        title(ax, name)
    axes[0].plot(tt, xd[:, 0], color=C["red"], lw=1.4, zorder=3)
    axes[1].plot(tt, xc[:, 0], color=C["red"], lw=1.4, zorder=3)
    for j in range(ours.J + 1):
        ts = np.linspace(th[j], th[j + 1], 400)
        ps.fit(axes[2], ts, ours.arc(j, ts)[0][:, 0], j)
    top = max(1.5, float(np.ceil(10.0 * xd[:, 0].max()) / 10.0) + 0.2)
    axes[0].set_ylim(-0.3, top)
    axes[1].set_ylim(-0.3, 1.5)
    axes[0].set_yticks(np.arange(0.0, top, 1.0))
    axes[1].set_yticks([0.0, 0.5, 1.0, 1.5])
    axes[0].set_ylabel("height $q$ (m)")
    h = [Line2D([], [], marker="o", ls="none", ms=2.8, color=C["gray"], mec="none"),
         Line2D([], [], color=K, lw=ps.LW_EXACT, ls=DASH), Line2D([], [], color=C["red"], lw=1.4)]
    axes[0].legend(h, ["data $y_k$", "exact solution", "single smooth network"], loc="upper left",
                   bbox_to_anchor=(0.03, 0.97), fontsize=7, handlelength=1.7, borderaxespad=0.0, labelspacing=0.3)
    axes[2].legend([network_handles(ours.J + 1)], ["one color per network"], loc="upper right",
                   bbox_to_anchor=(1.0, 0.99), fontsize=7, handlelength=2.6, handletextpad=0.5, borderaxespad=0.0,
                   handler_map={tuple: HandlerTuple(ndivide=None, pad=0.0)})   # strip of the network colors
    save(fig, "baselines")


# ----------------------------------------------------------------------------- data (Appendix D)
def fig_data():
    d = load("data")
    summ = d["summary"]
    K_list, noise0, K0 = d["settings"]["K_list"], d["settings"]["noise_K"], d["settings"]["K_noise"]
    noises = sorted(set([0.0] + list(d["settings"]["noise_list"]) + [noise0]))
    rowsK = [summ[f"K{K_:03d}_s{noise0:.3f}"] for K_ in K_list]
    rowsN = [summ[f"K{K0:03d}_s{s:.3f}"] for s in noises]
    blue = C["blue"]
    X0 = 0.005                                         # position of noise-free data on the log axis
    vals = [v for r in rowsK + rowsN for v in r["mu_err_correct"] + r["mu_ls_err"] if v > 1e-10]
    YLIM = (10 ** math.floor(math.log10(min(vals))), 3 * 10 ** math.ceil(math.log10(max(vals))))
    fig, (a, b, c) = plt.subplots(1, 3, figsize=(FULL, 2.2))

    # (a) structures returned
    for r in rowsK:
        x, w = float(r["K"]), 2 ** 0.28
        kw = dict(width=x * w - x / w, align="edge", lw=0)
        a.bar(x / w, r["n_correct"], color=blue, **kw)
        a.bar(x / w, r["n_wrong"], bottom=r["n_correct"], color=C["red"], **kw)
        a.bar(x / w, r["n_none"], bottom=r["n_correct"] + r["n_wrong"], color=C["light"], **kw)
        a.text(x, r["n_runs"] + 0.12, f"{r['n_correct']}/{r['n_runs']}", ha="center", va="bottom", fontsize=7)
    a.set_ylim(0, 7.6)
    a.set_yticks(range(0, 6))
    a.set_ylabel("realizations")
    hs = [Patch(color=blue, label="correct structure ($J=3$)")]
    if any(r["n_wrong"] for r in rowsK):
        hs.append(Patch(color=C["red"], label="wrong structure"))
    hs.append(Patch(color=C["light"], label="no structure accepted"))
    a.legend(handles=hs, loc="upper center", ncol=1, handlelength=1.1, borderaxespad=0.0, labelspacing=0.25)
    title(a, "(a) Structure returned")

    def err_panel(ax, rows, xs):
        for r, x in zip(rows, xs):
            n = r["n_runs"]
            jit = x * 2 ** (0.05 * (np.arange(n) - (n - 1) / 2))
            ok = np.array([j == 3 and acc for j, acc in zip(r["J"], r["accepted"])])
            ax.plot(jit[ok], np.array(r["mu_err"])[ok], "o", ms=3.0, mfc=C["sky"], mec="none", alpha=0.75, zorder=2)
        med = np.array([np.nan if r["mu_err_correct_median"] is None else r["mu_err_correct_median"] for r in rows])
        ls = np.array([r["mu_ls_err_correct_median"] for r in rows])      # same realizations as the HT-PINN
        crb = np.array([r["crb_median_abs_err"] for r in rows])
        return med, ls, crb

    xs = np.array([float(r["K"]) for r in rowsK])
    med, ls, crb = err_panel(b, rowsK, xs)
    b.plot(xs, med, "-o", color=blue, ms=3.6, lw=1.3, zorder=4)
    b.plot(xs, ls, ls=DASH, color=C["vermillion"], lw=1.1, zorder=3)
    b.plot(xs, crb, ls=DOT, color=C["dark"], lw=1.0, zorder=3)
    title(b, r"(b) Error of $\hat\mu$ against $K$")

    xs = np.array([X0 if r["noise"] == 0 else float(r["noise"]) for r in rowsN])
    med, ls, crb = err_panel(c, rowsN, xs)
    c.plot(xs[1:], med[1:], "-o", color=blue, ms=3.6, lw=1.3, zorder=4)
    c.plot(xs[:1], med[:1], "o", color=blue, ms=3.6, zorder=4)
    c.plot(xs[1:], ls[1:], ls=DASH, color=C["vermillion"], lw=1.1, zorder=3)
    c.plot(xs[1:], crb[1:], ls=DOT, color=C["dark"], lw=1.0, zorder=3)
    title(c, r"(c) Error of $\hat\mu$ against $\varsigma$")

    for ax in (a, b):
        ax.set_xscale("log")
        ax.set_xticks(K_list)
        ax.set_xticklabels([str(k) for k in K_list])
        ax.minorticks_off()
        ax.set_xlim(K_list[0] / 1.6, K_list[-1] * 1.6)
        ax.set_xlabel("number of samples $K$")
    c.set_xscale("log")
    xt = [X0] + [s for s in noises if s > 0]
    c.set_xticks(xt)
    c.set_xticklabels(["0"] + [f"{100 * s:g}" for s in noises if s > 0])
    c.minorticks_off()
    c.set_xlim(X0 / 1.6, max(noises) * 1.6)
    c.set_xlabel(r"noise level $\varsigma$ (cm)")
    xb = math.sqrt(X0 * min(s for s in noises if s > 0))
    for dx in (0.93, 1.07):
        c.plot([xb * dx / 1.04, xb * dx * 1.04], [-0.025, 0.025], transform=c.get_xaxis_transform(), color=K,
               lw=0.6, clip_on=False)
    for ax in (b, c):
        ax.set_yscale("log")
        ax.set_ylim(*YLIM)
    b.set_ylabel(r"$e_\mu=|\hat\mu-\mu^\star|$")
    plt.setp(c.get_yticklabels(), visible=False)
    h = [Line2D([], [], marker="o", color=blue, ms=3.6, lw=1.3, label="HT-PINN (median)"),
         Line2D([], [], ls=DASH, color=C["vermillion"], lw=1.1, label="least squares (median)"),
         Line2D([], [], ls=DOT, color=C["dark"], lw=1.0, label="Cramér–Rao"),
         Line2D([], [], marker="o", ls="none", ms=3.0, mfc=C["sky"], mec="none", alpha=0.75,
                label="one realization")]
    b.legend(handles=h, loc="lower left", handlelength=2.0, borderaxespad=0.1, labelspacing=0.2)
    save(fig, "data_study")


# ----------------------------------------------------------------------------- transfer
def pgf_table(name, columns, fmt="{:.5e}"):
    r"""A pgfplots table as lines of LaTeX: \pgfplotstableread{<header> <rows>}\<name>.
    columns: dict column name -> sequence (all of the same length)."""
    keys = list(columns)
    n = len(columns[keys[0]])
    rows = [" ".join((v if isinstance(v, str) else fmt.format(float(v))) for v in (columns[k][i] for k in keys))
            for i in range(n)]
    return [r"\pgfplotstableread{", " ".join(keys)] + rows + ["}\\" + name]


TRANSFER_SHOWN = dict(mu_new=0.84, data_seed=1)      # the data set of panel (a)


def fig_transfer():
    """Data of the transfer-learning figure, which is drawn in LaTeX (paper/figures/ball_transfer.tex).

    Writes ball_transfer_data.tex: (a) the loss during the identification of one new data set
    (TRANSFER_SHOWN) trained from scratch (mode "cold") and with transfer learning, i.e. started from
    the base model with L-BFGS only (mode "warm_lbfgs"), up to the iteration at which the candidate
    passes the acceptance test; the paper calls them "from scratch" and "transfer learning" (the
    macros keep the names Cold and Warm); (b) the mean number of iterations until acceptance for
    every restitution coefficient of the new data (accepted runs only).  Then compiles the figure
    alone into ball_transfer.pdf.

    Iterations are Adam steps plus L-BFGS iterations.  They come from results/transfer_iters.json
    (exp_transfer_iters.py), which reruns the runs of results/transfer.json with an iteration
    counter and is used only if every rerun reproduces the stored run.
    """
    res = load("transfer")
    itr = load("transfer_iters")
    if not itr["reproduces_transfer_json"]:
        raise RuntimeError("transfer_iters.json does not reproduce transfer.json; rerun exp_transfer_iters.py")
    runs = itr["runs"]
    mus = res["settings"]["mu_new"]
    lines = ["% Written by code/make_figures.py from code/results/transfer_iters.json (iterations of the runs",
             "% of code/results/transfer.json). Do not edit by hand.",
             "% Data of figures/ball_transfer.tex: transfer learning for the bouncing ball (noise 1 cm).",
             f"% (a) new data set with mu_new = {TRANSFER_SHOWN['mu_new']}, noise realization {TRANSFER_SHOWN['data_seed']}; "
             "(b) means over the accepted runs of three noise realizations.",
             "% Iterations: Adam steps + L-BFGS iterations (the columns are named it, cold, warm)."]
    for mode, name in (("cold", "trfCold"), ("warm_lbfgs", "trfWarm")):
        r = next(x for x in runs if x["mode"] == mode and x["mu_new"] == TRANSFER_SHOWN["mu_new"]
                 and x["data_seed"] == TRANSFER_SHOWN["data_seed"])
        it, tot = np.array(r["history"]["iters"], float), np.array(r["history"]["total"], float)
        n_acc = r["iters_to_accept"]
        keep = (it >= 1) & (it <= n_acc)
        it, tot = it[keep], tot[keep]
        last = np.r_[it[1:] != it[:-1], True]                   # one point per iteration: the last evaluation
        it, tot = it[last], tot[last]
        if it[-1] < n_acc:                                      # the loss at the iteration of the acceptance
            it, tot = np.append(it, n_acc), np.append(tot, r["history"]["total"][-1])
        # thin the long Adam stage of the cold start: about 60 points per decade of iterations
        sel = np.unique(np.round(np.logspace(0, np.log10(len(it)), 220)).astype(int) - 1)
        lines += pgf_table(name + "Hist", dict(it=it[sel], loss=tot[sel]))
        lines += pgf_table(name + "End", dict(it=it[-1:], loss=tot[-1:]))
        lines.append(f"% {mode}: accepted after {n_acc} iterations ({r['evals_to_accept']} loss evaluations), "
                     f"e_mu = {r['mu_err']:.2e}")
    cold, warm = [], []
    for mu in mus:
        for mode, out in (("cold", cold), ("warm_lbfgs", warm)):
            ev = [r["iters_to_accept"] for r in runs if r["mode"] == mode and r["mu_new"] == mu and r["accepted"]]
            out.append(float(np.mean(ev)))
    lines += pgf_table("trfEvals", dict(mu=mus, cold=cold, warm=warm))
    write_tex("ball_transfer_data", lines)
    build_tikz_figure("ball_transfer")


# ----------------------------------------------------------------------------- parametric surrogate
def fig_parametric():
    """Data of the surrogate figure of the ball, which is drawn in LaTeX (paper/figures/ball_surrogate.tex).

    Writes ball_surrogate_data.tex: (a) the height of the surrogate and of the exact solution for three
    restitution coefficients; (b) the defect of the surrogate at the test values of the restitution
    coefficient, the training range and the tolerance.  Then compiles the figure into ball_surrogate.pdf.
    """
    import exp_parametric as ep
    res = load("parametric")
    sel = res["selected"]
    model = ep.build_surrogate(ep.CONFIGS[sel])
    model.load_state_dict(torch.load(os.path.join(RES, "parametric_ckpt", f"{sel}.pt"),
                                     weights_only=False)["state"])
    rows = res["test"]
    lo, hi = res["settings"]["mu_range"]
    # times: a uniform grid and, around every impact of the three solutions, a finer one
    tg = np.linspace(0.0, cf.T, 161)
    for mu in ep.MU_SHOW:
        for tau in cf.reference(mu).taus:
            tg = np.concatenate([tg, tau + np.linspace(-0.02, 0.02, 9)])
    tg = np.unique(np.clip(tg, 0.0, cf.T))
    cols = dict(t=tg)
    for key, mu in zip("abc", ep.MU_SHOW):
        cols["q" + key] = model.frozen(mu).predict(tg)[0][:, 0]
        cols["e" + key] = cf.reference(mu).state(tg)[0][:, 0]
    lines = ["% Written by code/make_figures.py from code/results/parametric.json and the trained surrogate.",
             "% Do not edit by hand. Data of figures/ball_surrogate.tex: parametric surrogate of the bouncing ball."]
    lines += [rf"\def\surMu{k}{{{mu:g}}}%" for k, mu in zip("ABC", ep.MU_SHOW)]
    lines += [rf"\def\surLo{{{lo:g}}}\def\surHi{{{hi:g}}}%   training range",
              rf"\def\surTol{{{cf.DELTA_TOL:.4e}}}%   tolerance on the defect, delta_tol"]
    lines += pgf_table("surTraj", cols)
    lines += pgf_table("surDefect", dict(mu=[r["mu"] for r in rows], defect=[r["defect"]["delta"] for r in rows]))
    write_tex("ball_surrogate_data", lines)
    build_tikz_figure("ball_surrogate")


# ----------------------------------------------------------------------------- pin extraction (MuJoCo)
def _pin_series(cands, cols):
    """Split the candidates of the pin (one per jump structure) into the jump structures that keep the
    pin in the fit (last mode S or K, one for every J) and those that end with the exit (last mode R).
    cols: dict column -> function of a candidate.  Returns the two tables as lines of LaTeX columns."""
    fit = [c for c in cands if not c["modes"].endswith("R")]
    out = [c for c in cands if c["modes"].endswith("R")]
    return ({"J": [str(c["J"]) for c in fit], **{k: [f(c) for c in fit] for k, f in cols.items()}},
            {"J": [str(c["J"]) for c in out], **{k: [f(c) for c in out] for k, f in cols.items()}})


def fig_pin_forward():
    """Data of the forward-problem figure of the pin, drawn in LaTeX (paper/figures/pin_forward.tex):
    the final loss and the defect of the candidate of every jump structure."""
    res = load("pin_forward")
    cands = res["candidates"]
    ret = res["returned"]
    fit, out = _pin_series(cands, dict(loss=lambda c: c["loss"], defect=lambda c: c["defect"]["delta"]))
    loss_tol = float(res["settings"]["lambda_phys"]) * cf.DELTA_TOL ** 2
    lines = ["% Written by code/make_figures.py from code/results/pin_forward.json. Do not edit by hand.",
             "% Data of figures/pin_forward.tex: forward problem of the pin, one trained candidate for every jump structure.",
             rf"\def\pfwJhat{{{-99 if ret is None else ret['J']:d}}}%   number of jumps of the returned candidate (-99: none)",
             rf"\def\pfwModes{{{'' if ret is None else ret['modes']}}}%   its mode sequence",
             rf"\def\pfwTol{{{cf.DELTA_TOL:.4e}}}%   tolerance on the defect, delta_tol",
             rf"\def\pfwLossTol{{{loss_tol:.4e}}}%   the same tolerance as a loss, lambda_phys * delta_tol^2"]
    lines += pgf_table("pfwFit", fit) + pgf_table("pfwExit", out)
    write_tex("pin_forward_data", lines)
    build_tikz_figure("pin_forward")


def fig_pin_search():
    """Data of the structure-search figure of the pin, drawn in LaTeX (paper/figures/pin_search.tex):
    the defect and the data misfit of the candidate of every jump structure (first noise realization)."""
    res = load("pin")
    s0 = res["seeds"]["0"]
    acc = s0["accepted"]
    noise_um = 1e6 * float(res["settings"]["noise"])
    tol_um = max(cf.KAPPA * noise_um, 1e6 * float(res["settings"]["family"]["ell"]) * float(res["settings"]["rms_floor"]))
    fit, out = _pin_series(s0["candidates"], dict(defect=lambda c: c["defect"]["delta"],
                                                  misfit=lambda c: c["rms_over_noise"] * noise_um))
    lines = ["% Written by code/make_figures.py from code/results/pin.json. Do not edit by hand.",
             "% Data of figures/pin_search.tex: inverse problem of the pin, first noise realization, one trained",
             "% candidate for every jump structure.",
             rf"\def\pinJhat{{{-99 if acc is None else acc['J']:d}}}%   number of jumps of the returned candidate (-99: none)",
             rf"\def\pinModes{{{'' if acc is None else acc['modes']}}}%   its mode sequence",
             rf"\def\pinTol{{{cf.DELTA_TOL:.4e}}}%   tolerance on the defect, delta_tol",
             rf"\def\pinMisfitTol{{{tol_um:.4e}}}%   tolerance on the data misfit, kappa * noise level, in micrometers"]
    lines += pgf_table("pinFit", fit) + pgf_table("pinExit", out)
    write_tex("pin_search_data", lines)
    build_tikz_figure("pin_search")


def _thin(t, taus, T, coarse=5e-3, fine=2.5e-4, modes=None):
    """Indices of a time grid that is fine in the short flow intervals (slips, released pin) and
    coarse in the sticks, with the points next to every jump kept."""
    t = np.asarray(t)
    bounds = np.concatenate([[0.0], np.asarray(taus), [T]])
    keep = np.zeros(len(t), bool)
    for q in range(len(bounds) - 1):
        m = np.nonzero((t >= bounds[q] - 1e-12) & (t <= bounds[q + 1] + 1e-12))[0]
        if len(m) == 0:
            continue
        step = coarse if (modes is not None and modes[q] == "S") else fine
        stride = max(1, int(round(step / (t[1] - t[0]))))
        keep[m[::stride]] = True
        keep[m[[0, -1]]] = True
    return np.nonzero(keep)[0]


def fig_pin_trajectory():
    """Data of the trajectory figure of the pin, drawn in LaTeX (paper/figures/pin_trajectory.tex): the
    candidate returned for the first noise realization against the data and the MuJoCo pull, and the
    residual of every sample of the data (the noise is visible only there)."""
    res = load("pin")
    cv = dict(np.load(os.path.join(RES, "pin_curves.npz"), allow_pickle=False))
    T = float(res["settings"]["T"])
    t, j = cv["t"], cv["j"].astype(int)
    modes = [str(m) for m in cv["modes"]]
    taus = cv["tau_hat"]
    idx = _thin(t, taus, T, modes=modes)
    nan = "nan"

    def by_mode(y, mode):
        # the column of a mode also gets the first sample of the next interval, so that the curve has no gap
        # at a jump: the lift and the velocity of the pin are continuous at all its jumps (the arrest and the
        # breakaway set v = 0 when it is already 0, and the exit is the identity)
        out = []
        for n, k in enumerate(idx):
            inside = modes[j[k]] == mode
            joint = n > 0 and modes[j[idx[n - 1]]] == mode and not inside
            out.append(f"{y[k]:.5e}" if inside or joint else nan)
        return out

    cols = dict(t=[f"{t[k]:.6f}" for k in idx])
    for mode in "SKR":
        cols["y" + mode] = by_mode(1e3 * cv["delta"], mode)
        cols["v" + mode] = by_mode(cv["v"], mode)
    za, zb = float(taus[-2]) - 0.007, T
    w = np.nonzero((t >= za - 1e-9) & (t <= zb + 1e-9))[0]
    lines = ["% Written by code/make_figures.py from code/results/pin_curves.npz. Do not edit by hand.",
             "% Data of figures/pin_trajectory.tex: the candidate returned for the first noise realization.",
             rf"\def\ptrTa{{{taus[-2]:.6f}}}\def\ptrTb{{{taus[-1]:.6f}}}%   identified last breakaway and exit (s)",
             rf"\def\ptrZa{{{za:.4f}}}\def\ptrZb{{{zb:.4f}}}%   window of panel (b)"]
    lines += pgf_table("ptrData", dict(t=cv["tk"][::50], y=1e3 * cv["yk"][::50]))     # every 50th sample
    res_um = 1e6 * (cv["yk"] - np.interp(cv["tk"], t, cv["delta"]))                 # data - HT-PINN, all samples
    lines += [rf"\def\ptrResRms{{{np.sqrt(np.mean(res_um ** 2)):.1f}}}%   root mean square of the residuals (um), the misfit"]
    lines += pgf_table("ptrRes", dict(t=[f"{x:.3f}" for x in cv["tk"]], r=[f"{x:.2f}" for x in res_um]))
    lines += pgf_table("ptrFit", cols)
    lines += pgf_table("ptrSim", dict(t=t[w], v=cv["truth_v"][w]))
    write_tex("pin_trajectory_data", lines)
    build_tikz_figure("pin_trajectory")


def fig_pin_surrogate():
    """Data of the surrogate figure of the pin, drawn in LaTeX (paper/figures/pin_surrogate.tex): the lift
    of the surrogate and of the event-driven solution for three kinetic friction coefficients, the time
    and the lift of the last breakaway of each event-driven solution (the leader lines of the labels end
    there), and the defect of the surrogate at the test values."""
    res = load("pin_surrogate")
    cv = dict(np.load(os.path.join(RES, "pin_surrogate_curves.npz"), allow_pickle=False))
    st = res["settings"]
    t = cv["t"]
    T = float(t[-1])
    keep = np.zeros(len(t), bool)
    for k in range(3):                                   # fine near the jumps of every curve, coarse elsewhere
        for taus in (cv[f"tau{k}"], cv[f"ref_tau{k}"]):
            keep[_thin(t, taus, T, coarse=1e-2, fine=5e-4, modes=list("SKSKSKSKR"))] = True
    idx = np.nonzero(keep & (t >= 0.4 - 1e-9))[0]
    cols = dict(t=[f"{t[i]:.6f}" for i in idx])
    for key, k in zip("abc", range(3)):
        cols["q" + key] = 1e3 * cv[f"x{k}"][idx]
        cols["e" + key] = 1e3 * cv[f"ref_x{k}"][idx]
    lines = ["% Written by code/make_figures.py from code/results/pin_surrogate.json and pin_surrogate_curves.npz.",
             "% Do not edit by hand. Data of figures/pin_surrogate.tex: parametric surrogate of the pin extraction."]
    lines += [rf"\def\psuMu{k}{{{mu:.3f}}}%" for k, mu in zip("ABC", cv["mu"])]
    for key, k in zip("ABC", range(3)):                  # last breakaway (jump 7 of SKSKSKSKR) and the lift there
        tb = float(cv[f"ref_tau{k}"][-2])
        qb = 1e3 * float(np.interp(tb, t, cv[f"ref_x{k}"]))
        lines.append(rf"\def\psuTb{key}{{{tb:.5f}}}\def\psuQb{key}{{{qb:.3f}}}%   last breakaway: time (s), lift (mm)")
    lines += [rf"\def\psuLo{{{st['mu_range'][0]:g}}}\def\psuHi{{{st['mu_range'][1]:g}}}%   training range",
              rf"\def\psuTol{{{cf.DELTA_TOL:.4e}}}%   tolerance on the defect, delta_tol",
              r"\def\psuLfit{19.5}%   fit length (mm)",
              rf"\def\psuT{{{float(st['T']):g}}}%   horizon (s)"]
    lines += pgf_table("psuTraj", cols)
    lines += pgf_table("psuDefect", dict(mu=[f"{r['mu_k']:.5f}" for r in res["test"]],   # steps of 0.00025
                                         defect=[r["defect"]["delta"] for r in res["test"]]))
    write_tex("pin_surrogate_data", lines)
    build_tikz_figure("pin_surrogate")


FIGS = dict(hybrid=fig_hybrid_solution, htpinn=fig_htpinn, forward=fig_forward, error=fig_error_vs_defect, search=fig_inverse_search,
            trajectory=fig_inverse_trajectory, history=fig_training_history, baselines=fig_baselines,
            data=fig_data, transfer=fig_transfer, parametric=fig_parametric,
            pin_forward=fig_pin_forward, pin_search=fig_pin_search, pin_trajectory=fig_pin_trajectory,
            pin_surrogate=fig_pin_surrogate)

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=OUT, help="output directory (default: ../paper/figures)")
    ap.add_argument("--results", default=RES, help="results directory (default: results)")
    ap.add_argument("--only", nargs="*", default=None, choices=sorted(FIGS), help="subset of figures")
    ap.add_argument("--png", action="store_true", help="also write PNG previews")
    args = ap.parse_args()
    OUT, RES, PNG = args.out, args.results, args.png
    cf.seed_everything(0)
    for name in (args.only or list(FIGS)):
        ps.setup()
        FIGS[name]()
