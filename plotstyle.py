"""Figure style of the paper.

Every figure of Section 5 and Appendix D is drawn by make_figures.py with this style: Times
text and Computer Modern math (as in the paper), 8 pt labels, 7 pt tick labels, and the
Okabe-Ito colors, which stay distinguishable for color-blind readers and in gray print.
Conventions used in all figures:

    HT-PINN                        one color per network: blue, orange, green, purple, ...
                                   (networks 0, 1, 2, 3, ...), as in Figure 1
    exact solution / simulation    thin black dashed line, drawn on top
    data                           small gray dots
    state before / after a jump    filled / open circle
    tolerances                     dashed lines, labeled next to the line
    accepted structure             light-yellow vertical band (htband in paper/figures/figcolors.tex)
"""
import matplotlib as mpl

mpl.use("Agg")

TEXTWIDTH = 6.5          # text width of the paper (in)
WIDE = 5.4               # two panels that do not need the full width
SINGLE = 3.6             # one panel

# ----------------------------------------------------------------------------- colors (Okabe-Ito)
C = dict(blue="#0072B2", orange="#D98C00", green="#009E73", red="#C8281E", purple="#CC79A7",
         sky="#56B4E9", vermillion="#D55E00", yellow="#E5C21A", gray="#8C8C8C", light="#B4B4B4",
         dark="#282828", band="#E5C21A", shade="#EBEBEB")
INTERVAL = [C["blue"], C["orange"], C["green"], C["purple"], C["sky"], C["vermillion"], C["yellow"],
            C["dark"], C["gray"], C["red"]]          # network j of a candidate
K = "black"
WHITE = "white"

# ----------------------------------------------------------------------------- line styles
DASH = (0, (3.5, 2.2))
DOT = (0, (1.0, 1.6))
DASHDOT = (0, (5.0, 1.6, 1.0, 1.6))

LW_FIT = 1.6             # HT-PINN
LW_EXACT = 0.8           # exact solution (black, dashed, on top)


def setup():
    """8 pt labels, 7 pt ticks; a saved PDF has exactly the size of its figure."""
    mpl.rcParams.update({
        "font.family": "serif",
        "font.serif": ["Times New Roman", "Times", "Nimbus Roman", "STIXGeneral", "DejaVu Serif"],
        "mathtext.fontset": "cm",
        "font.size": 8, "axes.titlesize": 8.5, "axes.labelsize": 8, "legend.fontsize": 7,
        "xtick.labelsize": 7, "ytick.labelsize": 7,
        "axes.linewidth": 0.6, "axes.edgecolor": K, "axes.labelcolor": K, "text.color": K,
        "xtick.color": K, "ytick.color": K,
        "xtick.major.width": 0.6, "ytick.major.width": 0.6, "xtick.major.size": 2.5,
        "ytick.major.size": 2.5, "xtick.minor.size": 1.5, "ytick.minor.size": 1.5,
        "xtick.minor.width": 0.4, "ytick.minor.width": 0.4,
        "lines.linewidth": 1.2, "lines.markersize": 3.5, "axes.labelpad": 2.5,
        "axes.spines.top": False, "axes.spines.right": False,
        "legend.frameon": False, "legend.handlelength": 2.0,
        "pdf.fonttype": 42, "ps.fonttype": 42,
        "figure.dpi": 150, "savefig.dpi": 300, "savefig.bbox": None, "savefig.pad_inches": 0.0,
        "figure.constrained_layout.use": True,
        "figure.constrained_layout.h_pad": 0.03, "figure.constrained_layout.w_pad": 0.03,
        "figure.constrained_layout.wspace": 0.04, "figure.constrained_layout.hspace": 0.03,
        "axes.prop_cycle": mpl.cycler(color=INTERVAL),
    })


def title(ax, text):
    """Panel title at the top left, in normal weight like the text: '(a) Loss'."""
    ax.set_title(text, loc="left", fontweight="normal", fontsize=8.5, pad=4)


def exact(ax, x, y, **kw):
    """The exact solution (or the simulation): a thin black dashed line on top of the other curves."""
    kw.setdefault("color", K)
    kw.setdefault("lw", LW_EXACT)
    kw.setdefault("ls", DASH)
    kw.setdefault("zorder", 6)
    return ax.plot(x, y, **kw)[0]


def fit(ax, x, y, j=0, **kw):
    """The HT-PINN on flow interval j, in the color of network j."""
    kw.setdefault("color", INTERVAL[j % len(INTERVAL)])
    kw.setdefault("lw", LW_FIT)
    kw.setdefault("zorder", 3)
    kw.setdefault("solid_capstyle", "butt")
    return ax.plot(x, y, **kw)[0]


def data(ax, t, y, **kw):
    """Measured samples: small gray dots."""
    kw.setdefault("ms", 2.8)
    kw.setdefault("color", C["gray"])
    kw.setdefault("mec", "none")
    kw.setdefault("zorder", 5)
    return ax.plot(t, y, "o", **kw)[0]


def band(ax, x0, x1, **kw):
    """Light-yellow vertical band (the accepted or the correct jump structure)."""
    kw.setdefault("color", C["band"])
    kw.setdefault("alpha", 0.30)
    kw.setdefault("lw", 0)
    kw.setdefault("zorder", 0)
    return ax.axvspan(x0, x1, **kw)


setup()
