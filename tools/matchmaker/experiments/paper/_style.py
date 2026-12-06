"""Shared plot style for the Matchmaker paper's figures (QCS 2027).

One color per entity across all figures: Matchmaker is always the strong blue of Figure 1; decoders keep one
color each (seaborn "deep" hues; related variants share a hue family only where they are one algorithm with two
settings); policies that are not a decoder are grey. Fonts 6-7 pt, light grid, vector PDF sized for the final width
(column 3.33 in, text 7 in). "Higher/Lower is better" cue in bold blue above the top panel.

    from _style import apply, COL, TEXT, MATCHMAKER, DECODER_COLOR, DECODER_NAME, better, panel_title, save
"""
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

COL = 3.33   # column width, inches
TEXT = 7.0   # text width, inches
ROOT = Path(__file__).resolve().parents[2]          # tools/matchmaker
OUT = Path(__file__).resolve().parent               # tools/matchmaker/experiments/paper
PAPER = Path.home() / "Documents/GitHub/matchmaker/figures"   # the paper repo's figures/

INK, INK2, MUTED, GRID = "#0b0b0b", "#52514e", "#898781", "#dddddd"
BETTER = "#1155cc"
MATCHMAKER = "#2a78d6"            # Matchmaker, every figure
MATCHMAKER_LIGHT = "#9ec5f4"      # a second Matchmaker variant (e.g. "cheapest"), with a different marker/hatch
BASELINE = "#898781"              # policies that are not one decoder (rule of thumb, family's best, everything)
ORACLE = "#0b0b0b"

DECODER_NAME = {
    "mwpm": "MWPM", "mwpm_corr": "Corr. MWPM", "mwpf": "MWPF", "bposd": "BP-OSD", "bposd_tuned": "Tuned BP-OSD",
    "bplsd": "BP-LSD", "belief_find": "BeliefFind", "relay_bp": "Relay-BP", "tesseract": "Tesseract",
    "chromobius": "Chromobius", "gari": "GARI", "gari_pp": "GARI++", "tcbp_jobs_sc_gpu": "TCBP-JOBS",
}
DECODER_COLOR = {
    "mwpm": "#55A868", "mwpm_corr": "#95CFA4", "mwpf": "#64B5CD",
    "bposd": "#DD8452", "bposd_tuned": "#F0B27A", "bplsd": "#C44E52", "belief_find": "#DA8BC3",
    "relay_bp": "#8172B3", "tesseract": "#937860", "chromobius": "#CCB974",
    "gari": "#8C8C8C", "gari_pp": "#BDBDBD", "tcbp_jobs_sc_gpu": "#2E4057",
}
DECODER_ORDER = ["mwpm", "mwpm_corr", "mwpf", "chromobius", "bposd", "bposd_tuned", "bplsd", "belief_find",
                 "relay_bp", "gari", "gari_pp", "tesseract", "tcbp_jobs_sc_gpu"]
MARKERS = ["o", "s", "^", "D", "v", "P", "X", "*", "<", ">"]
HATCHES = ["", "////", "\\\\\\\\", "xxxx", "....", "oo"]


def apply():
    plt.rcParams.update({
        "font.family": "sans-serif", "font.sans-serif": ["Inter", "Helvetica Neue", "Arial", "Liberation Sans", "DejaVu Sans"],
        "font.size": 6.5, "axes.titlesize": 7, "axes.labelsize": 6.5, "xtick.labelsize": 6, "ytick.labelsize": 6,
        "legend.fontsize": 6, "axes.edgecolor": "#c3c2b7", "axes.labelcolor": INK2, "xtick.color": INK2,
        "ytick.color": INK2, "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True,
        "grid.color": GRID, "grid.linewidth": 0.5, "axes.axisbelow": True, "legend.frameon": False,
        "pdf.fonttype": 42, "ps.fonttype": 42, "hatch.linewidth": 0.5, "lines.markeredgewidth": 0.5,
        "patch.edgecolor": "black", "patch.linewidth": 0.5,
    })


def better(ax, which="higher", y=1.03, fontsize=6):
    """'Higher is better ↑' / 'Lower is better ↓' (or '←' for x), bold blue, centered above the axes"""
    text = {"higher": "Higher is better ↑", "lower": "Lower is better ↓", "left": "Lower is better ←",
            "right": "Higher is better →"}[which]
    ax.text(0.5, y, text, transform=ax.transAxes, ha="center", va="bottom", fontweight="bold", color=BETTER,
            fontsize=fontsize)


def panel_title(ax, letter, title, y=1.13):
    """Bold '(a) Title' above a panel, left-aligned (leaves room for the better-cue between it and the axes)"""
    ax.set_title(f"({letter}) {title}", loc="left", fontweight="bold", fontsize=7, color=INK, y=y, pad=0)


def save(fig, name, copy_to_paper=True):
    """Write <name>.pdf and .png next to the scripts and copy the PDF into the paper repo's figures/"""
    for ext in ("pdf", "png"):
        fig.savefig(OUT / f"{name}.{ext}", dpi=300)
    if copy_to_paper and PAPER.exists():
        fig.savefig(PAPER / f"{name}.pdf")
