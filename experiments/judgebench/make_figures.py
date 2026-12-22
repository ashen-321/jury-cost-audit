#!/usr/bin/env python3
"""Figures for the JudgeBench panel experiment, drawn from results/judgebench_results.json.

  fig_panel.pdf  : (a) within-label correlation of the eight critics, (b) accuracy against panel size
  fig_blocks.pdf : within-label correlation of the 16 channels (critic and blind recomputation)

Fonts are embedded as TrueType (pdf.fonttype 42: no Type 3 fonts); all text is 9 pt at print size.
usage: python3 -I make_figures.py <results_dir> <figures_dir>
"""
import json
import os
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.colors import LinearSegmentedColormap  # noqa: E402

INK, INK2, RULE = "#0b0b0b", "#52514e", "#dddcd6"
BLUE, ORANGE, AQUA, GRAY = "#2a78d6", "#eb6834", "#1baf7a", "#8d8c85"
SEQ = ["#f3f8fe", "#cde2fb", "#9ec5f4", "#6da7ec", "#3987e5", "#256abf", "#184f95", "#0d366b"]  # one hue, light -> dark
NAMES = {"gpt-6.1-sol": "GPT-6.1 Sol", "claude-sonnet-5.5": "Claude Sonnet 5.5", "kimi-k2.5": "Kimi K2.5", "glm-5": "GLM-5",
         "deepseek-v3.2": "DeepSeek-V3.2", "mistral-large-3": "Mistral Large 3", "qwen3-next-80b": "Qwen3-Next 80B",
         "nova-2-lite": "Nova 2 Lite", "claude-haiku-4.5": "Claude Haiku 4.5", "gpt-oss-120b": "gpt-oss-120b",
         "glm-4.7": "GLM-4.7", "gemma-3-27b": "Gemma 3 27B"}

matplotlib.rcParams.update({
    "pdf.fonttype": 42, "ps.fonttype": 42, "font.family": "sans-serif", "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"],
    "mathtext.fontset": "custom", "mathtext.rm": "Arial", "mathtext.it": "Arial:italic", "mathtext.bf": "Arial:bold",
    "font.size": 9, "axes.labelsize": 9, "axes.titlesize": 9, "xtick.labelsize": 9, "ytick.labelsize": 9, "legend.fontsize": 9,
    "axes.linewidth": 0.6, "axes.edgecolor": "#a9a8a1", "xtick.color": INK2, "ytick.color": INK2, "text.color": INK,
    "axes.labelcolor": INK2, "xtick.major.width": 0.6, "ytick.major.width": 0.6, "xtick.major.size": 2.5, "ytick.major.size": 2.5,
    "axes.spines.top": False, "axes.spines.right": False, "savefig.facecolor": "white", "figure.facecolor": "white",
})
CMAP = LinearSegmentedColormap.from_list("seq_blue", SEQ)


def cell_ink(v, vmax):
    return "#ffffff" if v / vmax > 0.62 else INK


def fig_panel(res, out):
    panel = res["main"]
    acc = np.array([res["judges"][t]["acc"] for t in panel])
    order = np.argsort(-acc)
    R = np.array(res["corr"]["R_within"])[np.ix_(order, order)]
    k = len(panel)
    letters = "ABCDEFGH"[:k]
    vmax = max(0.7, float(np.ceil(R[~np.eye(k, dtype=bool)].max() * 10) / 10))

    fig = plt.figure(figsize=(7.0, 2.50))
    # (a) correlation heat map, lower triangle, values printed in the cells
    ax = fig.add_axes((0.192, 0.045, 0.255, 0.82))
    show = np.where(np.tril(np.ones((k, k)), -1) > 0, R, np.nan)
    ax.imshow(show, cmap=CMAP, vmin=0, vmax=vmax, aspect="auto", interpolation="nearest")
    for i in range(k):
        for j in range(i):
            ax.text(j, i, f"{R[i, j]:.2f}".replace("0.", ".", 1), ha="center", va="center", fontsize=9, color=cell_ink(R[i, j], vmax))
    ax.set_xticks(range(k - 1))
    ax.set_xticklabels(list(letters[:-1]))
    ax.set_yticks(range(k))
    ax.set_yticklabels([f"{NAMES[panel[order[i]]]}  {letters[i]}" for i in range(k)])
    ax.set_xlim(-0.5, k - 1.5)
    ax.set_ylim(k - 0.5, -0.5)
    ax.tick_params(length=0, pad=3)
    ax.xaxis.tick_top()
    for sp in ax.spines.values():
        sp.set_visible(False)
    for g in range(1, k):                      # surface gaps between cells, no borders
        ax.plot([-0.5, g - 0.5], [g - 0.5, g - 0.5], color="white", lw=1.5, solid_capstyle="butt")
        ax.plot([g - 0.5, g - 0.5], [g + 0.5, k - 0.5], color="white", lw=1.5, solid_capstyle="butt")
    c = res["corr"]
    ax.text(k - 1.55, -0.30, f"mean $\\rho$ = {c['rho_within']:.2f}\neffective size {c['n_eff']:.2f} of {k}", ha="right", va="top", fontsize=9, color=INK,
            linespacing=1.35)
    fig.text(0.004, 0.985, "(a) Within-label correlation", ha="left", va="top", fontsize=9, color=INK)

    ps = res["size"]["by_k"]
    ks = np.array([r["k"] for r in ps])

    def style(axis, ylabel):
        axis.set_xlim(0.6, k + 0.4)
        axis.set_xticks([1, 2, 4, 6, 8])
        axis.set_xlabel("panel size $k$")
        axis.set_ylabel(ylabel, labelpad=2)
        axis.grid(axis="y", color=RULE, lw=0.6)
        axis.set_axisbelow(True)
        axis.tick_params(pad=2)

    # (b) accuracy against panel size
    bx = fig.add_axes((0.535, 0.165, 0.180, 0.70))
    pc = lambda key: [100 * r[key] for r in ps]            # noqa: E731  (percent, as in the text and the tables)
    bx.plot(ks, pc("acc_pred_indep_mean"), color=GRAY, lw=1.5, ls=(0, (4, 2)), label="independent")
    bx.plot(ks, pc("acc_best_member_mean"), color=AQUA, lw=1.5, marker="s", ms=4.2, mec="white", mew=0.9, label="best member")
    bx.plot(ks, pc("acc_mean"), color=BLUE, lw=1.9, marker="o", ms=5.0, mec="white", mew=1.0, label="pooled")
    bx.plot(ks, pc("acc_pred_neff_mean"), color=INK, lw=1.3, ls=(0, (1, 1.6)), label="Eq. (4), $\\kappa$ = 1", zorder=5)   # drawn last, in its own colour
    lo = min(min(r["acc_mean"], r["acc_best_member_mean"]) for r in ps)
    bx.set_ylim(100 * (np.floor(lo * 20) / 20 - 0.05), 100.3)      # room for the legend under the curves
    style(bx, "accuracy (%)")
    hd, lb = bx.get_legend_handles_labels()
    order_ = [lb.index(x) for x in ("pooled", "best member", "Eq. (4), $\\kappa$ = 1", "independent")]
    hd, lb = [hd[i] for i in order_][::-1], [lb[i] for i in order_][::-1]
    bx.legend(hd[::-1], lb[::-1], loc="lower right", bbox_to_anchor=(1.03, -0.01), ncol=1, frameon=False, handlelength=1.6,
              handletextpad=0.4, borderaxespad=0.0, labelspacing=0.22)
    fig.text(0.468, 0.985, "(b) Accuracy", ha="left", va="top", fontsize=9, color=INK)

    # (c) negative log-likelihood against panel size
    cx = fig.add_axes((0.812, 0.165, 0.180, 0.70))
    cx.plot(ks, [r["nll_naive_mean"] for r in ps], color=ORANGE, lw=1.9, ls=(0, (4, 1.5)), marker="s", ms=4.6, mec="white", mew=1.0, label="naive sum")
    cx.plot(ks, [r["nll_ess_mean"] for r in ps], color=BLUE, lw=1.9, marker="o", ms=5.0, mec="white", mew=1.0, label="corr. form")
    cx.set_ylim(0, None)
    style(cx, "NLL")
    cx.legend(loc="upper left", bbox_to_anchor=(-0.01, 1.02), ncol=1, frameon=False, handlelength=1.6, handletextpad=0.4, borderaxespad=0.0, labelspacing=0.22)
    fig.text(0.745, 0.985, "(c) Held-out NLL", ha="left", va="top", fontsize=9, color=INK)
    fig.savefig(os.path.join(out, "fig_panel.pdf"))
    plt.close(fig)


def fig_blocks(res, out):
    panel = res["main"]
    k = len(panel)
    acc = np.array([res["judges"][t]["acc"] for t in panel])
    order = np.argsort(-acc)
    idx = np.r_[order, k + order]
    R = np.array(res["hetero"]["R"])[np.ix_(idx, idx)]
    off = R[~np.eye(2 * k, dtype=bool)]
    vmax = max(0.7, float(np.ceil(off.max() * 10) / 10))
    fig = plt.figure(figsize=(3.3, 3.05))
    ax = fig.add_axes((0.17, 0.05, 0.66, 0.715))
    show = R.copy()
    np.fill_diagonal(show, np.nan)
    im = ax.imshow(np.clip(show, 0, None), cmap=CMAP, vmin=0, vmax=vmax, aspect="equal")
    letters = list("ABCDEFGH"[:k])
    ax.set_xticks(range(2 * k))
    ax.set_xticklabels(letters * 2)
    ax.set_yticks(range(2 * k))
    ax.set_yticklabels(letters * 2)
    ax.xaxis.tick_top()
    ax.tick_params(length=0, pad=2)
    for sp in ax.spines.values():
        sp.set_visible(False)
    ax.axhline(k - 0.5, color="white", lw=3)
    ax.axvline(k - 0.5, color="white", lw=3)
    ax.text((k - 1) / 2, -2.2, "critic", ha="center", va="bottom", fontsize=9)
    ax.text(k + (k - 1) / 2, -2.2, "recomputation", ha="center", va="bottom", fontsize=9)
    ax.text(-2.4, (k - 1) / 2, "critic", ha="center", va="center", rotation=90, fontsize=9)
    ax.text(-2.4, k + (k - 1) / 2, "recomputation", ha="center", va="center", rotation=90, fontsize=9)
    cax = fig.add_axes((0.86, 0.05, 0.035, 0.715))
    cb = fig.colorbar(im, cax=cax)
    cb.outline.set_visible(False)
    cb.ax.tick_params(length=2, labelsize=9)
    cb.set_ticks(np.arange(0, vmax + 1e-9, 0.2))
    cax.set_title("$\\rho$", fontsize=9, pad=5)
    fig.savefig(os.path.join(out, "fig_blocks.pdf"))
    plt.close(fig)


def main():
    res_dir, out = sys.argv[1:3]
    with open(os.path.join(res_dir, "judgebench_results.json")) as f:
        res = json.load(f)
    os.makedirs(out, exist_ok=True)
    fig_panel(res, out)
    fig_blocks(res, out)
    print("wrote fig_panel.pdf, fig_blocks.pdf to", out)


if __name__ == "__main__":
    main()
