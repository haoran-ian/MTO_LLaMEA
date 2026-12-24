"""PFMT Table II replication figures, from the audited estimates."""
import csv
from pathlib import Path

import matplotlib as mpl
mpl.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages
from matplotlib.lines import Line2D
import numpy as np

OUT = Path(__file__).resolve().parents[2]/"benchmark_results/paper"
INK, MUTED, BLUE, ORANGE = "#152e42", "#486176", "#09608d", "#ac4112"
mpl.rcParams.update({"pdf.fonttype": 42, "text.color": INK, "axes.labelcolor": INK,
                     "xtick.color": MUTED, "ytick.color": INK, "font.size": 11})


def page(title, subtitle):
    fig = plt.figure(figsize=(12, 8))
    fig.text(.055, .924, title, size=21, weight="bold")
    fig.text(.055, .878, subtitle, size=12, color=MUTED)
    fig.text(.055, .032, "PFMT   /   TABLE II       8 task pairs     •     32 seeds     •     50,000 evaluations per task     •     Median over 16 task instances",
             size=10, color=MUTED)
    return fig


def heatmap(rows, names, reps):
    fig = page("Where do the transfer effects differ?",
               "Local estimate minus published value, in percentage points. Values closer to zero indicate closer agreement.")
    ax = fig.add_axes([.257, .195, .69, .584])
    diff = np.array([[float(rows[m,r]["diff_pp"]) for r in reps] for m in names])
    cmap = mpl.colors.LinearSegmentedColormap.from_list("gap", [BLUE, "#f5f7f8", ORANGE])
    norm = mpl.colors.AsinhNorm(linear_width=1, vmin=-60, vmax=60)
    im = ax.imshow(diff, cmap=cmap, norm=norm, aspect="auto")
    ax.set_xticks(range(5), reps, weight="bold")
    ax.xaxis.tick_top()
    ax.set_yticks([])
    ax.tick_params(length=0, pad=9)
    ax.spines[:].set_visible(False)
    for x, label in [(.055, "Algorithm"), (.176, "Baseline")]:
        fig.text(x, .798, label, size=11, weight="bold")
    for i, method in enumerate(names):
        y = .779-(i+.5)*.584/8
        fig.text(.055, y, method, va="center", weight="bold")
        fig.text(.176, y, rows[method,"R1"]["STO"], va="center", size=10, color=MUTED)
        for j, rep in enumerate(reps):
            d = diff[i,j]
            label = f"{d:+.2f}" if abs(d) >= .005 else "0.00"
            if rows[method,rep]["same_sign"] == "False":
                label += " *"
            ax.text(j, i, label, va="center", ha="center", size=12, weight="bold",
                    color="white" if abs(d) > 10 else INK)
    ax.hlines(np.arange(.5, 7), -.5, 4.5, color="white", lw=2)
    ax.vlines(np.arange(.5, 4), -.5, 7.5, color="white", lw=2)
    bar = fig.colorbar(im, cax=fig.add_axes([.257, .13, .69, .019]), orientation="horizontal",
                       ticks=[-60,-15,-5,-1,0,1,5,15,60], format="%g")
    bar.outline.set_visible(False)
    bar.ax.tick_params(length=0, labelsize=10)
    fig.text(.055, .13, "*  Opposite signs", size=10)
    fig.text(.055, .098, "Nonlinear color scale", size=10, color=MUTED)
    return fig


def intervals(rows, names, reps, current=None):
    fig = page("Published and reproduced transfer effects",
               "Improvement over each method’s single-task baseline (%). Higher is better. Each panel has its own scale.")
    axes = fig.subplots(2, 4).flat
    fig.subplots_adjust(left=.085, right=.97, top=.73, bottom=.125, wspace=.37, hspace=.58)
    for ax, method in zip(axes, names):
        ax.set_title(method+"  /  "+rows[method,"R1"]["STO"], loc="left", size=11, weight="bold", color=INK)
        for i, rep in enumerate(reps):
            row = rows[method,rep]
            p, x, lo, hi = [float(row[k]) for k in ("paper_pct","observed_pct","low_pct","high_pct")]
            if current:
                ref = current[method,rep]
                v, low, high = map(float, (ref["observed_pct"],ref["low_pct"],ref["high_pct"]))
                ax.errorbar(v,i+.26,xerr=[[v-low],[high-v]],color="#646477",fmt="s",ms=4,lw=1.3,capsize=2)
            else:
                ax.plot([p,x], [i-.13,i+.13], color="#acbcca", lw=1.3)
            ax.scatter(p, i-(.26 if current else .13), marker="D", s=32, facecolor="white", edgecolor=ORANGE, lw=1.5, zorder=3)
            ax.errorbar(x, i+(0 if current else .13), xerr=[[x-lo],[hi-x]], color=BLUE, fmt="o", ms=5, lw=1.7, capsize=3)
        ax.set_yticks(range(5), reps)
        ax.set_ylim(4.5,-.5)
        ax.xaxis.set_major_locator(mpl.ticker.MaxNLocator(4))
        ax.tick_params(length=0, labelsize=10, pad=5)
        ax.spines[:].set_visible(False)
        ax.grid(axis="x", color="#dce4e8")
        ax.set_axisbelow(True)
        if ax.get_xlim()[0] < 0 < ax.get_xlim()[1]:
            ax.axvline(0, color=MUTED, lw=.9, ls="--")
    handles = [Line2D([], [], color=ORANGE, marker="D", mfc="white", ls="", label="Published"),
               Line2D([], [], color=BLUE, marker="o", label="Local estimate and 95% paired bootstrap interval (10,000 resamples)")]
    if current:
        handles[1].set_label("d436dec8")
        handles.append(Line2D([], [], color="#646477", marker="s", label="df73a9d8"))
        fig.text(.49,.819,"95% paired bootstrap intervals over 32 seeds",size=11,color=MUTED)
    fig.legend(handles=handles, loc="upper left", bbox_to_anchor=(.045,.858), ncol=len(handles), frameon=False)
    return fig


def main(folder=OUT, current=None):
    with (folder/"table_II.csv").open() as file:
        data = list(csv.DictReader(file))
    rows = {(r["method"],r["rep"]):r for r in data}
    names = list(dict.fromkeys(r["method"] for r in data))
    reps = [f"R{i}" for i in range(1,6)]
    if len(rows) != 40 or len(data) != 40 or any(r["status"] != "audited" for r in data):
        raise ValueError("Expected 40 audited Table II entries")
    with PdfPages(folder/"table_II.pdf") as pdf:
        for plot in (heatmap, intervals):
            fig = plot(rows, names, reps, current) if plot is intervals else plot(rows, names, reps)
            if current:
                fig.text(.945,.965,"MToP d436dec8    /    PFMT",ha="right",color=MUTED,size=9)
            pdf.savefig(fig)
            fig.savefig(folder/(plot.__name__+".png"), dpi=200)
            plt.close(fig)


if __name__ == "__main__":
    main()
