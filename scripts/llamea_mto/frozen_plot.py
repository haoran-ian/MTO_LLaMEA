"""One row per fixed optimizer; columns never mix representations."""
import matplotlib as mpl
mpl.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.stats import rankdata
from .frozen import OUT, REPS


def plot(rows, folder=OUT, version="df73a9d8"):
    results = {(r["method"],r["rep"]):r for r in rows if r["scope"]=="all"}
    methods = list(dict.fromkeys(r["method"] for r in rows))
    methods.insert(0, methods.pop(methods.index("AOCC-05")))
    fig, axes = plt.subplots(1,2,figsize=(12,8), gridspec_kw={"wspace":.08})
    fig.subplots_adjust(left=.16, right=.965, top=.79, bottom=.14)
    fig.text(.045,.925,"Frozen AOCC-05 versus 11 PFMT baselines",size=21,weight="bold")
    fig.text(.965,.925,"MToP "+version,ha="right",size=10)
    fig.text(.045,.88,"8 full task pairs   /   32 seeds   /   50,000 calls per task   /   AOCC-05 selected after R1 evaluation",size=12)
    for i, (metric, label) in enumerate([("AOCC_higher","Mean AOCC   ↑"), ("mean_final_rank_lower","Mean final rank   ↓")]):
        ax = axes[i]
        values = np.array([[results[m,r][metric] for r in REPS] for m in methods])
        ranks = rankdata(values if i else -values, axis=0)
        ax.imshow(1-ranks/14, cmap="Blues", vmin=0, vmax=1, aspect="auto")
        ax.set_title(label, fontsize=14, weight="bold", pad=14)
        ax.set_xticks(range(5),REPS)
        ax.xaxis.tick_top()
        ax.set_yticks(range(12),methods if not i else [""]*12)
        ax.get_yticklabels()[0].set_weight("bold")
        ax.tick_params(length=0,pad=7,labelsize=11)
        ax.spines[:].set_visible(False)
        ax.axhline(.5, color="white", lw=3)
        for (y,x),v in np.ndenumerate(values):
            ax.text(x,y,format(v,".2f" if i else ".4f"),ha="center",va="center",fontsize=11,
                    color="white" if ranks[y,x] <= 6 else "#112e49",weight="bold" if ranks[y,x]==1 else "normal")
    fig.text(.045,.075,"Darker cells indicate better ranks within a column. Bold values lead that column.",size=11)
    fig.text(.045,.042,"Final ranks compare seed-averaged difficulty on each of 16 task instances. R2–R5 share the same pieces as R1.",size=10)
    fig.savefig(folder/"comparison.png", dpi=180)
    fig.savefig(folder/"comparison.pdf")
    plt.close(fig)
