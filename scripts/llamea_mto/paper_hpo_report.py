"""Reported family effects and common-reference comparisons on frozen PFMT runs."""
import csv
import json

from .paper_hpo import BASE, OUT, REPS, FIX, RUNS, JOINT, PREFIX
from scripts.paper_benchmark import paper_report as paper
from scripts.paper_benchmark.historical_report import historical
from scripts.paper_benchmark.figures import plt
import numpy as np

GROUPS = {n[:-3]: [r for r in RUNS if r[:-3] == n[:-3]] for n in RUNS}
REFS = ["GA", "DE", "CMA-ES", "MTEA-AD", "BLKT-DE", "AOCC-05"]


def read_scores(path, names):
    data = np.full((5,len(names),16,32), np.nan)
    with path.open() as file:
        for r in csv.DictReader(file):
            key = (REPS.index(r["rep"]), names.index(r.get("run","AOCC-05")),
                   2*(int(r["case"])-1)+int(r["task"]), int(r["seed"]))
            if not np.isnan(data[key]) or int(r["FE"]) != 50000 or not 0 <= float(r["audit_error"]) <= 1e-9:
                raise ValueError(r)
            data[key] = float(r["best"])
    return data


def gain(x, y):
    return np.median(100*(1-x/y))


def compare(rep, scope, values, names, current):
    scores = dict(zip(names,values))
    for name,x in scores.items():
        row = dict(rep=rep, scope=scope, method=name, adaptation=FIX.get(name,""),
                   seeds=32, FE_per_task=50000, DE_current_pct=gain(x,current))
        for ref in REFS:
            row[ref+"_pct"] = gain(x,scores[ref])
        for ref in REFS[:3]:
            row[ref+"_8pair_pct"] = gain(x.reshape(-1,2).sum(1),scores[ref].reshape(-1,2).sum(1))
        row["matched_search_STO_pct"] = ""
        row["same_code_off_pct"] = ""
        if name in RUNS and name != "joint-aocc-free-05":
            _,metric,arm,index = name.split("-")
            row["matched_search_STO_pct"] = gain(x,scores[f"{PREFIX}-{metric}-sto-{index}"])
            if arm == "mto":
                row["same_code_off_pct"] = gain(x,scores.get(name+"-off",x))
        row["rank_vs_11"] = 1+np.mean((values[:11]<x).sum(axis=0))
        row["wins_vs_MTEA"] = int((x<scores["MTEA-AD"]).sum())
        if name in paper.FAMILY and scope=="all":
            row["STO"] = paper.FAMILY[name]
            row["published_pct"] = paper.PAPER[REPS.index(rep)][list(paper.FAMILY).index(name)]
            row["replica_pct"] = row[row["STO"]+"_pct"]
        else:
            row.update(STO="", published_pct="", replica_pct="")
        yield row


def summarize(rows, weights):
    lookup = {r["method"]:r for r in rows}
    for group,names in GROUPS.items():
        row = dict(rep=rows[0]["rep"], scope=rows[0]["scope"], group=group, runs=len(names), FE_per_task=50000)
        for key in [k for k in rows[0] if k.endswith("_pct") and k not in ("published_pct","replica_pct")]+["rank_vs_11"]:
            if lookup[names[0]][key] == "":
                row[key] = ""
                continue
            used = [n for n in names if lookup[n][key] != ""]
            x = np.array([lookup[n][key] for n in used])
            w = weights
            if len(used) != len(names):
                w = np.random.default_rng(42).multinomial(len(used), [1/len(used)]*len(used), 10000)/len(used)
            row[key] = x.mean()
            if key in ("DE_pct","MTEA-AD_pct","BLKT-DE_pct","matched_search_STO_pct"):
                row[key+"_low"],row[key+"_high"] = np.percentile(w@x,[2.5,97.5])
                row[key+"_unmodified"] = np.mean([lookup[n][key] for n in used if n not in FIX])
        yield row


def head_to_head(rep, scope, data, names):
    """Fixed instances, paired seed uncertainty. No correction for selecting winners."""
    weights = np.random.default_rng(42).multinomial(32, [1/32]*32, 10000).T/32
    means = data.mean(2)
    for name in RUNS:
        i = names.index(name)
        samples = data[i]@weights
        for ref in ("DE","MTEA-AD","BLKT-DE","AOCC-05"):
            j = names.index(ref)
            diff = means[j]-means[i]
            boot = np.median(100*(1-samples/(data[j]@weights)), axis=0)
            lo,hi = np.percentile(boot,[2.5,97.5])
            yield dict(rep=rep,scope=scope,method=name,reference=ref,seeds=32,FE_per_task=50000,
                       gain_pct=gain(means[i],means[j]),low_pct=lo,high_pct=hi,
                       wins=int((diff>0).sum()),ties=int((diff==0).sum()),losses=int((diff<0).sum()))


def plot(groups, rows):
    methods = ["MTEA-AD","BLKT-DE","AOCC-05",*GROUPS]
    fig, axes = plt.subplots(1,2,figsize=(12,6.6))
    fig.subplots_adjust(left=.18,right=.97,top=.76,bottom=.18,wspace=.07)
    fig.text(.045,.92,"Frozen LLaMEA winners and PFMT controls",fontsize=20,weight="bold")
    fig.text(.045,.865,"Median final improvement over replicated DE (%)    /    higher is better    /    32 seeds, 50,000 calls per task",fontsize=11)
    titles = ["All 8 pairs","Pairs 5–8" if JOINT else "Unseen pieces  •  pairs 5–8"]
    for i,(ax,scope,title) in enumerate(zip(axes,["all","pairs_5_8" if JOINT else "unseen"],titles)):
        cells = {(r.get("group",r.get("method")),r["rep"]):r["DE_pct"] for r in groups+rows if r["scope"]==scope}
        values = np.array([[cells[m,r] for r in REPS] for m in methods])
        ax.imshow(values,cmap="RdBu",vmin=-45,vmax=45,aspect="auto")
        ax.set_xticks(range(5),REPS)
        ax.xaxis.tick_top()
        ax.set_yticks(range(len(methods)),[m.removeprefix(PREFIX+"-").upper() for m in methods] if not i else [])
        ax.set_title(title,pad=12,weight="bold")
        ax.tick_params(length=0,pad=6)
        ax.spines[:].set_visible(False)
        for j in (2.5,5.5):
            ax.axhline(j,color="white",lw=2)
        for (y,x),v in np.ndenumerate(values):
            ax.text(x,y,f"{v:+.1f}",ha="center",va="center",color="white" if abs(v)>26 else "#102439")
    fig.text(.045,.09,"First three rows are individual controls. Each search group averages five winners. Blue indicates improvement. Colors saturate at ±45%.",size=10)
    detail = ("Joint training on all R1–R5 pairs. Validation uses fresh seeds, with no held-out pieces." if JOINT else
              "Training used R1 pairs 1–2. GAIN-STO includes a budget guard, GAIN-MTO includes an RNG seed fix.")
    fig.text(.045,.043,"MToP d436dec8 rules. "+detail,size=10)
    for ext in ["pdf","png"]:
        fig.savefig(OUT/f"comparison.{ext}",dpi=180)
    plt.close(fig)


def baseline_table(rows):
    table = []
    for name in paper.NAMES:
        gains = {r["rep"]: r["DE_pct"] for r in rows if r["scope"] == "all" and r["method"] == name}
        if set(gains) != set(REPS):
            raise ValueError("Missing representation")
        table.append(dict(method=name, **gains, mean_DE_gain_pct_higher=np.mean(list(gains.values())),
                          pairs=8, seeds=32, FE_per_task=50000, MToP="d436dec8"))
    table.sort(key=lambda r: r["mean_DE_gain_pct_higher"], reverse=True)
    paper.save(f"../{OUT.name}/baselines_vs_DE.csv", table)


def report():
    manifest = json.loads((OUT/"manifest.json").read_text())
    runs = list(manifest["sources"])
    FIX.update(manifest["adaptations"])
    current = paper.read()
    names = paper.NAMES+["AOCC-05"]+runs
    data = np.concatenate([historical(current),read_scores(BASE/"aocc05/winner.csv",["AOCC-05"]),
                           read_scores(OUT/"scores.csv",runs)],axis=1)
    if JOINT:
        with (OUT/"scores.csv").open() as file:
            areas = {(r,n):[] for r in REPS for n in runs}
            for record in csv.DictReader(file):
                areas[record["rep"],record["run"]].append(float(record["aocc"]))
        summary = []
        for n in runs:
            x = data[:,names.index(n)].mean(-1)
            ref = data[:,names.index("DE")].mean(-1)
            summary.append(dict(run=n, seeds=32, FE_per_task=50000, pairs=40,
                                AOCC_higher=np.mean([areas[r,n] for r in REPS]),
                                DE_gain_pct_higher=gain(x,ref)))
        paper.save(f"../{OUT.name}/joint.csv",summary)
    weights = np.random.default_rng(42).multinomial(5,[.2]*5,10000)/5
    rows,groups,pairs = [],[],[]
    for i,rep in enumerate(REPS):
        if not np.isfinite(data[i]).all():
            continue
        for scope,start in [("all",0),("pairs_5_8" if JOINT else "unseen",8)]:
            control = current[i,paper.NAMES.index("DE"),start:].mean(1)
            part = list(compare(rep,scope,data[i,:,start:].mean(2),names,control))
            pairs.extend(head_to_head(rep,scope,data[i,:,start:],names))
            rows.extend(part)
            groups.extend(summarize(part,weights))
    if not groups:
        raise ValueError("No complete representation")
    paper.save(f"../{OUT.name}/methods.csv",rows)
    paper.save(f"../{OUT.name}/groups.csv",groups)
    paper.save(f"../{OUT.name}/paired.csv",pairs)
    if len(groups)==60:
        baseline_table(rows)
        plot(groups,rows)


if __name__ == "__main__":
    report()
