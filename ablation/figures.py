"""Optional course figures. Read the offline tables and write PNG + vector PDF."""
import csv
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle

OUT = Path(__file__).resolve().parents[1] / "analysis" / "course"
INK, GRAY = "#152f44", "#40566a"
COLOR = {"W": "#086c67", "T": "#e1e8ee", "L": "#ad4b26"}
plt.rcParams.update({"font.family": "DejaVu Sans", "pdf.fonttype": 42})


def read(name):
    with (OUT / name).open(encoding="utf-8") as f:
        return list(csv.DictReader(f))


def page(height):
    fig = plt.figure(figsize=(10, height))
    ax = fig.add_axes([0, 0, 1, 1], xlim=(0, 100), ylim=(height * 10, 0))
    ax.axis("off")
    return fig, ax


def label(ax, x, y, text, size=11, bold=False, color=INK, align="left"):
    ax.text(x, y, text, ha=align, va="center", size=size, color=color,
            weight="bold" if bold else "normal")


def save(fig, name):
    fig.savefig(OUT / (name + ".png"), dpi=240, facecolor="white")
    fig.savefig(OUT / (name + ".pdf"), metadata={"CreationDate": None, "ModDate": None})
    plt.close(fig)


def bar_chart():
    counts = {(r["method"], r["reference"]): r for r in read("comparisons.csv")}
    fig, ax = page(5.65)
    label(ax, 2, 3.8, "How often did feedback improve test performance?", 18, True)
    label(ax, 2, 8.3, "17 datasets   /   one vote per dataset after averaging matched seeds", 12, color=GRAY)
    for i, (key, title) in enumerate(zip("WTL", ["Win", "Tie", "Loss"])):
        x = 68 + i * 10
        ax.add_patch(Rectangle((x, 12), 2.1, 2.1, fc=COLOR[key]))
        label(ax, x + 3, 13, title, 10, True)
    groups = [("D","B","Error slices vs B"), ("E","B","Operator removal vs B"),
              ("F","B","Combined vs B"), ("F","empty","Combined vs empty"),
              ("F","structured","Combined vs Structured")]
    for i, (a,b,caption) in enumerate(groups):
        y, start = 18.7 + i*6.4 + (2 if i > 2 else 0), 33
        label(ax, 2, y, caption, 12, a=="F")
        for k in "WTL":
            n = int(counts[a,b]["task_"+k])
            if n:
                ax.add_patch(Rectangle((start,y-2.55), n*3.81, 5.1, fc=COLOR[k], ec="white", lw=1))
                label(ax, start+n*3.81/2, y, str(n), 12, True, INK if k=="T" else "white", "center")
                start += n*3.81
    ax.plot([2,98],[35.7]*2,color="#b7c7d3",lw=0.8)
    label(ax, 2, 52.8, "B is the fixed starting pipeline. Combined selects by validation across both branches.", 10.8, color=GRAY)
    save(fig, "feedback")


def matrix():
    contrasts = [("D","B"), ("E","B"), ("F","B"), ("F","empty"), ("F","structured")]
    lookup = {(r["task"],r["method"],r["reference"]): r for r in read("paired_gains.csv")}
    labels = {"363615":"Used Fiat 500", "363621":"Blood transfusion", "363625":"Concrete strength",
              "363671":"Fitness Club", "363674":"Hazelnut spread", "363675":"Health insurance",
              "363682":"Good customer", "363684":"Marketing campaign", "363685":"Maternal health",
              "363686":"Miami housing", "363694":"Polish bankruptcy", "363696":"QSAR biodegradation",
              "363698":"QSAR fish toxicity", "363702":"Splice", "363704":"Student dropout",
              "363708":"Wine quality", "363711":"MIC"}
    metrics = {"roc_auc":"AUC", "rmse":"RMSE", "log_loss":"Log loss"}
    tasks = sorted({t for t,a,b in lookup if a == "F"}, key=lambda t: (lookup[t,"F","B"]["metric"], t))
    fig, ax = page(10.35)
    label(ax, 2, 3.8, "Test outcomes by dataset", 19, True)
    label(ax, 2, 8.5, "D = error slices     E = operator removal     F = validation choice from D and E", 11, color=GRAY)
    label(ax, 2, 14.2, "Dataset", 11, True)
    label(ax, 28.5, 14.2, "Metric", 11, True)
    label(ax, 40, 14.2, "Seeds", 10, True, align="center")
    for i, title in enumerate(["D / B", "E / B", "F / B", "F / Empty", "F / Struct."]):
        label(ax, 49.5+i*10.8, 14.2, title, 10, True, align="center")
    for j, task in enumerate(tasks):
        y = 19 + j*4.52
        row = lookup[task,"F","B"]
        if j%2 == 0:
            ax.add_patch(Rectangle((1,y-2.15), 42.5,4.3,fc="#f1f5f8"))
        label(ax, 2, y, labels[task], 11)
        label(ax, 28.5, y, metrics[row["metric"]], 10, color=GRAY)
        label(ax, 40, y, row["n"], 10, align="center")
        for i, pair in enumerate(contrasts):
            x = 49.5+i*10.8
            k = lookup[task,*pair]["result"]
            ax.add_patch(Rectangle((x-5.25,y-2.12), 10.5,4.24,fc=COLOR[k]))
            label(ax,x,y,k,11,True,INK if k=="T" else "white","center")
    label(ax, 2, 96.7, "W = win     T = tie     L = loss     /     Each cell compares the first method with the second.", 10.8, color=GRAY)
    label(ax, 2, 100.3, "Higher AUC is better. Lower RMSE and log loss are better. Ties use a tolerance of 0.000001.", 10.8, color=GRAY)
    save(fig, "datasets")


if __name__ == "__main__":
    bar_chart()
    matrix()
