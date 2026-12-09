"""Plot estimates from analyze.py without changing the analysis precision."""
import csv
from pathlib import Path
import matplotlib.pyplot as plt

out = Path(__file__).resolve().parent
with (out/"summary.csv").open() as f:
    rows = sorted(csv.DictReader(f), key=lambda r:float(r["mean_TFLOPs"]))
fig,ax = plt.subplots(figsize=(6.4,3.2), layout="constrained")
for row in rows:
    label = row["setting"].replace("Ouro-", "Ouro ").replace("Qwen-1", "Qwen")
    qwen = label == "Qwen"
    x,y,lo,hi = (float(row[k]) for k in ("mean_TFLOPs","mean","low","high"))
    ax.errorbar(x,y,yerr=[[y-lo],[hi-y]],fmt="D" if qwen else "o",
                color="#95461b" if qwen else "#245797",capsize=3)
    ax.annotate(label,(x,hi),xytext=(0,5),textcoords="offset points",ha="center",fontsize=9)
ax.set(xlabel="Mean estimated prefill cost (TFLOPs per question)",ylabel="Answer F1 (0–100)",
       ylim=(-3,105),xlim=(0,max(float(r["mean_TFLOPs"]) for r in rows)*1.10))
ax.grid(axis="y",alpha=.25)
ax.spines[["top","right"]].set_visible(False)
fig.savefig(out/"hotpot-flops.pdf")
