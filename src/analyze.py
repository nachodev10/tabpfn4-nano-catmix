"""Merge all scores -> results/summary.md, results/per_dataset.csv, results/auc_by_dataset.png, results/training_loss.png"""
import glob, json, numpy as np, pandas as pd
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
df = pd.concat([pd.read_csv(f) for f in glob.glob("results/*.csv") if "per_dataset" not in f])
order = ["nano_base", "nano_binonly", "nano_catmix", "logreg_onehot", "lightgbm", "tabpfn_v4_default"]
names = {"nano_base": "nano (stock prior)", "nano_catmix": "nano (CatMix prior)", "nano_binonly": "nano (bins, ordered: ablation)", "logreg_onehot": "LogReg (one-hot)",
         "lightgbm": "LightGBM", "tabpfn_v4_default": "TabPFN-4 (API)"}
pv = df.groupby(["group", "dataset", "model"]).auc.mean().unstack("model")[[m for m in order if m in set(df.model)]]
pv.to_csv("results/per_dataset.csv")
# paired comparison catmix vs base
piv = df.pivot_table(index=["dataset", "seed"], columns="model", values="auc")
d = (piv.nano_catmix - piv.nano_base)
d2 = (piv.nano_catmix - piv.nano_binonly).groupby("dataset").agg(["mean","std","count"]); d2["se"]=d2["std"]/np.sqrt(d2["count"])
ds = d.groupby("dataset").agg(["mean", "std", "count"]); ds["se"] = ds["std"] / np.sqrt(ds["count"])
grp = pv.reset_index().groupby("group")[[c for c in pv.columns]].mean()
out = ["## Mean test AUC per dataset (10 seeds, 100 training rows)\n", pv.round(3).to_markdown(), "\n\n## Mean AUC by group\n", grp.round(3).to_markdown(),
       "\n\n## CatMix minus stock (paired over seeds)\n", ds[["mean", "se"]].round(3).to_markdown()]
w = (ds["mean"] > 2 * ds["se"]).sum(); l = (ds["mean"] < -2 * ds["se"]).sum()
out += ["\n\n## CatMix minus ordered-bins ablation (paired)\n", d2[["mean","se"]].round(3).to_markdown()]
out.append(f"\n\nCatMix clearly better (>2 SE) on {w}, clearly worse on {l}, within noise on {len(ds)-w-l} of {len(ds)} datasets. Overall mean AUC {pv.nano_catmix.mean():.3f} vs {pv.nano_base.mean():.3f}.\n")
open("results/summary.md", "w").write("".join(out)); print("".join(out))
# plot
cols = ["#999999", "#ff9896", "#d62728", "#1f77b4", "#2ca02c", "#9467bd"]
fig, ax = plt.subplots(figsize=(11, 5)); p = pv.reset_index(); x = np.arange(len(p)); wd = 0.8 / (len(pv.columns))
for i, m in enumerate(pv.columns): ax.bar(x + i * wd, p[m], wd, label=names[m], color=cols[order.index(m)])
ax.set_xticks(x + 0.4); ax.set_xticklabels([f"{r.dataset}" for r in p.itertuples()], rotation=45, ha="right"); ax.set_ylabel("test AUC"); ax.set_ylim(0.4, 1.0); ax.legend(ncol=3, fontsize=8)
ax.set_title("100 training rows, 10 seeds: stock vs CatMix nanoTabPFN"); plt.tight_layout(); plt.savefig("results/auc_by_dataset.png", dpi=130)
fig, ax = plt.subplots(figsize=(6, 4))
for v in ("base", "binonly", "catmix"):
    L = pd.read_json(f"ckpt/{v}_log.jsonl", lines=True); ax.plot(L.step, L.loss.rolling(8, min_periods=1).mean(), label=v)
ax.set_xlabel("step"); ax.set_ylabel("training loss (smoothed)"); ax.legend(); plt.tight_layout(); plt.savefig("results/training_loss.png", dpi=130)
