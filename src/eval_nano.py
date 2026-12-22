"""Evaluate the trained nanoTabPFNs (base vs catmix) on the real tables, same splits as the baselines."""
import glob, re, sys, warnings, numpy as np, pandas as pd, torch
warnings.filterwarnings("ignore")
from sklearn.metrics import roc_auc_score
from nano_model import NanoTabPFNModel, NanoTabPFNClassifier
import datasets as D
from splits import split, SEEDS

def load_model(variant):
    f = max(glob.glob(f"ckpt/{variant}_eval_step*.pt"), key=lambda p: int(re.search(r"step(\d+)", p).group(1)))
    m = NanoTabPFNModel(96, 4, 192, 3, 2); m.load_state_dict(torch.load(f)["model"]); m.eval(); return m, f

torch.set_num_threads(2)
models = {v: load_model(v) for v in ("base", "catmix", "binonly")}
print({v: f for v, (m, f) in models.items()})
rows = []
for name, group, _ in D.REGISTRY:
    X, y, cat, cols = D.load(name)
    for s in range(SEEDS):
        tr, te = split(y, s)
        for v, (m, _) in models.items():
            clf = NanoTabPFNClassifier(m, "cpu"); clf.fit(X[tr], y[tr])
            p = clf.predict_proba(X[te])[:, 1]
            rows.append(dict(dataset=name, group=group, seed=s, model=f"nano_{v}", auc=roc_auc_score(y[te], p)))
    print(name, flush=True)
pd.DataFrame(rows).to_csv("results/nano.csv", index=False)
