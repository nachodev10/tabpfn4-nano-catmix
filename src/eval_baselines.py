"""Reference models on the exact same splits: logistic regression (one-hot categoricals),
LightGBM, and the real TabPFN-4 through the Prior Labs API (--tabpfn)."""
import argparse, os, sys, warnings, numpy as np, pandas as pd
warnings.filterwarnings("ignore")
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import make_pipeline
from sklearn.metrics import roc_auc_score
import lightgbm as lgb
import datasets as D
from splits import split, SEEDS

ap = argparse.ArgumentParser(); ap.add_argument("--tabpfn", default=""); ap.add_argument("--only", default="")
a = ap.parse_args()
rows = []
out = f"results/baselines_{a.tabpfn or 'classic'}.csv"
for name, group, _ in D.REGISTRY:
    if a.only and name not in a.only.split(","): continue
    X, y, cat, cols = D.load(name)
    for s in range(SEEDS):
        tr, te = split(y, s)
        if a.tabpfn:
            from tabpfn_client import TabPFNClassifier
            m = TabPFNClassifier(model_path=a.tabpfn, categorical_features_indices=cat or None, random_state=s)
            m.fit(X[tr], y[tr]); p = m.predict_proba(X[te])[:, 1]; mn = f"tabpfn_{a.tabpfn}"
            rows.append(dict(dataset=name, group=group, seed=s, model=mn, auc=roc_auc_score(y[te], p)))
        else:
            num = [i for i in range(X.shape[1]) if i not in cat]
            ct = ColumnTransformer([("c", OneHotEncoder(handle_unknown="ignore"), cat), ("n", StandardScaler(), num)])
            lr = make_pipeline(ct, LogisticRegression(max_iter=1000, C=1.0)).fit(X[tr], y[tr])
            rows.append(dict(dataset=name, group=group, seed=s, model="logreg_onehot", auc=roc_auc_score(y[te], lr.predict_proba(X[te])[:, 1])))
            gb = lgb.LGBMClassifier(n_estimators=100, learning_rate=0.05, num_leaves=8, min_child_samples=5, verbose=-1, random_state=s).fit(X[tr], y[tr])
            rows.append(dict(dataset=name, group=group, seed=s, model="lightgbm", auc=roc_auc_score(y[te], gb.predict_proba(X[te])[:, 1])))
    print(name, "done", flush=True)
    pd.DataFrame(rows).to_csv(out, index=False)
