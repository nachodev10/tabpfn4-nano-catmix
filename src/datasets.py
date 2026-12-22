"""Small real tables, binary targets. Travel first, then classic mixed/categorical tables,
then purely numeric controls. Categoricals are ORDINAL-ENCODED in natural sorted order
(what a pandas .cat.codes / LabelEncoder pipeline gives you), which is exactly the
'arbitrary integer code' situation the CatMix prior is about."""
import io, os, urllib.request
import numpy as np, pandas as pd, openml
from sklearn.feature_selection import mutual_info_classif

HOTEL_URL = "https://raw.githubusercontent.com/rfordatascience/tidytuesday/main/data/2020/2020-02-11/hotels.csv"
NFEAT = 5   # the nanoTabPFN prior has 5 columns; we hand every model the 5 most informative

def _hotel():
    p = "data/hotels.csv"
    if not os.path.exists(p):
        os.makedirs("data", exist_ok=True); urllib.request.urlretrieve(HOTEL_URL, p)
    d = pd.read_csv(p)
    d = d.drop(columns=["reservation_status", "reservation_status_date", "assigned_room_type", "company"])
    return d.drop(columns="is_canceled"), d["is_canceled"]

def _oml(did, target=None, pos=None):
    ds = openml.datasets.get_dataset(did, download_qualities=False, download_features_meta_data=False)
    X, y, _, _ = ds.get_data(target=target or ds.default_target_attribute)
    if pos is not None: y = (y.astype(str) == str(pos))
    return X, y

# name, group, loader
REGISTRY = [
    ("hotel-cancel",     "travel",  _hotel),
    ("airlines-delay",   "travel",  lambda: _oml(1169)),
    ("churn-telecom",    "mixed",   lambda: _oml(40701)),
    ("credit-g",         "mixed",   lambda: _oml(31)),
    ("adult-income",     "mixed",   lambda: _oml(179)),
    ("bank-marketing",   "mixed",   lambda: _oml(1461)),
    ("australian",       "mixed",   lambda: _oml(40981)),
    ("kr-vs-kp",         "categorical", lambda: _oml(3)),
    ("tic-tac-toe",      "categorical", lambda: _oml(50)),
    ("vote",             "categorical", lambda: _oml(56)),
    ("car-evaluation",   "categorical", lambda: _oml(991)),
    ("nursery",          "categorical", lambda: _oml(26)),
    ("diabetes",         "numeric", lambda: _oml(37)),
    ("blood-transfusion","numeric", lambda: _oml(1464)),
    ("heart-statlog",    "numeric", lambda: _oml(53)),
]

def load(name):
    for n, g, f in REGISTRY:
        if n == name:
            X, y = f(); break
    X = X.reset_index(drop=True).copy()
    y = pd.Series(y).reset_index(drop=True)
    if y.dtype == bool: y = y.astype(int)
    else:
        vc = y.astype(str).value_counts().index
        y = (y.astype(str) != vc[0]).astype(int)         # minority/second class = 1
    cat_cols = []
    for c in X.columns:
        if not pd.api.types.is_numeric_dtype(X[c]) or str(X[c].dtype) == "bool":
            X[c] = X[c].astype("category").cat.codes.replace(-1, np.nan); cat_cols.append(c)
    X = X.astype(float)
    X = X.fillna(X.median()).fillna(0)
    X = X.loc[:, X.nunique() > 1]
    cat_cols = [c for c in cat_cols if c in X.columns]
    # pick the NFEAT most informative columns once per dataset (mutual information on up to 2000 rows)
    idx = np.random.default_rng(0).permutation(len(X))[:2000]
    mi = mutual_info_classif(X.iloc[idx], y.iloc[idx], discrete_features=[c in cat_cols for c in X.columns], random_state=0)
    keep = list(X.columns[np.argsort(-mi)[:NFEAT]])
    return X[keep].to_numpy(np.float32), y.to_numpy(), [i for i, c in enumerate(keep) if c in cat_cols], keep
