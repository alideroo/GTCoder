import json
import os
import numpy as np
import pandas as pd
import torch
from data import load_dataset
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import (RandomForestClassifier,
                              AdaBoostClassifier,
                              GradientBoostingRegressor)
from sklearn.linear_model import (Ridge, LinearRegression)
from sklearn.metrics import f1_score, r2_score

HERE = os.path.dirname(os.path.abspath(__file__))
DS = os.path.join(HERE, "datasets")

CLASSIFIERS = [
    ("DT", DecisionTreeClassifier(random_state=0)),
    ("RF", RandomForestClassifier(n_estimators=100, random_state=0)),
    ("AdaBoost", AdaBoostClassifier(random_state=0)),
]

REGRESSORS = [
    ("Ridge", Ridge(random_state=0)),
    ("Linear", LinearRegression()),
    ("GBR", GradientBoostingRegressor(random_state=0)),
]

class TabDat:

    def __init__(self, df, con, dis, label, test_size=0.2, seed=0):
        self.label = label
        self.con_cols = [c for c in con]
        self.dis_cols = [c for c in dis]
        if label is not None and label not in self.dis_cols \
                and label not in self.con_cols:

            self.dis_cols = self.dis_cols + [label]
        df = df.dropna().reset_index(drop=True)
        self.df = df
        self.label_is_discrete = label in self.dis_cols
        self.les = {c: LabelEncoder().fit(df[c].astype(str))
                    for c in self.dis_cols}
        self.scaler = StandardScaler().fit(
            df[self.con_cols] if self.con_cols
            else np.zeros((len(df), 1))) if self.con_cols else None

        tr_idx, te_idx = train_test_split(
            np.arange(len(df)), test_size=test_size, random_state=seed)
        self.tr_idx, self.te_idx = tr_idx, te_idx

    def split(self):
        tr = self.df.iloc[self.tr_idx].reset_index(drop=True)
        te = self.df.iloc[self.te_idx].reset_index(drop=True)
        return tr, te

    def encode(self, part):
        x_con = (part[self.con_cols] if self.con_cols
                 else pd.DataFrame(np.zeros((len(part), 0)))).to_numpy(float)
        x_con = self.scaler.transform(
            part[self.con_cols] if self.con_cols
            else np.zeros((len(part), 0))) if self.con_cols \
            else np.zeros((len(part), 0))
        x_dis = np.stack([
            self.les[c].transform(part[c].astype(str))
            for c in self.dis_cols], 1) if self.dis_cols \
            else np.zeros((len(part), 0), int)
        return x_con, x_dis

    def decode(self, con_arr, dis_arr):
        out = {}
        if self.con_cols:
            raw = self.scaler.inverse_transform(con_arr)
            for j, c in enumerate(self.con_cols):
                out[c] = np.round(raw[:, j], 4)
        for j, c in enumerate(self.dis_cols):
            out[c] = self.les[c].inverse_transform(
                    dis_arr[:, j].astype(int))
        return pd.DataFrame(out)

    @property
    def cards(self):
        d = {}
        if self.label in self.dis_cols:
            d["label"] = len(self.les[self.label].classes_)
        for c in self.dis_cols:
            d[c] = len(self.les[c].classes_)
        return d

    def n_num(self):
        return len(self.con_cols)

def eval_classify(syn_df, real_df, con, dis, label):
    feats = con + [c for c in dis if c != label]
    syn_x = syn_df[feats].copy()
    syn_y = syn_df[label].astype(str)
    re_x = real_df[feats].copy()
    re_y = real_df[label].astype(str)
    enc = pd.get_dummies(pd.concat([syn_x, re_x],
                                      axis=0,
                                      ignore_index=True),
                           columns=[c for c in dis
                                      if c != label])
    n = len(syn_x)
    enc_syn, enc_re = enc[:n], enc[n:]
    les = LabelEncoder().fit(pd.concat([syn_y, re_y], axis=0, ignore_index=True))
    syn_y_e, re_y_e = les.transform(syn_y), les.transform(re_y)
    ma, we = [], []
    for _, clf in CLASSIFIERS:
        clf = type(clf)(**clf.get_params())
        try:
            clf.fit(enc_syn, syn_y_e)
            pred = clf.predict(enc_re)
        except Exception:
            ma.append(0.0); we.append(0.0); continue
        ma.append(f1_score(re_y_e, pred, average="macro",
                            zero_division=0))
        we.append(f1_score(re_y_e, pred, average="weighted",
                            zero_division=0))
    return float(np.mean(ma)), float(np.mean(we))


def eval_regression(syn_df, real_df, con, label):
    feats = [c for c in con if c != label]
    r2s = []
    for _, reg in REGRESSORS:
        reg = type(reg)(**reg.get_params())
        reg.fit(syn_df[feats], syn_df[label])
        pred = reg.predict(real_df[feats])
        r2s.append(r2_score(real_df[label], pred))
    return float(np.mean(r2s))

def make_sim(kind, n=1000, seed=0, noise=1.0):
    rng = np.random.RandomState(seed)
    if kind == "grid":
        centers = np.array([[-2.0, -2.0], [-2.0, 2.0],
                             [2.0, -2.0], [2.0, 2.0]])
        pts = centers[rng.randint(0, 4, n)] \
            + rng.randn(n, 2) * noise
    elif kind == "gridr":
        w = np.array([0.5, 0.3, 0.15, 0.05])
        centers = np.array([[-2.0, -2.0], [-2.0, 2.0],
                             [2.0, -2.0], [2.0, 2.0]])
        idx = rng.choice(4, n, p=w)
        pts = centers[idx] + rng.randn(n, 2) * noise
    elif kind == "ring":
        r0 = 2.0
        ang = rng.uniform(0, 2 * np.pi, n)
        rad = r0 + rng.randn(n) * 0.3
        pts = np.stack([rad * np.cos(ang), rad * np.sin(ang)], 1)
        pts += rng.randn(n, 2) * 0.1
    elif kind == "ring2d":        
        n0 = n // 2
        c0 = rng.randn(n0, 2) * 0.5
        ang = rng.uniform(0, 2 * np.pi, n - n0)
        rad = 2.0 + rng.randn(len(ang)) * 0.2
        ring = np.stack([rad * np.cos(ang), rad * np.sin(ang)], 1)
        pts = np.concatenate([c0, ring])
    else:
        raise ValueError(kind)
    return pts


def loglik_fit(train_pts, eval_pts, gmm=None):
    from sklearn.mixture import GaussianMixture
    if gmm is None:
        best, best_score = None, -np.inf
        for k in [1, 2, 4, 8]:
            try:
                g = GaussianMixture(k, covariance_type="full",
                                     random_state=0).fit(train_pts)
                s = g.score(eval_pts)
                if s > best_score:
                    best, best_score = g, s
            except Exception:
                pass
        return best_score
    return gmm.score(eval_pts)


def save_json(obj, path):
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    with open(path, "w") as f:
        json.dump(obj, f, indent=2, default=float)


def load_json(path):
    with open(path) as f:
        return json.load(f)
