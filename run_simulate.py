import argparse
import json
import os
import sys
import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from eval_lib import (make_sim, load_sim, save_json, load_json)
from data import load_dataset
from eval_lib import TabDat
from gtcoder_train import GTCoderSynth
import pandas as pd

RESULTS = "results/result.json"
K = 4

def synthesize(kind, seed, n_train, epochs):
    full = make(kind)
    rng = np.random.RandomState(seed)
    perm = rng.permutation(len(full))
    tr_idx, te_idx = perm[:n_train], perm[n_train:n_train + 800]
    tr_pts = full[tr_idx]
    te_pts = full[te_idx]
    pts = pd.DataFrame(tr_pts, columns=["x0", "x1"])
    tab = TabDat(pts, ["x0", "x1"], [], None)
    n_syn = n_train
    
    m = GTCoderSynth(tab, epochs=epochs, seed=seed,
                            batch=128,
                            use_prior=False, use_cl=False)
    m.fit(pts)
    syn = m.sample(n_syn)
    syn = syn[["x0", "x1"]].to_numpy(float)
    syn = np.nan_to_num(syn, nan=0.0,
                            posinf=1e6, neginf=-1e6)
    mu_ = tr_pts.mean(0); sd_ = tr_pts.std(0)
    syn = np.clip(syn, mu_ - 6 * sd_, mu_ + 6 * sd_)
    return tr_pts, te_pts, syn

def eval_tables(epochs, seed, out_path=RESULTS, sim_n=1600,
                kind=None):
    out = {}
    if os.path.exists(out_path):
        out = load_json(out_path)
    from sklearn.mixture import GaussianMixture

    tag = f"{kind}/{"GTCoder"}"
    if tag in out:
        continue
    tr_pts, te_pts, syn_pts = synthesize(kind, seed, sim_n, epochs)
    gmm_syn = GaussianMixture(16, covariance_type="full",
                                random_state=0, n_init=2).fit(syn_pts)
    l_syn = gmm_syn.score(tr_pts)
    l_test = gmm_syn.score(te_pts)
    out[tag] = {"lsyn": float(l_syn),
                    "ltest": float(l_test)}
    print(tag, out[tag])
    save_json(out, out_path)

def main():
    global RESULTS
    ap = argparse.ArgumentParser()
    ap.add_argument("--epochs", type=int, default=300)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--simulations", default="all")
    ap.add_argument("--out", default=RESULTS,
                    help="result JSON path (default: %(default)s)")
    args = ap.parse_args()
    RESULTS = args.out
    os.makedirs(os.path.dirname(RESULTS) or ".", exist_ok=True)
    eval_tables(args.epochs, args.seed, out_path=RESULTS, simulations=args.simulations)

if __name__ == "__main__":
    main()
